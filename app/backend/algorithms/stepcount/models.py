import warnings
import torch
import numpy as np
import pandas as pd
from scipy.signal import find_peaks
from joblib import Parallel, delayed
from imblearn.ensemble import BalancedRandomForestClassifier
from stepcount import hmm_utils
from stepcount import features
from stepcount import sslmodel
from tqdm.auto import tqdm
from torch.utils.data import DataLoader


class StepCounter:

    def __init__(
        self,
        window_sec=5,
        sample_rate=100,
        steptol=3,
        pnr=1.0,
        lowpass_hz=5,
        cv=5,
        wd_type='ssl',
        wd_params=None,
        n_jobs=-1,
        verbose=False
    ):
        self.window_sec = window_sec
        self.sample_rate = sample_rate
        self.steptol = steptol
        self.pnr = pnr
        self.lowpass_hz = lowpass_hz
        self.cv = cv
        self.n_jobs = n_jobs
        self.verbose = verbose

        wd_params = wd_params or dict()

        if wd_type == 'ssl':
            wd_defaults = {
                'device': 'mps' if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available() else 'cpu',
                'batch_size': 100,
                'verbose': verbose
            }
            wd = WalkDetectorSSL
            # ssl is pretrained with 10s/30hz
            self.window_sec = 10
            self.sample_rate = 30
            # disable multiprocessing, pytorch will already use all available cores,
            # and when using gpu we can only do 1 process at a time anyway
            self.n_jobs = 1
        else:
            wd_defaults = {
                'sample_rate': sample_rate,
                'n_jobs': n_jobs,
                'verbose': verbose,
                'pnr': pnr,
                'cv': cv,
            }
            wd = WalkDetectorRF

        for key, value in wd_defaults.items():
            if key not in wd_params:
                wd_params[key] = value
        self.wd_params = wd_params
        self.wd = wd(**self.wd_params)

        self.window_len = int(np.ceil(self.window_sec * self.sample_rate))
        self.find_peaks_params = None
        self.cv_scores = None

    def predict(self, X, groups=None, return_walk=False, return_step_times=False):

        if self.find_peaks_params is None:
            print("Model not yet trained. Call .fit() first.")
            return

        # check X quality
        ok = np.flatnonzero(~np.asarray([np.isnan(x).any() for x in X]))

        X_ = X[ok]
        W_ = self.wd.predict(X_, groups).astype('bool')
        Y_ = np.zeros_like(W_, dtype='float')
        Z_ = np.full_like(W_, fill_value=None, dtype=np.ndarray)

        w_ = np.flatnonzero(W_)
        (Y_[w_], Z_[w_]) = batch_count_peaks(
            X_[w_],
            self.sample_rate,
            self.lowpass_hz,
            self.find_peaks_params,
            return_peaks=True
        )
        # zero-out windows below the threshold
        Y_[Y_ < self.steptol] = 0

        Y = np.full(len(X), fill_value=np.nan)
        Y[ok] = Y_

        W = None
        if return_walk:
            W = np.full(len(X), fill_value=np.nan)
            W[ok] = W_

        Z = None
        if return_step_times:
            Z = np.full(len(X), fill_value=None, dtype=np.ndarray)
            Z[ok] = Z_

        return Y, W, Z

    def predict_from_frame(self, data):

        def fn(chunk):
            """ Process the chunk. Apply padding if length is not enough. """
            n = len(chunk)
            x = chunk[['x', 'y', 'z']].to_numpy()
            if n == self.window_len:
                x = x
            elif n > self.window_len:
                x = x[:self.window_len]
            elif n < self.window_len and n > self.window_len / 2:
                m = self.window_len - n
                x = np.pad(x, ((0, m), (0, 0)), mode='wrap')
            else:
                x = np.full((self.window_len, 3), fill_value=np.nan)
            return x

        X, T = make_windows(data, self.window_sec, fn=fn, return_index=True, verbose=self.verbose)

        Y, W, Z = self.predict(X, return_walk=True, return_step_times=True)

        Y = pd.Series(Y, index=T, name='Steps')
        W = pd.Series(W, index=T, name='Walk')

        T_steps = []
        for t, z in zip(T, Z):
            if z is not None:
                # convert the local window timestamps to global timestamps
                T_steps.extend([t + pd.Timedelta(seconds=dt) for dt in z])
        T_steps = pd.Series(T_steps, name='time')

        return Y, W, T_steps


class WalkDetectorRF:
    def __init__(
        self,
        sample_rate=100,
        pnr=1.0,
        calib_method='balanced_accuracy',
        precision_tol=.9,
        recall_tol=.9,
        cv=5,
        clf_params=None,
        hmm_params=None,
        n_jobs=-1,
        verbose=False,
    ):

        self.sample_rate = sample_rate

        self.pnr = pnr
        self.calib_method = calib_method
        self.precision_tol = precision_tol
        self.recall_tol = recall_tol

        self.cv = cv
        self.n_jobs = n_jobs
        self.verbose = verbose

        clf_params = clf_params or dict()
        hmm_params = hmm_params or dict()

        self.clf = BalancedRandomForestClassifier(
            n_estimators=clf_params.get('n_estimators', 1000),
            replacement=clf_params.get('replacement', True),
            sampling_strategy=clf_params.get('sampling_strategy', 'not minority'),
            random_state=clf_params.get('random_state', 42),
            verbose=0, n_jobs=1,
        )

        self.hmms = hmm_utils.HMMSmoother(**hmm_params)

        self.thresh = 0.5

    def predict(self, X, groups=None):

        if len(X) == 0:
            warnings.warn("No data to predict")
            return np.array([], dtype='int')

        W = np.zeros(len(X), dtype='int')  # nan defaults to non-walk
        X_feats = batch_extract_features(X, self.sample_rate, n_jobs=self.n_jobs, verbose=self.verbose)
        ok = ~(np.isnan(X_feats).any(1))
        if ok.any():
            W[ok] = (self.clf.predict_proba(X_feats[ok])[:, 1] > self.thresh).astype('int')
        W = self.hmms.predict(W, groups=groups)

        return W


class WalkDetectorSSL:
    def __init__(
        self,
        device='cpu',
        batch_size=100,
        weights_path='state_dict.pt',
        repo_tag='v1.0.0',
        ssl_repo_path=None,
        hmm_params=None,
        verbose=False,
    ):
        self.device = device
        self.weights_path = weights_path
        self.repo_tag = repo_tag
        self.ssl_repo_path = ssl_repo_path
        self.batch_size = batch_size
        self.state_dict = None

        self.model = None

        self.verbose = verbose

        hmm_params = hmm_params or dict()
        self.hmms = hmm_utils.HMMSmoother(**hmm_params)

    def predict(self, X, groups=None):

        sslmodel.verbose = self.verbose

        if not hasattr(self, 'model') or self.model is None:
            # warnings.warn("Model not loaded. Loading model...")
            self.model = self.load_model()

        if len(X) == 0:
            warnings.warn("No data to predict")
            return np.array([], dtype='int')

        dataset = sslmodel.NormalDataset(X, name='prediction')
        dataloader = DataLoader(
            dataset,
            batch_size=512,
            shuffle=False,
            num_workers=0,
        )

        _, y_pred, _ = sslmodel.predict(self.model, dataloader, self.device, output_logits=False)
        y_pred = self.hmms.predict(y_pred, groups=groups)

        return y_pred

    def load_model(self):

        model = sslmodel.get_sslnet(tag=self.repo_tag, pretrained=False,
                                    repo_path=getattr(self, 'ssl_repo_path', None))
        model.load_state_dict(self.state_dict)
        model.to(self.device)

        if self.verbose:
            print(f"Using pytorch device: {self.device}")

        return model


def make_windows(data, window_sec, fn=None, return_index=False, verbose=True):
    """ Split data into windows """

    if verbose:
        print("Defining segments...")

    if fn is None:
        def fn(x):
            return x

    X, T = [], []
    for t, x in data.resample(f"{window_sec}s", origin="start"):
        x = fn(x)
        X.append(x)
        T.append(t)

    # Handle potentially inhomogeneous window sizes gracefully
    # (pandas resample can produce windows with different sample counts)
    try:
        X = np.stack(X, axis=0)
    except ValueError:
        # Windows have different shapes - use object array for compatibility
        X = np.array(X, dtype=object)

    if return_index:
        T = pd.DatetimeIndex(T, name=data.index.name)
        return X, T

    return X


def batch_extract_features(X, sample_rate, to_numpy=True, n_jobs=1, verbose=False):
    """ Extract features for a list or array of windows """

    X_feats = Parallel(n_jobs=n_jobs)(
        delayed(features.extract_features)(x, sample_rate)
        for x in tqdm(X, total=len(X), mininterval=5, disable=not verbose, bar_format='Extracting features: {percentage:3.0f}%|{bar}| [{elapsed}<{remaining}]')
    )
    X_feats = pd.DataFrame(X_feats)

    if to_numpy:
        X_feats = X_feats.to_numpy()
    return X_feats


def batch_count_peaks(X, sample_rate, lowpass_hz, params, return_peaks=False):
    """ Count number of peaks for an array of signals """
    V = toV(X, sample_rate, lowpass_hz)
    return batch_count_peaks_from_V(V, sample_rate, params, return_peaks)


def batch_count_peaks_from_V(V, sample_rate, params, return_peaks=False):
    """ Count number of peaks for an array of signals """

    batch_peaks = batch_find_peaks_from_V(V, sample_rate, params)

    Y = np.asarray([len(peaks) for peaks in batch_peaks])

    if return_peaks:
        return Y, batch_peaks
    return Y


def batch_find_peaks_from_V(V, sample_rate, params):
    """Find the peaks for an array of signals"""

    batch_peaks = [
        find_peaks(
            v,
            distance=params["distance"] * sample_rate,
            prominence=params["prominence"],
        )[0] / sample_rate  # convert indices to seconds
        for v in V
    ]

    return batch_peaks


def toV(x, sample_rate, lowpass_hz):
    V = np.linalg.norm(x, axis=-1)
    V = V - 1
    V = np.clip(V, -2, 2)
    V = features.butterfilt(V, lowpass_hz, sample_rate, axis=-1)
    return V
