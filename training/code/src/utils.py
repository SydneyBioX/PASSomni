import os
import pickle
import pandas as pd
import numpy as np
import torch
import sklearn.model_selection
import wandb
import cmat
import src.resamplers
import torchmetrics
import einops
from scipy.signal import stft
import numpy as np
import torch
import einops
import json
import numpy as np
import pandas as pd
import os
from tqdm.auto import tqdm
from joblib import Parallel, delayed
import warnings
import actipy
from glob import glob
import subprocess
from scipy.interpolate import interp1d

def grid_search(args):
    """
    Wrapper around sklearn's parameter grid. Mends
    dict values that are not wrapped in list
    """
    args = args if isinstance(args, (list, tuple)) else [args]
    return sklearn.model_selection.ParameterGrid([
        {k: v if isinstance(v, (list, tuple)) else [v] for k, v in a.items()}
        for a in args
    ])

def get_filenames_of_dataset(ds_path, common_pattern=None, filetype='.csv'):
    '''Returns training files/folders

    Parameters
    ----------
    ds_path: str
    common_pattern: str, optional
       Some part of the filenames that all have in common
    filtype: str, optional
        E.g., file ending or "dir" for directories

    Returns
    -------
    : list

    '''
    res = os.listdir(ds_path)
    if common_pattern:
        res = [x for x in res if common_pattern in x]
    _res = [x for x in res if filetype in x]
    if len(_res)==0:
        _res = [x for x in res if os.path.isdir(os.path.join(ds_path,x))]
    res = _res
    return res


def cv_split(data, folds, randomize=0, split_p=None):
    """
    Do a cross validation split on subjects
    """
    assert folds!=1 or split_p, 'Provide test split percentage "split_p" if folds==1'
    if folds > len(data):
        raise ValueError(f'More folds than subjects provided {folds} > {len(data)}')
    # Do leave-one-out if fold is zero or a negative number
    if folds <= 0:
        folds = len(data)
    # Make a list of subjects and do a seeded shuffle if configured
    subjects = list(data)
    if randomize > 0:
        np.random.seed(randomize)
        np.random.shuffle(subjects)
    if folds > 1:
        # Get step size and loop over folds
        step = int(np.ceil(len(data) / folds))
    else:
        # In case only 1 fold required it is splitted according to split_p
        step = int(np.ceil(len(data) * split_p))
    for fold in range(folds):
        valid = subjects[fold * step:(fold + 1) * step]
        train = [s for s in subjects if not s in valid]
        yield fold, train, valid


def store_tensor(x, path):
    '''Stores given tensor as csv on disk'''
    if not os.path.exists(os.path.dirname(path)):
        os.makedirs(os.path.dirname(path))
    np.savetxt(path, x.numpy())


def load_tensor(path):
    '''Loads given file to torch.Tensor'''
    return torch.tensor(np.loadtxt(path), dtype=torch.float32)


def argmax(t, axis=-1):
    '''Computes argmax of tensor or dict of tensors'''
    if type(t) == dict:
        return {k: np.argmax(v, axis=axis) for k, v in t.items()}
    else:
        return np.argmax(t, axis=axis)


def compute_cmat(y_true, y_pred, labels, names,
                 y_true_probs=None, y_pred_probs=None,
                 additional_metrics=[]):
    '''Creates cmat(s) for tensors or dict of tensors

    Parameters
    ----------
    y_true (tensor or dict of tensors)
    y_pred (tensor or dict of tensors)
    labels (list): Labels that can occur in y_true/y_pred
    names (dict of str): For each class in y_true/y_pred, a name.
    y_true_probs (tensor or dict of tensors): y_true but in probabilities
        instead of absolute values
    y_pred_probs (tensor or dict of tensors): y_pred but in probabilities
        instead of absolute values
    additional_metrics (list of str):
        In case additional metrics are needed that are not already
        in the cmat package

    Returns
    -------
    cmat.ConfusionMatrix or dict of cmat.ConfusionMatrix

    '''
    if type(y_true)==dict:
        cmats = {}
        for yt_key, yt_val in y_true.items():
            yp_val = y_pred[yt_key]
            yt_probs_val = y_true_probs[yt_key] if y_true_probs else None
            yp_probs_val = y_pred_probs[yt_key] if y_pred_probs else None
            ccm = create_extended_cmat(
                y_true = yt_val,
                y_pred = yp_val,
                labels = labels,
                names = names,
                y_true_probs = yt_probs_val,
                y_pred_probs = yp_probs_val,
                additional_metrics = additional_metrics
            )
            cmats[yt_key] = ccm
        return cmats
    else:
        ccm = create_extended_cmat(
            y_true = y_true,
            y_pred = y_pred,
            labels = labels,
            names = names,
            y_true_probs = y_true_probs,
            y_pred_probs = y_pred_probs,
            additional_metrics = additional_metrics
        )
        return ccm


def create_extended_cmat(y_true, y_pred, labels=None, names=None,
                         y_true_probs=None, y_pred_probs=None,
                         additional_metrics=[]):
    '''Keeps y_true,y_pred as instance vars of ConfusionMatrix object

    Also stores additional metrics into ConfusionMatrix object in case
    they do not exist already in the cmat package

    '''
    o = cmat.ConfusionMatrix.create(y_true, y_pred, labels=labels, names=names)
    o.y_true = y_true
    o.y_pred = y_pred
    allowed_additional_metrics = ['KLD', 'MAE', 'average_MAE']
    for am in additional_metrics:
        if am not in allowed_additional_metrics:
            raise ValueError(f'Metric {am} unknown. Allowed additional metrics: {allowed_additional_metrics}')
        if am == 'KLD':
            assert y_true_probs is not None and y_pred_probs is not None
            o.KLD = float(torchmetrics.functional.kl_divergence(
                p=torch.tensor(y_true_probs),
                q=torch.tensor(y_pred_probs),
                log_prob=True,
                reduction='mean'
            ).numpy())
        if am == 'MAE':
            assert y_true_probs is not None and y_pred_probs is not None
            o.MAE = abs(y_true_probs-y_pred_probs).mean(axis=0)
            o.MAE = pd.Series(o.MAE, names)
        if am == 'average_MAE':
            assert y_true_probs is not None and y_pred_probs is not None
            o.average_MAE = abs(y_true_probs-y_pred_probs).mean()
    return o


def get_score(cmat, metric):
    '''Metric of given cmat(s)

    Parameters
    ----------
    cmat (ConfusionMatrix or dict of ConfusionMatrix)
    metric (str)

    Returns
    -------
    float
        If cmat is dict, average metric is computed

    '''
    if type(cmat)==dict:
        scores = []
        for cm in cmat.values():
            scores.append(getattr(cm, metric))
        return np.mean(scores)
    else:
        return getattr(cmat, metric)



def save_intermediate_cmat(path, filename, args, cmats,
                           valid_subjects=None):
    '''Save cmat object and args in pickle file'''
    if type(cmats)==dict:
        for _, v in cmats.items():
            # Delete y_true/y_pred created in extended_cmat to save disk space
            if hasattr(v, 'y_true'): delattr(v, 'y_true')
            if hasattr(v, 'y_pred'): delattr(v, 'y_pred')
    else:
        if hasattr(cmats, 'y_pred'): delattr(cmats, 'y_pred')
        if hasattr(cmats, 'y_true'): delattr(cmats, 'y_true')
    if valid_subjects is None:
        args_cmats = [args, cmats]
    else:
        # In case subject filenames are provided:
        args_cmats = [args, cmats, valid_subjects]
    if not os.path.exists(path):
        os.makedirs(path)
    filehandler = open(path+filename, 'wb')
    pickle.dump(args_cmats, filehandler)
    filehandler.close()


def get_existing_args(cmat_path):
    '''Existing arguments of a grid search'''
    existing_arguments = []
    if os.path.exists(cmat_path):
        for cmat_file in os.listdir(cmat_path):
            if cmat_file.endswith('.pkl'):
                with open(os.path.join(cmat_path, cmat_file), 'rb') as f:
                    existing_arguments.append(pickle.load(f)[0])
    return existing_arguments


def args_exist(args, ds_args, cmat_path):
    existing_arguments = get_existing_args(cmat_path)
    all_args = {}
    all_args.update(args)
    all_args.update(ds_args)
    ee = []
    for ii in range(len(existing_arguments)):
        e = all(existing_arguments[ii].get(key, None) == val for key, val in all_args.items())
        ee.append(e)
    return any(ee)


def wandb_init(run_name, wandb_config, entity, proj_name, key='<PutWANDBKeyHere>'):
    wandb.login(key=key)
    rr = wandb.init(
        project=proj_name,
        entity=entity,
        config=wandb_config
    )
    rr.name = run_name + '(' + rr.name + ')'


def log_wandb_cmat(
    y_true,
    y_pred,
    class_names,
    log_name
):
    '''Logs confusion matrix in wandb

    Parameters
    ----------
    y_true: array like
    y_pred: array like
    class_names: list of str
        for each class index a name
    log_name: str

    '''
    cmat_name = 'cmat_' + log_name
    wandb.log({cmat_name: wandb.plot.confusion_matrix(
                    probs=None,
                    y_true=y_true, preds=y_pred,
                    class_names=class_names,
                    title=cmat_name)})
    print(f'Logged {cmat_name}')


def log_cmat_metrics_to_wandb(
    log_cmat,
    log_name,
    class_names,
    metrics=['average_f1score', 'cmat']
):
    '''Log ConfusionMatrix metrics to wandb

    Parameters
    ----------
    log_cmat (cmat.ConfusionMatrix):
        Important: has to be created with src.utils.create_extended_cmat
        such that it includes y_true and y_pred instances
    log_name (str)
    class_names (list of str): For each class index a name
    metrics (list of str): Which metrics to log

    '''
    allowed_metrics = ['f1score',
                       'average_f1score',
                       'recall',
                       'average_recall',
                       'precision',
                       'average_precision',
                       'accuracy',
                       'cmat',
                       'KLD',
                       'MAE',
                       'average_MAE']
    assert set(metrics)<=set(allowed_metrics), print(f'{allowed_metrics}')
    assert ('cmat' not in metrics) or \
           ('cmat' in metrics and \
             hasattr(log_cmat, 'y_true') and \
             hasattr(log_cmat, 'y_pred')
           ), print('Create cmat with src.utils.create_extended_cmat')
    for metric in metrics:
        if metric == 'cmat':
            log_wandb_cmat(
                y_true=log_cmat.y_true,
                y_pred=log_cmat.y_pred,
                class_names=class_names,
                log_name=log_name
            )
        elif metric in ['average_f1score',
                        'average_precision',
                        'average_recall',
                        'accuracy',
                        'KLD',
                        'average_MAE']:
            try:
                to_log = getattr(log_cmat, metric)
                wandb.log({f'{metric}_{log_name}': to_log})
            except AttributeError as e:
                print(e)
        else:
            try:
                data = [(l,m) for l,m in getattr(log_cmat, metric).items()]
                table = wandb.Table(data=data, columns=['label', metric])
                wandb.log({f'{metric}_{log_name}': wandb.plot.bar(
                    table, 'label', metric, title=f'bar_{metric}_{log_name}')}
                )
            except AttributeError as e:
                print(e)


def log_history_metrics_to_wandb(metrics_dict, log_name, metrics=None):
    '''Logs dict of metrics to wandb as lineplots

    Parameters
    ----------
    metrics_dict (dict of list): key=metric name, value=list of metric vals
    log_name (str)
    metrics (list of str): Which of the keys to log. None=all

    '''
    metrics = metrics if metrics else metrics_dict.keys()
    for m in metrics:
        if m not in metrics_dict.keys(): continue
        data = [(i, e) for i,e in enumerate(metrics_dict[m])]
        table = wandb.Table(data=data, columns=['iteration', m])
        wandb.log({f'{m}_{log_name}_history': wandb.plot.line(table,
                   'iteration', m, title=f'{m}_{log_name}_history')})

class MomentEstimator:
    """
    Running moment estimator

    TODO: is this numerically stable for very large n?
    """

    def __init__(self, shape, moments):
        self.shape = shape
        self.moments = moments
        self.exp = torch.Tensor(
            np.array(moments).reshape(-1, *(1,)*len(shape))
        )
        self.data = torch.zeros((len(moments), *shape),dtype=torch.float64)
        self.n = 0

    def update(self, data):
        assert len(data.shape) >= 1
        n = data.shape[0]
        assert data.shape == (n, *self.data.shape[1:])
        a = self.n / (self.n + n)
        self.data = a * self.data + (1 - a) * data.mean(axis=0) ** self.exp
        self.n += n

    def get(self, moment):
        return self.data[self.moments.index(moment)]

    def __repr__(self):
        return f'MomentEstimator(shape={self.shape}, moments={self.moments} n={self.n})'

    @classmethod
    def merge(cls, ests):
        new_est = cls(ests[0].shape, ests[0].moments)
        ns = [est.n for est in ests]
        new_est.n = sum(ns)
        new_est.data = sum(est.data * (est.n / new_est.n) for est in ests)
        return new_est

    def save(self, path):
        np.savez(path, shape=self.shape, moments=self.moments, data=self.data, n=self.n)

    @classmethod
    def load(cls, path):
        archive = np.load(path)
        est = cls(tuple(archive['shape']), list(archive['moments']))
        est.n = int(archive['n'])
        est.data = archive['data']
        return est


def complex_to_cartesian(x):
    """Converts a complex valued tensor to 2D cartesian coordinates

    Parameters
    ----------
    x: torch.tensor<...>
        Complex valued tensor (e.g. raw stfts)

    Returns
    -------
    torch.tensor<..., 2>
        The same tensor with one higher rank with the real component
        of the input in [..., 0] and the imaginary component in [..., 1]
    """
    return torch.stack([torch.real(x), torch.imag(x)], -1)

def complex_to_magnitude(x, expand=False):
    """Takes the magnitude (abs) of a complex valued tensor

    Parameters
    ----------
    x: torch.tensor<...>
        Complex valued tensor (e.g. raw stfts)
    expand: bool
        Whether to expand the rank of the tensor to one rank higher
        (in order to stay consistent with `complex_to_cartesian`)

    Returns
    -------
    torch.tensor<..., 1> or torch.tensor<...>
        The same tensor, except real-valued and with the absolute value of
        the complex values. If expand true, then a new axis will be created.
        If not, then the shape will be the same as the input
    """
    magnitude = torch.abs(x)
    return torch.unsqueeze(magnitude, -1) if expand else magnitude


def resample(
    signal,
    source_rate,
    target_rate,
    discrete_columns=[],
    timestamp_columns=[],
    resampler='fourier',
    padder=None,
    pad_size=0,
):
    '''Start resampling

    Parameters
    ----------
    signal (pandas.DataFrame): input signal
    source_rate (int): Sample rate of the input signal
    target_rate (int): Target sample rate after resampling
    discrete_columns (list of str), optional: Columns that will just be
        resampled by getting the closest value, default is []
    timestamp_columns (list of str), optional: Timestamp columns that will
        be resampled by interpolation, default is []
    resampler (str), optional: Which resampling method to use
        Choices (decimate, fourier), default is 'fourier'
    padder (padder), optional: If set, pad windows before resampling.
        Does nothing unless the --pad-size argument is also set.
        Choices (inv_reflect, reflect, repeat, wrap, zero, None),
        default is None
    pad_size (int), optional: Number of datapoints to pad with,
        default is 0

    Returns
    -------
    (pandas.DataFrame): resampled signal

    '''
    resampled_signal = src.resamplers.resample(
        signal,
        source_rate=source_rate,
        target_rate=target_rate,
        resampler=resampler,
        padder=padder,
        pad_size=pad_size,
        discrete_columns=discrete_columns,
        timestamp_columns=timestamp_columns
    )
    return resampled_signal

def precompute_stft(
    X,
    n_fft,
    hop_length=None,
    phase=False,
    device=None,
    batch_size=64,
):
    """
    Precompute STFT using torch.stft.

    X shape:
        (N, W, C)

    Return shape:
        phase=False: (N, T, C * F)
        phase=True : (N, T, C * F * 2)
    """

    X = np.asarray(X)

    if X.ndim != 3:
        raise ValueError(f"Expected X with shape (N, W, C), got {X.shape}")

    if hop_length is None:
        hop_length = n_fft // 2

    N, W, C = X.shape

    if device is None:
        device = "cuda:0" if torch.cuda.is_available() else "cpu"

    window = torch.hann_window(n_fft, device=device)

    outputs = []

    for start in range(0, N, batch_size):
        end = min(start + batch_size, N)

        x = torch.tensor(
            X[start:end],
            dtype=torch.float32,
            device=device,
        )  # [B, W, C]

        B = x.shape[0]

        # torch.stft in your version only accepts 1D or 2D.
        # Convert [B, W, C] -> [B, C, W] -> [B*C, W]
        x = x.permute(0, 2, 1).contiguous()   # [B, C, W]
        x = x.reshape(B * C, W)               # [B*C, W]

        z = torch.stft(
            input=x,
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=n_fft,
            window=window,
            center=False,
            return_complex=True,
        )  # [B*C, F, T]

        F = z.shape[1]
        T = z.shape[2]

        # [B*C, F, T] -> [B, C, F, T]
        z = z.reshape(B, C, F, T)

        if phase:
            # real + imag: [B, C, F, T, 2]
            z = torch.view_as_real(z)

            # [B, C, F, T, 2] -> [B, T, C*F*2]
            z = z.permute(0, 3, 1, 2, 4).contiguous()
            z = z.reshape(B, T, C * F * 2)
        else:
            # magnitude: [B, C, F, T]
            z = torch.abs(z)

            # [B, C, F, T] -> [B, T, C*F]
            z = z.permute(0, 3, 1, 2).contiguous()
            z = z.reshape(B, T, C * F)

        outputs.append(z.detach().cpu().numpy())

    return np.concatenate(outputs, axis=0)

def precompute_stft0(
    X,
    n_fft,
    hop_length=None,
    phase=False,
    window='hann',
    boundary=None,
    padded=False,
    fs=1.0
):
    """
    Precompute STFT for raw Capture24 windows using scipy.signal.stft.

    Parameters
    ----------
    X : np.ndarray
        Shape (N, W, C), where:
        - N: number of samples
        - W: window length
        - C: number of channels
    n_fft : int
        STFT window length (nperseg)
    hop_length : int or None
        Hop length between frames. If None, defaults to n_fft // 2
    phase : bool
        If True, return real+imag features.
        If False, return magnitude features.
    window : str or tuple or array_like
        Window passed to scipy.signal.stft
    boundary : str or None
        Passed to scipy.signal.stft. Use None to match torch.stft(center=False) more closely.
    padded : bool
        Passed to scipy.signal.stft
    fs : float
        Sampling frequency, not important for features themselves.

    Returns
    -------
    X_stft : np.ndarray
        Shape:
        - if phase=False: (N, Wp, C * FreqBins)
        - if phase=True : (N, Wp, C * FreqBins * 2)
    """
    X = np.asarray(X)

    if X.ndim != 3:
        raise ValueError(f'Expected X with shape (N, W, C), got {X.shape}')

    if hop_length is None:
        hop_length = n_fft // 2

    noverlap = n_fft - hop_length
    if noverlap < 0:
        raise ValueError(f'hop_length must be <= n_fft, got hop_length={hop_length}, n_fft={n_fft}')

    N, W, C = X.shape
    X_out = []

    for i in range(N):
        x_i = X[i]   # (W, C)
        feats_per_channel = []

        for c in range(C):
            # Zxx shape: (freq_bins, time_frames)
            _, _, Zxx = stft(
                x_i[:, c],
                fs=fs,
                window=window,
                nperseg=n_fft,
                noverlap=noverlap,
                nfft=n_fft,
                boundary=boundary,
                padded=padded,
                return_onesided=True
            )

            if phase:
                feat_c = np.concatenate([Zxx.real, Zxx.imag], axis=0)   # (2*F, T)
            else:
                feat_c = np.abs(Zxx)                                    # (F, T)

            feats_per_channel.append(feat_c)

        # concatenate over feature axis -> (F_total, T)
        feat_i = np.concatenate(feats_per_channel, axis=0)

        # transpose to time-major -> (T, F_total)
        feat_i = feat_i.T
        X_out.append(feat_i)

    # need same number of frames for all samples
    frame_lens = [x.shape[0] for x in X_out]
    if len(set(frame_lens)) != 1:
        raise ValueError(
            f'Not all samples produced the same number of STFT frames: {frame_lens[:10]}'
        )

    return np.stack(X_out, axis=0)



ACC_COLS = ["x", "y", "z"]


def load_data(
    datafile,
    sample_rate=100,
    annot_type=str,
    lowpass_hz=None,
    resample_rate=None,
):
    """
    Load data from file.

    Signal is processed/resampled by actipy.
    Label is kept on the original timeline and NOT resampled.

    Returns
    -------
    signal : pd.DataFrame
        Processed accelerometer signal with DatetimeIndex.
    label : pd.Series | None
        Original annotation series with DatetimeIndex.
    """
    if ".parquet" in datafile:
        data = pd.read_parquet(datafile)
        if not isinstance(data.index, pd.DatetimeIndex):
            raise ValueError(f"{datafile}: index must be DatetimeIndex")
    else:
        data = pd.read_csv(
            datafile,
            index_col=0,
            parse_dates=True,
            dtype={"x": "f4", "y": "f4", "z": "f4"},
            engine="python",
            on_bad_lines="skip",
        )

    # sort index to make time slicing/resampling safe
    data = data.sort_index()

    # keep only relevant rows for signal
    data = data.dropna(subset=ACC_COLS)

    # process signal only
    signal = data[ACC_COLS].copy()
    signal, _ = actipy.process(
        signal,
        sample_rate,
        verbose=False,
        lowpass_hz=lowpass_hz,
        resample_hz=resample_rate,
    )
    signal = signal.sort_index()

    # keep label on original timeline
    label = None
    if "annotation" in data.columns:
        label = data["annotation"].copy()
        # remove missing labels but do not resample/interpolate them
        label = label.dropna()
        label = label.astype(str)
        label = label[label != "nan"]
        label = label.sort_index()

        # optional: drop empty strings
        label = label[label.str.len() > 0]

    return signal, label


def get_window_label(
    label_window,
    anno_dict,
    anno_label,
    label_purity_threshold=0.8,
):
    """
    Assign one label to a window using majority vote + purity threshold.
    """
    if label_window is None or len(label_window) == 0:
        return None

    label_window = label_window.dropna().astype(str)
    label_window = label_window[label_window != "nan"]

    if len(label_window) == 0:
        return None

    # keep only labels appearing in annotation dictionary
    valid_mask = label_window.isin(anno_dict.index)
    label_window = label_window[valid_mask]

    if len(label_window) == 0:
        return None

    mapped = anno_dict.loc[label_window, f"label:{anno_label}"]

    if len(mapped) == 0:
        return None

    vc = mapped.value_counts(dropna=False, normalize=True)
    top_label = vc.index[0]
    purity = vc.iloc[0]

    if purity < label_purity_threshold:
        return None

    return top_label


def make_windows(
    signal,
    label,
    anno_dict,
    anno_label,
    winsec=30,
    sample_rate=50,
    label_purity_threshold=0.8,
):
    """
    Create windows from processed signal.
    Label is aligned by time from the ORIGINAL annotation timeline.

    Parameters
    ----------
    signal : pd.DataFrame
        Processed signal at sample_rate.
    label : pd.Series | None
        Original label series, not resampled.
    anno_dict : pd.DataFrame
    anno_label : str
    winsec : int
    sample_rate : int
        Sampling rate of the signal passed into this function.
    label_purity_threshold : float
        Minimum fraction of the dominant label within a window.

    Returns
    -------
    X, Y, T
    """
    X, Y, T = [], [], []
    expected_len = sample_rate * winsec

    if signal is None or len(signal) == 0:
        return (
            np.empty((0, expected_len, len(ACC_COLS)), dtype=np.float32),
            np.empty((0,), dtype=object),
            np.empty((0,), dtype="datetime64[ns]"),
        )

    for t, w in signal.resample(f"{winsec}s", origin="start"):
        if len(w) < 1:
            continue

        if not is_good_window(w, expected_len, ACC_COLS):
            continue

        start = w.index[0]
        end = w.index[-1]

        # label remains on original timeline; align here
        if label is None:
            continue

        label_window = label.loc[(label.index >= start) & (label.index <= end)]

        y = get_window_label(
            label_window,
            anno_dict,
            anno_label,
            label_purity_threshold=label_purity_threshold,
        )

        if y is None:
            continue

        X.append(w[ACC_COLS].to_numpy(dtype=np.float32))
        Y.append(y)
        T.append(t.to_datetime64())

    if len(X) == 0:
        return (
            np.empty((0, expected_len, len(ACC_COLS)), dtype=np.float32),
            np.empty((0,), dtype=object),
            np.empty((0,), dtype="datetime64[ns]"),
        )

    X = np.stack(X)
    Y = np.asarray(Y, dtype=object)
    T = np.asarray(T)

    return X, Y, T


def load_all_and_make_windows(
    datafiles,
    annofile,
    out_dir=None,
    anno_label="Walmsley2020",
    sample_rate=100,
    winsec=30,
    resample_rate=50,
    lowpass_hz=None,
    downsampling_method="actipy",
    n_jobs=1,
    label_purity_threshold=0.8,
):
    """
    Load data from multiple files, create windows, and save the results.
    """

    def worker(datafile):
        print(f"Processing {datafile}")

        signal, label = load_data(
            datafile,
            sample_rate=sample_rate,
            annot_type=str,
            lowpass_hz=lowpass_hz,
            resample_rate=resample_rate,
        )

        X, Y, T = make_windows(
            signal=signal,
            label=label,
            anno_dict=anno_dict,
            anno_label=anno_label,
            winsec=winsec,
            sample_rate=resample_rate,
            label_purity_threshold=label_purity_threshold,
        )

        if len(X) == 0:
            print(f"[WARN] No valid windows: {datafile}")
            return None

        pid = os.path.basename(datafile).split(".")[0]
        pid = np.asarray([pid] * len(X), dtype=object)
        return X, Y, T, pid

    anno_dict = pd.read_csv(annofile, index_col="annotation")
    anno_dict.index = anno_dict.index.astype(str)

    results = Parallel(n_jobs=n_jobs)(
        delayed(worker)(datafile)
        for datafile in tqdm(datafiles, desc="Load and making windows: ")
    )

    results = [r for r in results if r is not None]

    if len(results) == 0:
        raise ValueError("No valid windows were created from any input file.")

    X, Y, T, P = zip(*results)

    X = np.vstack(X)
    Y = np.hstack(Y)
    T = np.hstack(T)
    P = np.hstack(P)

    if out_dir:
        info = {
            "sample_rate": sample_rate,
            "winsec": winsec,
            "resample_rate": resample_rate,
            "lowpass_hz": lowpass_hz,
            "downsampling_method": downsampling_method,
            "anno_label": anno_label,
            "label_purity_threshold": label_purity_threshold,
        }

        os.makedirs(out_dir, exist_ok=True)
        np.save(f"{out_dir}/X.npy", X)
        np.save(f"{out_dir}/Y.npy", Y)
        np.save(f"{out_dir}/T.npy", T)
        np.save(f"{out_dir}/pid.npy", P)

        with open(f"{out_dir}/info.json", "w") as f:
            json.dump(info, f, indent=4)

    return X, Y, T, P


def make_labels(
    data,
    anno_dict,
    anno_label,
    sample_rate=100,
    winsec=30,
    label_purity_threshold=0.8,
):
    """
    Window-level labels from raw/original data.
    This version does NOT resample labels.
    """
    Y, T = [], []

    data = data.sort_index()
    signal = data[ACC_COLS].dropna().copy()
    label = None
    if "annotation" in data.columns:
        label = data["annotation"].dropna().astype(str)
        label = label[label != "nan"]

    for t, w in signal.resample(f"{winsec}s", origin="start"):
        if len(w) < 1:
            continue

        t = t.to_numpy()

        if not is_good_window(w, sample_rate * winsec, ACC_COLS):
            y = np.nan
        else:
            start = w.index[0]
            end = w.index[-1]
            label_window = None if label is None else label.loc[(label.index >= start) & (label.index <= end)]

            y = get_window_label(
                label_window,
                anno_dict,
                anno_label,
                label_purity_threshold=label_purity_threshold,
            )
            if y is None:
                y = np.nan

        Y.append(y)
        T.append(t)

    Y = np.asarray(Y, dtype=object)
    T = np.asarray(T)

    return Y, T


def extract_accelerometer_features(n_jobs):
    def process_file(file_number):
        filename = f"P{file_number:03}.csv.gz"

        if len(glob(f"data/capture24/bbaa/P{file_number:03}*")) != 4:
            command = f'accProcess data/capture24/{filename} --csvTimeFormat "yyyy-MM-dd HH:mm:ss.SSSSSS" --csvTimeXYZTempColsIndex "0,1,2,3" -o "data/capture24/bbaa" --activityClassification False --deleteIntermediateFiles False'
            process = subprocess.run(command, shell=True, capture_output=True)

            return process

    Parallel(n_jobs=n_jobs)(
        delayed(process_file)(file_number) for file_number in tqdm(range(1, 152))
    )


def prepare_participant_accelerometer_data(pid, annotations_file, anno_label, verbose=False):
    raw_file_name = f"data/capture24/P{pid:03}.csv.gz"
    features_file_name = f"data/capture24/bbaa/P{pid:03}-epoch.csv.gz"

    raw_file = pd.read_csv(
        raw_file_name,
        index_col="time",
        parse_dates=True,
        dtype={"x": "f4", "y": "f4", "z": "f4", "annotation": str},
    )
    raw_file = raw_file.sort_index()

    features_file = pd.read_csv(features_file_name, index_col="time")
    features_file = features_file.sort_index()

    if verbose:
        print(
            f"First accelerometer timestamp: {features_file.index[0]}\n"
            + f"First actipy timestamp: {raw_file.index[0]}\n"
            + f"Last accelerometer timestamp: {features_file.index[-1]}\n"
            + f"Last actipy timestamp: {raw_file.index[-1]}\n"
        )

    Y, T = make_labels(
        raw_file,
        pd.read_csv(annotations_file, index_col="annotation"),
        anno_label,
    )

    features = (
        ["enmoTrunc", "enmoAbs", "xMean", "yMean", "zMean", "xRange"]
        + ["yRange", "zRange", "xStd", "yStd", "zStd", "xyCov", "xzCov", "yzCov"]
        + ["mean", "sd", "coefvariation", "median", "min", "max", "25thp", "75thp"]
        + ["autocorr", "corrxy", "corrxz", "corryz", "avgroll", "avgpitch"]
        + ["avgyaw", "sdroll", "sdpitch", "sdyaw", "rollg", "pitchg", "yawg"]
        + ["fmax", "pmax", "fmaxband", "pmaxband", "entropy", "fft1", "fft2"]
        + ["fft3", "fft4", "fft5", "fft6", "fft7", "fft8", "fft9", "fft10", "MAD"]
        + ["MPD", "skew", "kurt", "avgArmAngel", "avgArmAngelAbsDiff", "f1", "p1"]
        + ["f2", "p2", "f625", "p625", "totalPower"]
    )

    X = features_file[features].to_numpy()
    Y, T = Y[: len(X)], T[: len(X)]
    P = np.array([f"P{pid:03}"] * len(X))

    mask = ~(pd.isna(Y) | (Y == "nan"))
    X, Y, T, P = X[mask], Y[mask], T[mask], P[mask]

    return X, Y, T, P


def prepare_accelerometer_data(annotation_file, anno_label, out_dir, n_jobs):
    X, Y, T, P = zip(
        *Parallel(n_jobs=n_jobs)(
            delayed(prepare_participant_accelerometer_data)(
                file_number, annotation_file, anno_label
            )
            for file_number in tqdm(range(1, 152))
        )
    )

    X = np.vstack(X)
    Y = np.hstack(Y)
    T = np.hstack(T)
    P = np.hstack(P)

    if out_dir:
        out_path = os.path.join(out_dir, f"prepared/{anno_label}")
        os.makedirs(out_path, exist_ok=True)
        np.save(f"{out_path}/X.npy", X)
        np.save(f"{out_path}/Y.npy", Y)
        np.save(f"{out_path}/T.npy", T)
        np.save(f"{out_path}/pid.npy", P)

    return X, Y, T, P


def is_good_window(x, window_len, columns):
    if not all(col in x.columns for col in columns):
        return False

    if len(x[columns]) != window_len:
        return False

    if pd.isna(x[columns]).any(axis=None):
        return False

    return True


def resize(x, length, axis=1):
    length_orig = x.shape[axis]
    t_orig = np.linspace(0, 1, length_orig, endpoint=True)
    t_new = np.linspace(0, 1, length, endpoint=True)
    x = interp1d(t_orig, x, kind="linear", axis=axis, assume_sorted=True)(t_new)
    return x


def make_stft_window_segments(
    X_stft,
    Y,
    T,
    pid,
    segment_num_windows=10,
    drop_last=True,
):
    """
    Combine consecutive 30s STFT windows into longer segments.

    Input:
        X_stft: [N, T_stft, F]
        Y:      [N], scalar window labels
        T:      [N], window timestamps
        pid:    [N], subject ids

    Output:
        X_seg:   [M, segment_num_windows * T_stft, F]
        Y_seg:   object array length M, each item is frame-level labels
                 with length segment_num_windows * T_stft
        T_seg:   [M], segment start timestamp
        pid_seg: [M], subject id
        meta_df
    """
    X_stft = np.asarray(X_stft)
    Y = np.asarray(Y, dtype=object)
    T = np.asarray(T)
    pid = np.asarray(pid, dtype=object)

    if X_stft.ndim != 3:
        raise ValueError(f"Expected X_stft shape [N, T_stft, F], got {X_stft.shape}")

    N, T_stft, F = X_stft.shape

    meta = pd.DataFrame({
        "idx": np.arange(N),
        "pid": pid,
        "T": pd.to_datetime(T),
    })

    meta = meta.sort_values(["pid", "T"]).reset_index(drop=True)

    X_out = []
    Y_out = []
    T_out = []
    pid_out = []
    rows = []

    for subject_id, g in meta.groupby("pid", sort=False):
        idxs = g["idx"].to_numpy()
        n = len(idxs)

        if drop_last:
            n_segments = n // segment_num_windows
        else:
            n_segments = int(np.ceil(n / segment_num_windows))

        for s in range(n_segments):
            seg_idxs = idxs[
                s * segment_num_windows:(s + 1) * segment_num_windows
            ]

            if len(seg_idxs) < segment_num_windows:
                if drop_last:
                    continue
                else:
                    continue

            # [segment_num_windows, T_stft, F] -> [segment_num_windows*T_stft, F]
            x_seg = X_stft[seg_idxs].reshape(segment_num_windows * T_stft, F)

            y_seg = np.repeat(Y[seg_idxs], repeats=T_stft).astype(object)

            X_out.append(x_seg)
            Y_out.append(y_seg)
            T_out.append(T[seg_idxs[0]])
            pid_out.append(subject_id)

            rows.append({
                "pid": subject_id,
                "segment_id": len(rows),
                "start_idx": int(seg_idxs[0]),
                "end_idx": int(seg_idxs[-1]),
                "start_time": T[seg_idxs[0]],
                "end_time": T[seg_idxs[-1]],
                "n_windows": int(len(seg_idxs)),
                "n_frames": int(len(y_seg)),
            })

    if len(X_out) == 0:
        raise ValueError("No valid segments were created.")

    X_seg = np.stack(X_out, axis=0)
    Y_seg = np.asarray(Y_out, dtype=object)
    T_seg = np.asarray(T_out)
    pid_seg = np.asarray(pid_out, dtype=object)
    meta_df = pd.DataFrame(rows)

    return X_seg, Y_seg, T_seg, pid_seg, meta_df