import os
import pathlib
import torch
import einops
import random
import pandas as pd
import numpy as np
import functools
import datetime
from tqdm import tqdm
import src.utils
from src.utils import MomentEstimator
from collections.abc import Iterable
from scipy.spatial.transform import Rotation as R
import zipfile
import tempfile
import pyreadr
from torch.nn.utils.rnn import pad_sequence
import sys

def cached(f):
    """
    Decorator that creates a cached property.
    """
    key = f.__name__

    @property
    @functools.wraps(f)
    def decorated(self):
        if key not in self._cache:
            self._cache[key] = f(self)
        return self._cache[key]

    return decorated


def _safe_path_name(path_like, fallback="data"):
    """Return a stable folder name from the last path component."""
    if path_like is None:
        return fallback
    name = pathlib.Path(str(path_like)).resolve().name
    return name if name else fallback


def _shape_to_dim_name(shape):
    """Convert a tensor/array shape into a filesystem-safe dim name."""
    dims = [str(int(d)) for d in tuple(shape)]
    return "dim_" + "x".join(dims)


def _ensure_dir(path):
    os.makedirs(path, exist_ok=True)
    return path

def get_dataset(
    dataset_name,
    dataset_args,
    root_dir,
    config_path,
    num_classes=None,
    skip_files=[],
    label_map=None,
    replace_classes=None,
    test_mode=False,
    valid_mode=False,
    inference_mode=False,
    name_label_map=None
):
    allowed_datasets = ['Labelled', 'STFT', 'Unlabelled',
                        'FinlandMasked', 'Sydney', 'Capture24']
    if dataset_name in allowed_datasets:
        cls = getattr(
            sys.modules[__name__],
            f'{dataset_name}Dataset'
        )
        return cls(args=dataset_args,
                   root_dir=root_dir,
                   config_path=config_path,
                   num_classes=num_classes,
                   skip_files=skip_files,
                   label_map=label_map,
                   replace_classes=replace_classes,
                   test_mode=test_mode,
                   valid_mode=valid_mode,
                   inference_mode=inference_mode,
                   name_label_map=name_label_map
                  )
    else:
        raise ValueError((f'No Dataset class with name"{dataset_name}".\n'
                          f'Allowed dataset names: {allowed_datasets}'))

class LabelledDataset(torch.utils.data.Dataset):
    def __init__(
        self, root_dir,
        x_columns, y_column,
        num_classes,
        padding_val=0.0,
        label_map=None,
        replace_classes=None,
        name_label_map=None,
        config_path='',
        skip_files=[],
        test_mode=False,
        valid_mode=False,
        inference_mode=False,
        sep=',',
        header='infer',
        file_type = 'csv'
    ):
        '''Super class dataset for classification

        Parameters
        ----------
        root_dir (string): Directory of training data
        x_columns (list of str): columns of sensors
        y_column (str): column of label
        num_classes (int): how many classes in dataset
        padding_val (float), optional: Value to insert if padding required
            Note: padding is only applied in inference mode to avoid label
            padding.
        label_map (dict): mapping labels in dataframe to other values
        replace_classes (dict): mapping which replace to replace
        config_path (str): to save normalization params on disk
        skip_files (list of string):
            csv files to in root_dir not to use. If None, all are used
        test_mode (bool): whether dataset used for testing
        valid_mode (bool): whether dataset used for validation
        inference_mode (bool): whether dataset used for inference
            i.e., y is not returned
        sep (str): Which sep used in dataset files
        header (int, list of int, None): Row numbers to use as column names

        '''
        self._cache = {}
        self.root_path = str(pathlib.Path(root_dir).resolve())
        self.x_columns = x_columns
        self.y_column = y_column
        self.num_classes = num_classes
        self.padding_val = padding_val
        self.label_map = label_map
        self.replace_dict = replace_classes
        self.name_label_map = name_label_map or {}
        self.config_path = config_path
        self.skip_files = skip_files
        self.train_mode = not (test_mode or inference_mode or valid_mode)
        self.inference_mode = inference_mode
        self.sep = sep
        self.header = header
        self.file_type = file_type

    def replace_classes(self, y):
        if self.replace_dict:
            return y.replace(self.replace_dict)
        else:
            return y 

    def _normalize_label_value(self, label):
        return label.strip() if isinstance(label, str) else label

    def _normalize_label_series(self, y):
        return y.apply(self._normalize_label_value)

    def _get_other_label(self):
        if 'other' in self.name_label_map:
            return self.name_label_map['other']
        if self.label_map is not None:
            if 'other' in self.label_map:
                return 'other'
            for key in self.label_map.keys():
                if isinstance(key, str) and key.lower() == 'other':
                    return key
        raise KeyError('Could not resolve an "other" class from the provided config')

    def encode_labels(self, y):
        y = self._normalize_label_series(y.copy())
        y = self.replace_classes(y)
        y = self._normalize_label_series(y)
        if self.label_map is None:
            return y
        valid_labels = set(self.label_map.keys())
        invalid_mask = ~y.isin(valid_labels)
        if invalid_mask.any():
            other_label = self._get_other_label()
            y = y.where(~invalid_mask, other_label)
        encoded = y.map(self.label_map)
        if encoded.isna().any():
            missing = sorted(y[encoded.isna()].astype(str).unique().tolist())
            raise KeyError(f'Could not map labels to indices: {missing}')
        return encoded.astype(np.int64)

    #@property
    def y(self):
        '''Returns y/true_label tensor(s)

        Returns
        -------
        either tensor or dict of tensors with filename as keys

        '''
        msg = ('Implement y(): Returns y/true_label tensor(s)')
        raise NotImplementedError(msg)

    def post_proc_y(self, t, overlap_kind='mean'):
        '''Undo all changes made in this Dataset class to original y data

        It assumes tensor with shape
        [num_batches, sequence_length, d]
        Depending on subclass, different operations have to
        be performed to achieve correct alignement
        d can be any dimension
        Example: model probability prediction with shape
                [num_batches,sequence_length,num_classes]

        Parameters
        ----------
        t (tensor):
            Has shape [num_batches,sequence_length,d]
        overlap_kind (str), optional:
            What to do with possible overlapping areas. (default is 'mean')
            'sum' adds the values in the overlapping areas
            'mean' computes the mean of the overlapping areas

        Returns
        -------
        either tensor or dict of tensors with filename as keys
            Each tensor's shape: [signal_len, n]

        '''
        msg = ('Implement post_proc_y(): Returns tensor(s) '
               'aligned with original signal')
        raise NotImplementedError(msg)


    @cached
    def _label_cols_available(self):
        '''Is there a y_column in every given root file'''
        filenames = [x for x in os.listdir(self.root_path) \
                     if x not in self.skip_files and \
                     os.path.isfile(os.path.join(self.root_path, x))]
        for fn in tqdm(filenames):
            if self.file_type == "csv":
                available_cols = pd.read_csv(
                    os.path.join(self.root_path, fn),
                    index_col=0,
                    nrows=0,
                    header=self.header,
                    sep=self.sep,
                ).columns.tolist()
            elif self.file_type == "rds":
                df = pyreadr.read_r(os.path.join(self.root_path, fn))
                available_cols = df [list(df.keys())[0]].columns.tolist()
            if self.y_column not in available_cols:
                print(f'No label column {self.y_column} in {fn}...'
                      'Skipping labels')
                return False
        return True
    

class STFTDataset(LabelledDataset):
    """Dataset for spectrogram-based Labelled data."""

    def __init__(self, args,
                 root_dir,
                 num_classes,
                 config_path='',
                 label_map=None,
                 replace_classes=None,
                 name_label_map=None,
                 skip_files=[],
                 test_mode=False,
                 valid_mode=False,
                 inference_mode=False,
                 **kwargs
        ):
        '''Using spectrograms of time series signals as dataset

        Parameters
        ----------
        root_dir (string): Directory of training data
        x_columns (list of str): columns of sensors
        y_column (str): column of label
        num_classes (int): how many classes in dataset
        padding_val (float), optional: Value to insert if padding required
            Note: padding is only applied in inference mode to avoid label
            padding.
        label_map (dict): mapping labels in dataframe to other values
        replace_classes (dict): mapping which classes to replace
        config_path (str): to save normalization params on disk
        skip_files (list of string):
            csv files to in root_dir not to use. If None, all are used
        test_mode (bool): whether dataset used for testing
        valid_mode (bool): whether dataset used for validation
        inference_mode (bool): whether dataset used for inference
            i.e., y is not returned
        args (dict): Dataset specific parameters
            Needs to include:
                n_fft (int): STFT window size
                hop_length (int): STFT window shift
                normalize (bool): Whether to normalize spectrograms
                phase (bool): Include phase

        '''
        self.cached_path = args['cached_path'] if 'cached_path' in args else None
        self.normalize = args['normalize']
        self.stack_axes = args['stack_axes'] if 'stack_axes' in args else True
        self.unstack_sensors = args['unstack_sensors'] if 'unstack_sensors' in args else False
        self.size = 0
        self._y = {}
        # Read file params
        self.drop_labels = args['drop_labels'] if 'drop_labels' in args else []
        # In case of resampling
        self.source_freq = args['source_freq'] if 'source_freq' in args else 50
        self.target_freq = args['target_freq'] if 'target_freq' in args else 50
        # Freq domain split
        self.n_fft = args['n_fft']
        self.hop_length = args['hop_length']
        self.hop_length = self.n_fft//2 if args['hop_length'] is None else args['hop_length']
        self.window = torch.hann_window(self.n_fft)
        self.phase = args['phase']
        self.file_type = args['file_type']
        # Time domain split
        assert args['sequence_length'] > self.hop_length, \
                print('sequence_length < hop_length not allowed')
        self.sequence_length = args['sequence_length'] // self.hop_length -1
        frame_shift = args['frame_shift']
        if frame_shift is None:
            frame_shift = args['sequence_length']
        elif frame_shift == 'half':
            frame_shift = args['sequence_length']//2
        self.frame_shift = frame_shift // self.hop_length
        # Windowed labels handling
        self.windowed_labels_kind = args['windowed_labels_kind'] \
                if 'windowed_labels_kind' in args else 'argmax'
        self.return_timestamps = args['return_timestamps'] if 'return_timestamps' in args else False
        self.timestamp_column = args['timestamp_column'] if 'timestamp_column' in args else 'Time'
#        self.label_map = args['label_map'] if 'label_map' in args else None
        super().__init__(
            root_dir=root_dir,
            config_path=config_path,
            x_columns=args['x_columns'],
            y_column=args['y_column'],
            padding_val=args['padding_val'],
            num_classes=num_classes,
            label_map=label_map,
            replace_classes=replace_classes,
            name_label_map=name_label_map,
            skip_files=skip_files,
            test_mode=test_mode,
            valid_mode=valid_mode,
            inference_mode=inference_mode,
            sep=args['sep'] if 'sep' in args else ',',
            header=args['header'] if 'header' in args else 'infer',
            file_type=self.file_type
        )
        self.data = self.read_all(root_dir, file_type = self.file_type, cached = self.cached_dir)
        self.data_ranges = self._get_data_ranges()
        if self.normalize:
            if 'norm_params_path' in args:
                self.normalize_params_path = args['norm_params_path']
            else:
                self.normalize_params_path = os.path.join(
                    config_path,
                    f'normalization_params_STFT_feats{self.feature_dim}_seqlen{self.seq_length}'
                )
            force = args['force_norm_comp'] if 'force_norm_comp' in args else False
            force = force and self.train_mode  # Force impossible for test/valid
            self.mean = self._mean(save_on_disk=self.train_mode, force=force)
            self.std = self._std(save_on_disk=self.train_mode, force=force)
            self.normalize_data()

    def __getitem__(self, idx):
        fn = self.get_filename_for_idx(idx)
        # Identify idx in dataframe
        range_start_idx = min(self.data_ranges[fn])
        start_idx = idx-range_start_idx
        start_idx = start_idx * self.frame_shift
        end_idx = start_idx + self.sequence_length
        win_len = end_idx - start_idx
        # Determine window to return:
        x = self.data[fn][0][start_idx:end_idx]
        if self.ts_data:
            x_ts = self.ts_data[fn][start_idx:end_idx]
        if self.inference_mode:
            if len(x) != len(self.data[fn][0]):
                # In inference_mode padding is applied, otherwise shape mismatch
                overflow = abs(min(0, len(self.data[fn][0])-end_idx))
                x = torch.nn.functional.pad(
                    input=x,
                    pad=[0,0,0,overflow],
                    value=self.padding_val
                )
                if self.unstack_sensors:
                    x = self._unstack_sensors(x)
                if self.ts_data:
                    x_ts = self._pad_timestamps(x_ts, overflow)
                    x_ts = timestamps_to_tensor(x_ts)
                    x = (x, x_ts)
                return x
            if self.ts_data:
                x_ts = timestamps_to_tensor(x_ts)
                x = (x, x_ts)
            return x
        else:
            y = self.data[fn][1][start_idx:end_idx]
            if self.unstack_sensors:
                x = self._unstack_sensors(x)
            if self.ts_data:
                x_ts = timestamps_to_tensor(x_ts)
                x = (x, x_ts)
            return x, y

    def __len__(self):
        return self.size

    @property
    def seq_length(self):
        '''Input sequence length'''
        return self.sequence_length

    @property
    def feature_dim(self):
        '''Input feature dimensionality'''
        if self.stack_axes:
            base_shape = (self.n_fft // 2 + 1) * len(self.x_columns)
        else:
            base_shape = self.n_fft // 2 + 1
        if self.unstack_sensors:
            num_sensors = len(self.x_columns)//3
            base_shape = base_shape // num_sensors
        if not self.phase:
            return base_shape
        else:
            return base_shape * 2

    @property
    def output_shapes(self):
        '''Shape of y output if given and one-hot encoded'''
        if self.windowed_labels_kind == 'argmax':
            return self.num_classes + 1
        else:
            return self.num_classes

    @property
    def input_shape(self):
        '''Num bins'''
        return self.feature_dim

    #@property
    def y(self, return_probs=False, probs_aggr_window_len=None):
        '''Returns y_column values as indices or probabilities

        Parameters
        ----------
        return_probs (bool, optional): Compute probabilities
        probs_aggr_window_len (int, optional): Window length for probs

        Returns
        -------
        dict of tensors

        '''
        if return_probs:
            if probs_aggr_window_len:
                aggr_len = probs_aggr_window_len
                aggr_shift = probs_aggr_window_len
            else:
                aggr_len = self.n_fft
                aggr_shift = self.hop_length
            new_y = {}
            for fn, y_true in self._y.items():
                new_y[fn] = windowed_labels(
                    labels=y_true,
                    num_labels=self.num_classes,
                    frame_length=aggr_len,
                    frame_step=aggr_shift,
                    pad_end=True,
                    kind='density'
                )
            return new_y
        return self._y

    def post_proc_y(self, t, overlap_kind='mean', return_probs=False, probs_aggr_window_len=None):
        '''Undo all changes made in this Dataset to original y data

        Here, sliding windows are aligned 2 or 3 times:
        1 for normal splitting, 1 for STFT computation, and 1 if resampling done.
        argmax applied to probabilities to get class indices values.

        Parameters
        ----------
        t (array like): tensor to process
        overlap_kind (str, optional): How to handle overlaps when unfolding
        return_probs (bool, optional): Do not apply argmax if True
        probs_aggr_window_len (int, optional): aggregate probs if not None

        '''
        t_dict = {}
        for filename, _range in self.data_ranges.items():
            try:
                _t = t[_range].numpy()
            except TypeError:
                _t = np.array(t[slice(_range.start,_range.stop)][0])
            # Split to spectrograms dim
            if _t.shape[0] != 1:
                _t = unfold_windows(
                    arr=_t,
                    window_size=self.sequence_length,
                    window_shift=self.frame_shift,
                    overlap_kind=overlap_kind
                )
            else:
                _t = _t[0]
            if self.inference_mode:
                # Cut padded parts at the right side
                overflow = abs(min(0, len(self.data[filename][0])-len(_t)))
                _t = _t[:len(_t)-overflow]
            if return_probs:
                if probs_aggr_window_len:
                    amount_to_inlude = get_num_slices(
                        total_amount=probs_aggr_window_len,
                        sequence_length=self.n_fft,
                        frame_shift=self.hop_length,
                        padding=False
                    )
                    amount_to_shift = get_num_slices(
                        total_amount=probs_aggr_window_len,
                        sequence_length=self.n_fft,
                        frame_shift=self.hop_length,
                        padding=True
                    )
                    new_t = []
                    for i in range(0, len(_t), amount_to_shift):
                        cutted_probs = _t[i:i+amount_to_inlude]
                        new_t.append(cutted_probs.mean(axis=0))
                    _t = np.array(new_t)
                t_dict[filename] = _t
                continue
            # Spectrograms dim to time dim
            _t = unfold_windows(
                arr=_t,
                window_size=self.n_fft,
                window_shift=self.hop_length,
                overlap_kind=overlap_kind
            )
            # Undo resampling if required
            if self.source_freq != self.target_freq:
                df_t = pd.DataFrame(_t)
                _t = src.utils.resample(
                    signal=df_t,
                    source_rate=self.target_freq,
                    target_rate=self.source_freq,
                    discrete_columns=df_t.columns,
                    resampler='fourier',
                    padder=None,
                    pad_size=None
                ).values
            if self.inference_mode:
                # Cut padded parts at the end
                t_dict[filename] = _t[:self.y()[filename].shape[0]]
            else:
                t_dict[filename] = _t
        if not return_probs:
            t_dict = src.utils.argmax(t_dict, axis=-1)  # Get classes for preds
        return t_dict

    def read_all(self, root_path, file_type):
        """ Reads all csv files in a given path and computes STFT"""
    
        data = {}
        filenames = [x for x in os.listdir(root_path) \
                     if x not in self.skip_files and \
                     os.path.isfile(os.path.join(root_path, x))]
        uc = self.x_columns+[self.y_column]
        if self.return_timestamps:
            uc = [self.timestamp_column] + uc
            self.ts_data = {}
        else:
            self.ts_data = None
        for fn in tqdm(filenames):
            if file_type == "csv":
                df = pd.read_csv(
                    os.path.join(root_path, fn),
                    sep=self.sep,
                    usecols=uc,
                    header=self.header,
                )
            elif file_type == "rds":
                df = pyreadr.read_r(os.path.join(root_path, fn))
                df = df[list(df.keys())[0]]  # pyreadr returns a dict with key None
                df = df[uc]
            for drop_label in self.drop_labels:
                df = df[~df[self.y_column].isin(drop_label)]
            df = df.dropna()  # Drop nan values
            # Required for classification
#            if self._label_cols_available:
            df[self.y_column] = self.encode_labels(df[self.y_column])
            if self.label_map is not None:
                self._y[fn] = df[self.y_column].values
            # Resampling if required
            if self.source_freq != self.target_freq:
                discrete_columns=[self.y_column]
                if self.return_timestamps:
                    discrete_columns+=[self.timestamp_column]
                df = src.utils.resample(
                    signal=df,
                    source_rate=self.source_freq,
                    target_rate=self.target_freq,
                    discrete_columns=discrete_columns,
                    resampler='fourier',
                    padder=None,
                    pad_size=None
                )
            x = torch.tensor(df[self.x_columns].values,dtype=torch.float32)
            # reshape required for correct STFT computation:
            # [signal_len, num_channels] -> [num_channels, signal_len]
            x = einops.rearrange(x, 'S C -> C S')
            if self.inference_mode:
                # Padding to make STFT computation easier
                overflow = np.floor((x.shape[-1]-1)/self.hop_length)
                overflow = int(overflow*self.hop_length + self.n_fft)
                overflow = abs(min(0, x.shape[-1]-overflow))
                x = torch.nn.functional.pad(
                    input=x,
                    pad=[0,overflow],
                    value=self.padding_val
                )
            x = torch.stft(
                input=x,
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                win_length=self.n_fft,
                window=self.window,
                center=False,
                return_complex=True
            )  # [num_channels, num_bins, num_frames]
            x_cartesian = src.utils.complex_to_cartesian(x)
            x_magnitude = src.utils.complex_to_magnitude(x, expand=True)
            x = x_cartesian if self.phase else x_magnitude
            if self.stack_axes:
                # Stack all spectrograms and put time dim first:
                # [num_channels, num_bins, num_frames, stft_parts] ->
                # [num_frames, num_channels x num_bins x stft_parts]
                x = einops.rearrange(x, 'C F T P -> T (C F P)')  # P=2
            else:
                x = einops.rearrange(x, 'C F T P -> T C F P')
            if True:
                y = windowed_labels(
                    labels=df[self.y_column].values,
                    num_labels=self.num_classes,
                    frame_length=self.n_fft,
                    frame_step=self.hop_length,
                    pad_end=self.inference_mode,
                    kind=self.windowed_labels_kind
                )
                y_dtype = torch.int64 \
                        if self.windowed_labels_kind=='argmax' \
                        else torch.float32
                y = torch.tensor(y, dtype=y_dtype)
                data[fn] = (x, y)
            else:
                data[fn] = (x, None)
            if self.return_timestamps:
                x_ts = windowed_timestamps(
                    df[self.timestamp_column].values,
                    frame_length=self.n_fft,
                    frame_step=self.hop_length,
                    pad_end=self.inference_mode,
                    kind='center'
                )
            
#                x_ts = [datetime.datetime.strptime(_ts[:26],'%Y-%m-%d %H:%M:%S.%f') \
#                        for _ts in x_ts]
                self.ts_data[fn] = x_ts
        return data

    def _get_data_ranges(self):
        '''To identify which subj to use given idx'''
        data_ranges = {}
        for fn, (x, y) in self.data.items():
            num_slices = get_num_slices(
                total_amount=len(x),
                sequence_length=self.sequence_length,
                frame_shift=self.frame_shift,
                padding=self.inference_mode
            )
            self.size += num_slices
            data_ranges[fn] = range(self.size-num_slices, self.size)
        return data_ranges

    def _unstack_sensors(self, t):
        rt = []
        num_sensors = len(self.x_columns)//3
        for i in range(num_sensors):
            rt.append(t[:,i*self.feature_dim:(i+1)*self.feature_dim])
        return torch.stack(rt)

    def get_filename_for_idx(self, idx):
        '''Given idx, which filename to use'''
        return [fn for fn, r in self.data_ranges.items() if idx in r][0]


    def normalize_data(self):
        '''Normalize time signals'''
        for fn, (x,y) in self.data.items():
            x = normalize(x=x, mean=self.mean, std=self.std)
            self.data[fn] = (x,y)

    # @cached
    def _mean(self, save_on_disk=False, force=False):
        '''Mean across all samples for each feature

        If mean not already saved on disk in self.normalize_params_path,
        it is computed using self.data. Otherwise, it is read from
        disk.

        Parameters
        ----------
        save_on_disk (bool): Stores computed mean in normalize_params_path
        force (bool): Force recomputation of mean even if saved on disk

        Returns
        -------
        torch.Tensor

        '''
        _m_path = os.path.join(self.normalize_params_path, 'mean.csv')
        if not os.path.exists(_m_path) or force:
            if not self.train_mode:
                raise FileNotFoundError(
                    f'No normalization param found {_m_path}'
                )
            else:
                print('Creating mean...')
                _sum = sum([x.sum(axis=0) for x,_ in self.data.values()])
                _len = sum([x.shape[0] for x,_ in self.data.values()])
                _m = _sum/_len
                if save_on_disk:
                    # On disk we save the stacked version
                    _m_to_store = _m if self.stack_axes \
                            else einops.rearrange(_m,  'C F P -> (C F P)')
                    src.utils.store_tensor(_m_to_store, _m_path)
        else:
            _m = src.utils.load_tensor(_m_path)
            new_shape = (len(self.x_columns), self.feature_dim, 1)
            _m = _m if self.stack_axes \
                    else torch.reshape(_m, new_shape)
        return _m

    # @cached
    def _std(self, save_on_disk=False, force=False):
        '''Std across all samples for each feature

        If std not already saved on disk in self.normalize_params_path,
        it is computed using self.data. Otherwise, it is read from
        disk.

        Parameters
        ----------
        save_on_disk (bool): Stores computed std in normalize_params_path
        force (bool): Force recomputation of std even if saved on disk

        Returns
        -------
        torch.Tensor

        '''
        _s_path = os.path.join(self.normalize_params_path, 'std.csv')
        if not os.path.exists(_s_path) or force:
            if not self.train_mode:
                raise FileNotFoundError(
                    f'No normalization param found {_s_path}'
                )
            else:
                print('Creating std...')
                _m = self.mean
                _sum = sum([((x-_m)**2).sum(axis=0) for x,_ in self.data.values()])
                _len = sum([x.shape[0] for x,_ in self.data.values()])
                _s = np.sqrt(_sum/_len)
                if save_on_disk:
                    # On disk we save the stacked version
                    _s_to_store = _s if self.stack_axes \
                            else einops.rearrange(_s,  'C F P -> (C F P)')
                    src.utils.store_tensor(_s_to_store, _s_path)
        else:
            _s = src.utils.load_tensor(_s_path)
            new_shape = (len(self.x_columns), self.feature_dim, 1)
            _s = _s if self.stack_axes \
                    else torch.reshape(_s, new_shape)
        _s = torch.where(_s==0.0, EPS, _s)  # Avoid div by 0
        return _s

    def collate_fn(self, data):
        '''Custom collate_fn for different sequence lengths in a batch'''
        if self.ts_data:
            x = torch.nn.utils.rnn.pad_sequence([d[0][0] for d in data],
                                                batch_first=True,
                                                padding_value=0.0)
            a = torch.nn.utils.rnn.pad_sequence([d[0][1] for d in data],
                                                batch_first=True,
                                                padding_value=0.0)
            x = [x,a]
        else:
            x = torch.nn.utils.rnn.pad_sequence([d[0] for d in data],
                                                batch_first=True,
                                                padding_value=0.0)
        y = torch.nn.utils.rnn.pad_sequence([d[1] for d in data],
                                            batch_first=True,
                                            padding_value=0)
        # 0s where padding applied
        mask = torch.ones(y.shape[:2])
        for i in range(len(mask)):
            mask[i][len(data[i][1]):] = 0.0
        return [x, y, mask]
    

class SydneyDataset(STFTDataset):
    """STFT dataset that aligns same-named files across multiple roots.

    Each root directory is treated as one sensor channel source. Files with the
    same basename are paired across all roots and converted into a tensor with
    shape ``[num_frames, feature_dim_per_root, num_roots]``.

    Extended behavior:
    - During training only, optional class-dependent frame shift can be enabled
      via args["classes_frame_shift"].
    - This makes minority / important classes sampled more densely by using a
      smaller stride between neighboring windows.
    """

    def __init__(self, args,
                 root_dir,
                 num_classes,
                 config_path='',
                 label_map=None,
                 replace_classes=None,
                 name_label_map=None,
                 skip_files=[],
                 test_mode=False,
                 valid_mode=False,
                 inference_mode=False,
                 **kwargs
        ):
        self.cached_path =  args.get('cached_path', None)
        self.file_type = args['file_type']
        self.root_paths = self._resolve_root_dirs(root_dir)
        self.num_input_channels = len(self.root_paths)
        self._x_columns_per_root = self._expand_x_columns(
            x_columns=args['x_columns'],
            num_roots=self.num_input_channels
        )
        self.normalize = args['normalize']
        self.subject_wise_normalization = args.get('subject_wise_normalization', True)

        # Sydney keeps one feature axis per root_dir and stacks roots as the
        # last tensor dimension instead of flattening everything together.
        self.stack_axes = True
        self.unstack_sensors = False
        self.size = 0
        self._y = {}
        args["stft_device"] = "cpu"
        self.stft_device = args.get("stft_device", "auto")

        if self.stft_device == "auto":
            self.stft_device = "cuda" if torch.cuda.is_available() else "cpu"

        if self.stft_device == "cuda" and not torch.cuda.is_available():
            print("[WARN] stft_device='cuda' was requested but CUDA is not available. Using CPU.")
            self.stft_device = "cpu"

        self.stft_device = torch.device(self.stft_device)

        self.drop_labels = args['drop_labels'] if 'drop_labels' in args \
                else args['drop_label'] if 'drop_label' in args else []
        self.source_freq = args['source_freq'] if 'source_freq' in args else 50
        self.target_freq = args['target_freq'] if 'target_freq' in args else 50
        self.n_fft = args['n_fft']
        self.hop_length = self.n_fft // 2 if args['hop_length'] is None else args['hop_length']
        self.window = torch.hann_window(self.n_fft, device=self.stft_device)
        self.phase = args['phase']

        assert args['sequence_length'] > self.hop_length, \
                print('sequence_length < hop_length not allowed')

        # sequence_length / frame_shift are represented in STFT-frame units
        self.sequence_length = args['sequence_length'] // self.hop_length - 1

        if test_mode:
            frame_shift = args['test_frame_shift'] if 'test_frame_shift' in args.keys() else args['frame_shift']
        else:
            frame_shift = args['frame_shift']

        if frame_shift is None:
            frame_shift = args['sequence_length']
        elif frame_shift == 'half':
            frame_shift = args['sequence_length'] // 2

        # Base stride in STFT frames
        self.base_frame_shift = max(1, frame_shift // self.hop_length)
        # Keep old name for compatibility in non-dynamic modes
        self.frame_shift = self.base_frame_shift

        self.windowed_labels_kind = args['windowed_labels_kind'] \
                if 'windowed_labels_kind' in args else 'argmax'
        self.return_timestamps = args['return_timestamps'] if 'return_timestamps' in args else False
        self.timestamp_column = args['timestamp_column'] if 'timestamp_column' in args else 'Time'

        # Optional class-dependent stride multipliers.
        # Enabled only during training.
        raw_class_shift = args['classes_frame_shift'] if 'classes_frame_shift' in args else None
        
        super(STFTDataset, self).__init__(
            root_dir=self.root_paths[0],
            config_path=config_path,
            x_columns=self._x_columns_per_root[0],
            y_column=args['y_column'],
            padding_val=args['padding_val'],
            num_classes=num_classes,
            label_map=label_map,
            replace_classes=replace_classes,
            name_label_map=name_label_map,
            skip_files=skip_files,
            test_mode=test_mode,
            valid_mode=valid_mode,
            inference_mode=inference_mode,
            sep=args['sep'] if 'sep' in args else ',',
            header=args['header'] if 'header' in args else 'infer',
            file_type=self.file_type
        )

        self.class_frame_shift_map = self._parse_class_frame_shift(raw_class_shift) \
            if (raw_class_shift is not None and (not test_mode) and (not valid_mode) and (not inference_mode)) \
            else None

        self.data = self.read_all(
            self.root_paths,
            file_type=self.file_type,
            cached_path=self.cached_path
        )

        # Dynamic index only for training when class-dependent stride is enabled
        if self.class_frame_shift_map is not None:
            self.sample_index = self._build_dynamic_sample_index()
            self.data_ranges = None
            self.size = len(self.sample_index)
        else:
            self.sample_index = None
            self.data_ranges = self._get_data_ranges()
        
        if self.normalize:
            if self.subject_wise_normalization:
                self.normalize_data_subject_wise()
            else:
                # Base folder, e.g.
                # ../params/normalization/Sydney
                # Actual files are stored per input root:
                #   <base>/<last_root_dir_name>/mean.csv
                #   <base>/<last_root_dir_name>/std.csv
                if 'norm_params_path' in args:
                    self.normalize_params_path = args['norm_params_path']
                else:
                    self.normalize_params_path = os.path.join(
                        config_path,
                        'normalization_params_Sydney'
                    )
                force = args['force_norm_comp'] if 'force_norm_comp' in args else False
                force = force and self.train_mode
                self.mean = self._mean(save_on_disk=self.train_mode, force=force)
                self.std = self._std(save_on_disk=self.train_mode, force=force)
                self.normalize_data()

    def _resolve_root_dirs(self, root_dir):
        if isinstance(root_dir, (str, os.PathLike)):
            root_dirs = [root_dir]
        elif isinstance(root_dir, Iterable):
            root_dirs = list(root_dir)
        else:
            raise TypeError('root_dir must be a path or an iterable of paths')
        if len(root_dirs) == 0:
            raise ValueError('At least one root_dir must be provided')
        return [str(pathlib.Path(_rd).resolve()) for _rd in root_dirs]

    def _expand_x_columns(self, x_columns, num_roots):
        if len(x_columns) == 0:
            raise ValueError('args["x_columns"] must not be empty')
        if isinstance(x_columns[0], Iterable) and not isinstance(x_columns[0], str):
            if len(x_columns) == 1:
                x_columns_per_root = [list(x_columns[0]) for _ in range(num_roots)]
            elif len(x_columns) == num_roots:
                x_columns_per_root = [list(_xc) for _xc in x_columns]
            else:
                raise ValueError(
                    'args["x_columns"] must either be a single column list or '
                    'one column list per root_dir'
                )
        else:
            x_columns_per_root = [list(x_columns) for _ in range(num_roots)]
        expected_len = len(x_columns_per_root[0])
        if any(len(_xc) != expected_len for _xc in x_columns_per_root):
            raise ValueError('All root_dir inputs must use the same number of x_columns')
        return x_columns_per_root

    def _encode_single_label_value(self, label):
        """Apply the same label transformation as encode_labels() to one label value."""
        s = pd.Series([label])
        encoded = self.encode_labels(s)
        return int(encoded.iloc[0])

    def _decode_single_label_value(self, encoded_label):
        """Optional helper for debugging: encoded label -> readable class name."""
        if self.name_label_map:
            inv_map = {v: k for k, v in self.name_label_map.items()}
            return inv_map.get(encoded_label, encoded_label)
        return encoded_label

    def _parse_class_frame_shift(self, raw_cfg):
        """Parse classes_frame_shift config into encoded-label -> multiplier.

        The provided label values are transformed with the same logic as
        LabelledDataset.encode_labels(), so the resulting keys match the labels
        stored in self.data / y windows.
        """
        if raw_cfg is None:
            return None

        shift_map = {}

        for item in raw_cfg:
            raw_label = item['label']
            mult = float(item['shift'])

            if mult <= 0:
                raise ValueError(f'classes_frame_shift for label {raw_label} must be > 0')

            encoded_label = self._encode_single_label_value(raw_label)
            shift_map[int(encoded_label)] = mult

        return shift_map

    def _get_common_filenames(self, root_paths):
        filenames_per_root = []
        for root_path in root_paths:
            filenames = {
                fn for fn in os.listdir(root_path)
                if fn not in self.skip_files and
                os.path.isfile(os.path.join(root_path, fn))
            }
            filenames_per_root.append(filenames)
        common_filenames = sorted(set.intersection(*filenames_per_root))
        if not common_filenames:
            raise FileNotFoundError(
                'No common files found across the provided Sydney root_dir values'
            )
        if any(filenames != set(common_filenames) for filenames in filenames_per_root):
            print(f'Using {len(common_filenames)} files available in every Sydney root_dir')
        return common_filenames

    def _read_dataframe(self, root_path, filename, usecols, file_type):
        file_path = os.path.join(root_path, filename)
        if file_type == "csv":
            return pd.read_csv(
                file_path,
                sep=self.sep,
                usecols=usecols,
                header=self.header,
            )
        if file_type == "rds":
            df = pyreadr.read_r(file_path)
            df = df[list(df.keys())[0]]
            return df[usecols]
        raise ValueError(f'Unsupported file_type "{file_type}" for SydneyDataset')

    def _drop_requested_labels(self, df):
        for drop_label in self.drop_labels:
            labels_to_drop = drop_label if isinstance(drop_label, Iterable) \
                    and not isinstance(drop_label, str) else [drop_label]
            df = df[~df[self.y_column].isin(labels_to_drop)]
        return df

    def _prepare_labels(self, df):
        df = df.copy()
        df[self.y_column] = self.encode_labels(df[self.y_column])
        return df

    def _compute_stft_tensor(self, df, x_columns):
        # Put raw signal on STFT device.
        # If GPU is available and args["stft_device"] == "auto", this will use CUDA.
        x = torch.tensor(
            df[x_columns].values,
            dtype=torch.float32,
            device=self.stft_device
        )

        if self.inference_mode:
            overflow = np.floor((x.shape[0] - 1) / self.hop_length)
            overflow = int(overflow * self.hop_length + self.n_fft)
            overflow = abs(min(0, x.shape[0] - overflow))
            x = torch.nn.functional.pad(
                input=x,
                pad=[0, 0, 0, overflow],
                value=self.padding_val
            )

        x = einops.rearrange(x, 'S C -> C S')

        # Make sure window is on the same device as x
        window = self.window.to(device=x.device, dtype=x.dtype)

        x = torch.stft(
            input=x,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.n_fft,
            window=window,
            center=False,
            return_complex=True
        )

        x_cartesian = src.utils.complex_to_cartesian(x)
        x_magnitude = src.utils.complex_to_magnitude(x, expand=True)
        x = x_cartesian if self.phase else x_magnitude

        # Important:
        # Move result back to CPU because Dataset.data is stored in memory
        # and DataLoader usually expects CPU tensors.
        x = einops.rearrange(x, 'C F T P -> T (C F P)')
        return x.cpu()

    def _dominant_label(self, y_window):
        """Return dominant label of one window."""
        if len(y_window) == 0:
            raise ValueError('Empty y_window encountered')

        if y_window.ndim == 1:
            vals, counts = torch.unique(y_window, return_counts=True)
            return int(vals[counts.argmax()].item())

        # probability / density labels
        return int(torch.mean(y_window, dim=0).argmax().item())

    def _build_dynamic_sample_index(self):
        """Build per-sample index with class-dependent frame shift.

        Each item:
            {
                'fn': filename,
                'start_idx': start frame idx,
                'end_idx': end frame idx,
                'label': dominant label,
                'shift': applied shift
            }
        """
        sample_index = []

        for fn, (x, y) in self.data.items():
            total_frames = x.shape[0]
            start_idx = 0

            # training mode: only take full windows
            while start_idx + self.sequence_length <= total_frames:
                end_idx = start_idx + self.sequence_length
                y_window = y[start_idx:end_idx]

                dom_label = self._dominant_label(y_window)
                mult = self.class_frame_shift_map.get(dom_label, 1.0)
                actual_shift = max(1, int(round(self.base_frame_shift * mult)))

                sample_index.append({
                    'fn': fn,
                    'start_idx': start_idx,
                    'end_idx': end_idx,
                    'label': dom_label,
                    'shift': actual_shift,
                })

                start_idx += actual_shift

        if len(sample_index) == 0:
            raise ValueError('Dynamic sample index is empty')

        return sample_index

    def read_all(self, root_paths, file_type, cached_path):
        """Reads and aligns same-named files across multiple directories."""
        data = {}
        filenames = self._get_common_filenames(root_paths)
        self.ts_data = {} if self.return_timestamps else None

        if cached_path is not None:
            data = torch.load(cached_path)
            return data

        for fn in tqdm(filenames):
            x_per_root = []
            y_per_root = []
            y = None
            ref_labels = None
            ref_timestamps = None

            for root_idx, root_path in enumerate(root_paths):
                x_columns = self._x_columns_per_root[root_idx]
                usecols = x_columns + [self.y_column]
                if self.return_timestamps and root_idx == 0:
                    usecols = [self.timestamp_column] + usecols

                df = self._read_dataframe(
                    root_path=root_path,
                    filename=fn,
                    usecols=usecols,
                    file_type=file_type
                )
                df = self._drop_requested_labels(df)
                df = df.dropna()
                df = self._prepare_labels(df)

                if self.source_freq != self.target_freq:
                    discrete_columns = [self.y_column]
                    if self.return_timestamps and root_idx == 0:
                        discrete_columns += [self.timestamp_column]
                    df = src.utils.resample(
                        signal=df,
                        source_rate=self.source_freq,
                        target_rate=self.target_freq,
                        discrete_columns=discrete_columns,
                        resampler='fourier',
                        padder=None,
                        pad_size=None
                    )

                labels = df[self.y_column].values
                y_root = windowed_labels(
                    labels=labels,
                    num_labels=self.num_classes,
                    frame_length=self.n_fft,
                    frame_step=self.hop_length,
                    pad_end=self.inference_mode,
                    kind=self.windowed_labels_kind
                )
                y_dtype = torch.int64 if self.windowed_labels_kind == 'argmax' else torch.float32
                y_root = torch.tensor(y_root, dtype=y_dtype)

                if ref_labels is None:
                    ref_labels = labels
                    self._y[fn] = labels
                    y = y_root
                    if self.return_timestamps:
                        ref_timestamps = windowed_timestamps(
                            df[self.timestamp_column].values,
                            frame_length=self.n_fft,
                            frame_step=self.hop_length,
                            pad_end=self.inference_mode,
                            kind='center'
                        )
                elif len(labels) != len(ref_labels) or not np.array_equal(labels, ref_labels):
                    raise ValueError(
                        f'Label mismatch for "{fn}" across Sydney root_dir inputs'
                    )

                if y_per_root and not torch.equal(y_root, y_per_root[0]):
                    raise ValueError(
                        f'Windowed label mismatch for "{fn}" across Sydney root_dir inputs'
                    )

                x = self._compute_stft_tensor(df=df, x_columns=x_columns)

                if y is not None and x.shape[0] != y.shape[0]:
                    raise ValueError(
                        f'STFT frame mismatch for "{fn}": got {x.shape[0]} x-frames '
                        f'and {y.shape[0]} y-frames'
                    )

                x_per_root.append(x)
                y_per_root.append(y_root)

            data[fn] = (torch.stack(x_per_root, dim=-1), y)

            if self.return_timestamps:
                self.ts_data[fn] = ref_timestamps

        return data

    def __getitem__(self, idx):
        # Dynamic sampling mode: use explicit sample index
        if self.sample_index is not None:
            sample = self.sample_index[idx]
            fn = sample['fn']
            start_idx = sample['start_idx']
            end_idx = sample['end_idx']

            x = self.data[fn][0][start_idx:end_idx]
            y = self.data[fn][1][start_idx:end_idx]

            if self.unstack_sensors:
                x = self._unstack_sensors(x)

            if self.ts_data:
                x_ts = self.ts_data[fn][start_idx:end_idx]
                x_ts = timestamps_to_tensor(x_ts)
                x = (x, x_ts)

            return x, y

        # Fall back to original fixed-stride indexing logic
        fn = self.get_filename_for_idx(idx)
        range_start_idx = min(self.data_ranges[fn])
        start_idx = idx - range_start_idx
        start_idx = start_idx * self.frame_shift
        end_idx = start_idx + self.sequence_length

        x = self.data[fn][0][start_idx:end_idx]
        if self.ts_data:
            x_ts = self.ts_data[fn][start_idx:end_idx]

        if self.inference_mode:
            if len(x) != len(self.data[fn][0]):
                overflow = abs(min(0, len(self.data[fn][0]) - end_idx))
                x = torch.nn.functional.pad(
                    input=x,
                    pad=[0, 0, 0, overflow],
                    value=self.padding_val
                )
                if self.unstack_sensors:
                    x = self._unstack_sensors(x)
                if self.ts_data:
                    x_ts = self._pad_timestamps(x_ts, overflow)
                    x_ts = timestamps_to_tensor(x_ts)
                    x = (x, x_ts)
                return x
            if self.ts_data:
                x_ts = timestamps_to_tensor(x_ts)
                x = (x, x_ts)
            return x

        y = self.data[fn][1][start_idx:end_idx]
        if self.unstack_sensors:
            x = self._unstack_sensors(x)
        if self.ts_data:
            x_ts = timestamps_to_tensor(x_ts)
            x = (x, x_ts)
        return x, y

    def __len__(self):
        if self.sample_index is not None:
            return len(self.sample_index)
        return self.size

    def _get_data_ranges(self):
        """To identify which subj to use given idx."""
        data_ranges = {}
        self.size = 0
        for fn, (x, y) in self.data.items():
            num_slices = get_num_slices(
                total_amount=len(x),
                sequence_length=self.sequence_length,
                frame_shift=self.frame_shift,
                padding=self.inference_mode
            )
            self.size += num_slices
            data_ranges[fn] = range(self.size - num_slices, self.size)
        return data_ranges

    def _get_norm_stat_path(self, stat_name, root_idx):
        """
        Normalization path for SydneyDataset.

        Example:
        root_paths[root_idx] = ../data/Sydney/Wrist Left labelled
        normalize_params_path = ../params/normalization/Sydney

        mean path:
        ../params/normalization/Sydney/Wrist Left labelled/mean.csv
        """
        root_name = _safe_path_name(self.root_paths[root_idx], fallback=f'root{root_idx}')
        stat_dir = _ensure_dir(os.path.join(self.normalize_params_path, root_name))
        return os.path.join(stat_dir, f'{stat_name}.csv')

    def normalize_data(self):
        """Normalize each root/channel with its own mean and std."""
        for fn, (x, y) in self.data.items():
            nx = x.clone()
            for root_idx in range(self.num_input_channels):
                nx[:, :, root_idx] = normalize(
                    x=x[:, :, root_idx],
                    mean=self.mean[:, root_idx],
                    std=self.std[:, root_idx]
                )
            self.data[fn] = (nx, y)
    
    def normalize_data_subject_wise(self):
        """Normalize each subject/sample independently. Mean/std are not saved."""
        for fn, (x, y) in self.data.items():
            mean = x.mean(dim=0, keepdim=True)
            std = x.std(dim=0, keepdim=True, unbiased=False)
            std = torch.where(std == 0.0, torch.as_tensor(EPS, dtype=x.dtype, device=x.device), std)

            self.data[fn] = ((x - mean) / std, y)

    def _mean(self, save_on_disk=False, force=False):
        """Mean across all samples for each feature, computed per root."""
        mean_paths = [
            self._get_norm_stat_path('mean', root_idx)
            for root_idx in range(self.num_input_channels)
        ]
        if any([not os.path.exists(_mp) for _mp in mean_paths]) or force:
            if not self.train_mode:
                raise FileNotFoundError(
                    f'No normalization params found in {self.normalize_params_path}'
                )
            print('Creating mean per Sydney root...')
            means = []
            for root_idx in range(self.num_input_channels):
                _sum = sum([
                    x[:, :, root_idx].sum(axis=0)
                    for x, _ in self.data.values()
                ])
                _len = sum([x.shape[0] for x, _ in self.data.values()])
                _m = _sum / _len
                means.append(_m)
                if save_on_disk:
                    src.utils.store_tensor(_m, mean_paths[root_idx])
        else:
            means = [src.utils.load_tensor(_mp) for _mp in mean_paths]
        return torch.stack(means, dim=-1)

    def _std(self, save_on_disk=False, force=False):
        """Std across all samples for each feature, computed per root."""
        std_paths = [
            self._get_norm_stat_path('std', root_idx)
            for root_idx in range(self.num_input_channels)
        ]
        if any([not os.path.exists(_sp) for _sp in std_paths]) or force:
            if not self.train_mode:
                raise FileNotFoundError(
                    f'No normalization params found in {self.normalize_params_path}'
                )
            print('Creating std per Sydney root...')
            stds = []
            for root_idx in range(self.num_input_channels):
                _m = self.mean[:, root_idx]
                _sum = sum([
                    ((x[:, :, root_idx] - _m) ** 2).sum(axis=0)
                    for x, _ in self.data.values()
                ])
                _len = sum([x.shape[0] for x, _ in self.data.values()])
                _s = np.sqrt(_sum / _len)
                _s = torch.where(_s == 0.0, EPS, _s)
                stds.append(_s)
                if save_on_disk:
                    src.utils.store_tensor(_s, std_paths[root_idx])
        else:
            stds = [src.utils.load_tensor(_sp) for _sp in std_paths]
        stds = [torch.where(_s == 0.0, EPS, _s) for _s in stds]
        return torch.stack(stds, dim=-1)
    
class Capture24Dataset(STFTDataset):
    """
    Fully compatible replacement for Capture24Dataset.

    Supported input modes
    ---------------------
    1) Raw input + in-dataset STFT:
        args['compute_stft'] = True
        X can be:
            - (N, W, F): windowed raw samples
            - (M, F): flattened raw sequence
        If X is (N, W, F), it will be converted to (N*W, F) with
        repeated Y/T/pid.

    2) Precomputed STFT input:
        args['compute_stft'] = False
        Recommended X shape:
            - (N, Wp, Fstft)
        Each original sample is treated as one dataset sample.
        No in-dataset STFT is computed.

    Notes
    -----
    - compute_stft=True:
        dataset groups samples by pid, sorts by T, then computes STFT on the
        concatenated per-subject raw sequence.

    - compute_stft=False:
        dataset does NOT group by pid into long sequences. Each sample in X
        becomes one dataset sample directly. This is the recommended mode if
        STFT has been precomputed outside cross-validation.
    """

    def __init__(self, args,
                 root_dir=None,
                 num_classes=None,
                 config_path='',
                 label_map=None,
                 replace_classes=None,
                 name_label_map=None,
                 skip_files=[],
                 test_mode=False,
                 valid_mode=False,
                 inference_mode=False,
                 X=None,
                 Y=None,
                 T=None,
                 pid=None,
                 **kwargs
        ):

        self.cached_path = args['cached_path'] if 'cached_path' in args else None
        self.normalize = args['normalize']
        self.subject_wise_normalization = args.get('subject_wise_normalization', True)
        self.compute_stft = args['compute_stft'] if 'compute_stft' in args else True

        self.stack_axes = True
        self.unstack_sensors = False
        self.size = 0
        self._y = {}
        self.sample_keys = []
        self.sample_to_subject = {}

        self.drop_labels = args['drop_labels'] if 'drop_labels' in args \
                else args['drop_label'] if 'drop_label' in args else []

        self.source_freq = args['source_freq'] if 'source_freq' in args else 50
        self.target_freq = args['target_freq'] if 'target_freq' in args else self.source_freq

        self.n_fft = args['n_fft']
        self.hop_length = self.n_fft // 2 if args['hop_length'] is None else args['hop_length']
        self.window = torch.hann_window(self.n_fft)
        self.phase = args['phase']
        self.file_type = args['file_type'] if 'file_type' in args else 'npy'

        assert args['sequence_length'] > self.hop_length, \
                print('sequence_length < hop_length not allowed')

        self.sequence_length = args['sequence_length'] // self.hop_length - 1

        if test_mode:
            frame_shift = args['test_frame_shift'] if 'test_frame_shift' in args.keys() else args['frame_shift']
        else:
            frame_shift = args['frame_shift']

        if frame_shift is None:
            frame_shift = args['sequence_length']
        elif frame_shift == 'half':
            frame_shift = args['sequence_length'] // 2

        self.frame_shift = max(1, frame_shift // self.hop_length)

        self.windowed_labels_kind = args['windowed_labels_kind'] \
                if 'windowed_labels_kind' in args else 'argmax'
        self.return_timestamps = args['return_timestamps'] if 'return_timestamps' in args else False
        self.timestamp_column = args['timestamp_column'] if 'timestamp_column' in args else 'Time'

        self.direct_arrays = None
        if X is not None:
            if any(v is None for v in [Y, T, pid]):
                raise ValueError('When X is provided directly, Y, T, pid must also be provided')
            self.direct_arrays = (X, Y, T, pid)

        super(STFTDataset, self).__init__(
            root_dir=root_dir if root_dir is not None else '.',
            config_path=config_path,
            x_columns=args['x_columns'],
            y_column=args['y_column'],
            padding_val=args['padding_val'],
            num_classes=num_classes,
            label_map=label_map,
            replace_classes=replace_classes,
            name_label_map=name_label_map,
            skip_files=skip_files,
            test_mode=test_mode,
            valid_mode=valid_mode,
            inference_mode=inference_mode,
            sep=args['sep'] if 'sep' in args else ',',
            header=args['header'] if 'header' in args else 'infer',
            file_type=self.file_type
        )

        self.data = self.read_all(root_dir=root_dir)
        self.data_ranges = self._get_data_ranges()

        if self.normalize:
            if self.subject_wise_normalization:
                self.normalize_data_subject_wise()
            else:
                # Capture24 keeps the original normalization-path logic:
                # use args['norm_params_path'] directly if provided; otherwise
                # use the default Capture24 normalization folder. Do NOT add a
                # dimension-based subfolder here.
                if 'norm_params_path' in args:
                    self.normalize_params_path = args['norm_params_path']
                else:
                    self.normalize_params_path = os.path.join(
                        config_path,
                        f'normalization_params_Capture24_feats{self.feature_dim}_seqlen{self.seq_length}'
                    )
                force = args['force_norm_comp'] if 'force_norm_comp' in args else False
                force = force and self.train_mode
                self.mean = self._mean(save_on_disk=self.train_mode, force=force)
                self.std = self._std(save_on_disk=self.train_mode, force=force)
                self.normalize_data()

    # ------------------------------------------------------------------
    # basic helpers
    # ------------------------------------------------------------------
    def _resolve_data_source(self, root_dir):
        if isinstance(root_dir, Iterable) and not isinstance(root_dir, (str, os.PathLike)):
            root_dirs = list(root_dir)
            if len(root_dirs) != 1:
                raise ValueError(
                    'Capture24Dataset expects a single path to a directory or .npz file'
                )
            root_dir = root_dirs[0]
        return pathlib.Path(root_dir).resolve()

    def _load_capture24_arrays(self, root_dir):
        # 1) direct arrays from constructor
        if self.direct_arrays is not None:
            return self.direct_arrays

        # 2) allow root_dir=(X,Y,T,pid)
        if isinstance(root_dir, (tuple, list)) and len(root_dir) == 4:
            return root_dir[0], root_dir[1], root_dir[2], root_dir[3]

        # 3) directory / npz
        data_source = self._resolve_data_source(root_dir)

        if data_source.is_dir():
            required = ['X.npy', 'Y.npy', 'T.npy', 'pid.npy']
            missing = [name for name in required if not (data_source / name).exists()]
            if missing:
                raise FileNotFoundError(
                    f'Missing Capture24 array files in {data_source}: {missing}'
                )
            return (
                np.load(data_source / 'X.npy', allow_pickle=True),
                np.load(data_source / 'Y.npy', allow_pickle=True),
                np.load(data_source / 'T.npy', allow_pickle=True),
                np.load(data_source / 'pid.npy', allow_pickle=True),
            )

        if data_source.is_file() and data_source.suffix == '.npz':
            npz = np.load(data_source, allow_pickle=True)
            if {'X', 'Y', 'T', 'pid'}.issubset(npz.files):
                return npz['X'], npz['Y'], npz['T'], npz['pid']
            if {'arr_0', 'arr_1', 'arr_2', 'arr_3'}.issubset(npz.files):
                return npz['arr_0'], npz['arr_1'], npz['arr_2'], npz['arr_3']
            raise KeyError(
                f'Could not find Capture24 arrays in {data_source}. '
                'Expected keys X, Y, T, pid'
            )

        raise FileNotFoundError(
            f'Capture24Dataset expected a directory, .npz file, or direct (X,Y,T,pid), got {root_dir}'
        )

    def _prepare_capture24_arrays(self, X, Y, T, pid):
        X = np.asarray(X)
        Y = np.asarray(Y)
        T = np.asarray(T)
        pid = np.asarray(pid)

        if self.compute_stft:
            # Raw input expected
            if X.ndim == 3:
                # (N, W, F) -> (N*W, F)
                X, Y, T, pid = capture24toSTFT(X, Y, T, pid)
            elif X.ndim != 2:
                raise ValueError(
                    f'When compute_stft=True, expected X shape (N,F) or (N,W,F), got {X.shape}'
                )

            if not (len(X) == len(Y) == len(T) == len(pid)):
                raise ValueError(
                    'Capture24 arrays must have the same number of samples after reshape: '
                    f'len(X)={len(X)}, len(Y)={len(Y)}, len(T)={len(T)}, len(pid)={len(pid)}'
                )

        else:
            # Precomputed STFT input expected
            # Recommended: X shape = (N, Wp, Fstft)
            if X.ndim == 3:
                if not (len(X) == len(Y) == len(T) == len(pid)):
                    raise ValueError(
                        'For precomputed STFT input with X.ndim==3, expected '
                        f'len(X)==len(Y)==len(T)==len(pid), got '
                        f'{len(X)}, {len(Y)}, {len(T)}, {len(pid)}'
                    )
            elif X.ndim == 2:
                # allowed, but Y/T/pid must already be frame-level aligned
                if not (len(X) == len(Y) == len(T) == len(pid)):
                    raise ValueError(
                        'For precomputed frame-level input with X.ndim==2, expected '
                        f'len(X)==len(Y)==len(T)==len(pid), got '
                        f'{len(X)}, {len(Y)}, {len(T)}, {len(pid)}'
                    )
            else:
                raise ValueError(
                    f'When compute_stft=False, expected X shape (N,Wp,Fstft) or (M,Fstft), got {X.shape}'
                )

        return X, Y, T, pid

    def _normalize_subject_id(self, pid_value):
        if isinstance(pid_value, bytes):
            pid_value = pid_value.decode()
        pid_value = str(pid_value)
        pid_value = pathlib.Path(pid_value).name
        while pathlib.Path(pid_value).suffix:
            pid_value = pathlib.Path(pid_value).stem
        return pid_value

    def _normalize_timestamp_value(self, timestamp):
        try:
            return np.datetime64(timestamp, 'ns')
        except (TypeError, ValueError):
            return np.datetime64(pd.Timestamp(timestamp), 'ns')

    def _normalize_drop_label(self, label):
        return label.strip() if isinstance(label, str) else label

    def _should_drop_label(self, label):
        normalized_label = self._normalize_drop_label(label)
        for drop_label in self.drop_labels:
            labels_to_drop = drop_label if isinstance(drop_label, Iterable) \
                    and not isinstance(drop_label, str) else [drop_label]
            labels_to_drop = [self._normalize_drop_label(_dl) for _dl in labels_to_drop]
            if normalized_label in labels_to_drop:
                return True
        return False

    def _make_sample_key(self, pid_value, timestamp_value, sample_idx):
        ts_str = str(timestamp_value).replace(':', '-')
        return f'{pid_value}__{ts_str}__{sample_idx:06d}'

    # ------------------------------------------------------------------
    # STFT / labels
    # ------------------------------------------------------------------
    def _compute_stft_window(self, x_window):
        x = torch.tensor(x_window, dtype=torch.float32)
        x = einops.rearrange(x, 'S C -> C S')
        x = torch.stft(
            input=x,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.n_fft,
            window=self.window,
            center=False,
            return_complex=True
        )
        x_cartesian = src.utils.complex_to_cartesian(x)
        x_magnitude = src.utils.complex_to_magnitude(x, expand=True)
        x = x_cartesian if self.phase else x_magnitude
        return einops.rearrange(x, 'C F T P -> T (C F P)')

    def _build_label_tensor(self, encoded_label, num_frames):
        if self.windowed_labels_kind == 'argmax':
            return torch.full((num_frames,), int(encoded_label), dtype=torch.int64)

        y = torch.zeros((num_frames, self.num_classes), dtype=torch.float32)
        y[:, int(encoded_label)] = 1.0
        return y

    def _build_windowed_label_tensor(self, encoded_labels):
        y = windowed_labels(
            labels=encoded_labels,
            num_labels=self.num_classes,
            frame_length=self.n_fft,
            frame_step=self.hop_length,
            pad_end=self.inference_mode,
            kind=self.windowed_labels_kind
        )
        y_dtype = torch.int64 if self.windowed_labels_kind == 'argmax' else torch.float32
        return torch.tensor(y, dtype=y_dtype)

    # ------------------------------------------------------------------
    # data readers
    # ------------------------------------------------------------------
    def _read_all_compute_stft(self, X, Y, T, pid):
        """
        Raw input mode:
        - X has shape (M, F) after preparation
        - concatenate raw samples within each pid by sorted timestamp
        - compute STFT per subject
        """
        encoded_y = self.encode_labels(pd.Series(Y)).to_numpy()
        skip_subjects = {self._normalize_subject_id(_sf) for _sf in self.skip_files}

        data = {}
        self.ts_data = {} if self.return_timestamps else None

        pid_norm = np.array([self._normalize_subject_id(p) for p in pid], dtype=object)
        T_norm = np.array([self._normalize_timestamp_value(t) for t in T])

        unique_pid = pd.unique(pid_norm)

        for subject_id in tqdm(unique_pid):
            if subject_id in skip_subjects:
                continue

            mask = (pid_norm == subject_id)
            X_sub = X[mask]
            Y_sub = encoded_y[mask]
            T_sub = T_norm[mask]
            raw_Y_sub = Y[mask]

            keep_mask = np.array([not self._should_drop_label(y) for y in raw_Y_sub], dtype=bool)
            X_sub = X_sub[keep_mask]
            Y_sub = Y_sub[keep_mask]
            T_sub = T_sub[keep_mask]

            if len(X_sub) == 0:
                continue

            order = np.argsort(T_sub)
            X_sub = X_sub[order]
            Y_sub = Y_sub[order]
            T_sub = T_sub[order]

            # resampling for raw sequence if needed
            if self.source_freq != self.target_freq:
                df = pd.DataFrame(X_sub, columns=self.x_columns)
                df[self.y_column] = Y_sub
                if self.return_timestamps:
                    df[self.timestamp_column] = T_sub

                discrete_columns = [self.y_column]
                if self.return_timestamps:
                    discrete_columns += [self.timestamp_column]

                df = src.utils.resample(
                    signal=df,
                    source_rate=self.source_freq,
                    target_rate=self.target_freq,
                    discrete_columns=discrete_columns,
                    resampler='fourier',
                    padder=None,
                    pad_size=None
                )

                X_sub = df[self.x_columns].values
                Y_sub = df[self.y_column].values
                if self.return_timestamps:
                    T_sub = df[self.timestamp_column].values

            x = torch.tensor(X_sub, dtype=torch.float32)
            x = einops.rearrange(x, 'S C -> C S')
            x = torch.stft(
                input=x,
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                win_length=self.n_fft,
                window=self.window,
                center=False,
                return_complex=True
            )
            x_cartesian = src.utils.complex_to_cartesian(x)
            x_magnitude = src.utils.complex_to_magnitude(x, expand=True)
            x = x_cartesian if self.phase else x_magnitude
            x = einops.rearrange(x, 'C F T P -> T (C F P)')

            y = self._build_windowed_label_tensor(Y_sub)

            sample_key = str(subject_id)
            data[sample_key] = (x.unsqueeze(-1), y)
            self.sample_to_subject[sample_key] = str(subject_id)
            self._y[sample_key] = np.asarray(Y_sub)
            self.sample_keys.append(sample_key)

            if self.return_timestamps:
                ts = windowed_timestamps(
                    T_sub,
                    frame_length=self.n_fft,
                    frame_step=self.hop_length,
                    pad_end=self.inference_mode,
                    kind='center'
                )
                self.ts_data[sample_key] = ts

        if len(data) == 0:
            raise ValueError('No Capture24 samples available after filtering')

        return data
    
    def _build_dim_norm_params_path(self, base_norm_params_path):
        """
        Build normalization folder according to data dimension.

        This is mainly for Finland/Capture-style data where root_dir may be a
        generic folder, while the normalization statistics should match the
        actual tensor shape.

        If one stored sample x has shape [T, F, 1], the folder is:
            <base_norm_params_path>/dim_Fx1
        If x has shape [T, 3, 26, 1], the folder is:
            <base_norm_params_path>/dim_3x26x1
        """
        if len(self.data) == 0:
            raise ValueError('Cannot infer normalization dim because self.data is empty')
        first_x = next(iter(self.data.values()))[0]
        dim_name = _shape_to_dim_name(first_x.shape[1:])
        return _ensure_dir(os.path.join(base_norm_params_path, dim_name))

    def normalize_data(self):
        """Normalize Capture24 samples safely for both raw-STFT and precomputed-STFT modes."""
        mean = self.mean
        std = self.std

        if not torch.is_tensor(mean):
            mean = torch.tensor(mean, dtype=torch.float32)
        if not torch.is_tensor(std):
            std = torch.tensor(std, dtype=torch.float32)

        # For Capture24 precomputed STFT mode:
        # x shape is typically [T, F, 1]
        # stored mean/std may be [F,], so reshape to [F, 1]
        if mean.ndim == 1:
            mean = mean.unsqueeze(-1)
        if std.ndim == 1:
            std = std.unsqueeze(-1)

        for fn, (x, y) in self.data.items():
            _mean = mean.to(dtype=x.dtype, device=x.device)
            _std = std.to(dtype=x.dtype, device=x.device)
            _std = torch.where(_std == 0.0, EPS, _std)

            x = (x - _mean) / _std
            self.data[fn] = (x, y)
    
    def _mean(self, save_on_disk=False, force=False):
        """Mean across all samples for each feature."""
        _m_path = os.path.join(self.normalize_params_path, 'mean.csv')

        if not os.path.exists(_m_path) or force:
            if not self.train_mode:
                raise FileNotFoundError(f'No normalization param found {_m_path}')
            else:
                print('Creating mean...')
                _sum = sum([x.sum(axis=0) for x, _ in self.data.values()])
                _len = sum([x.shape[0] for x, _ in self.data.values()])
                _m = _sum / _len

                if save_on_disk:
                    # If x is [T, F, 1], store squeezed [F]
                    _m_to_store = _m.squeeze(-1) if _m.ndim == 2 and _m.shape[-1] == 1 else _m
                    src.utils.store_tensor(_m_to_store, _m_path)
        else:
            _m = src.utils.load_tensor(_m_path)

        if not torch.is_tensor(_m):
            _m = torch.tensor(_m, dtype=torch.float32)

        # Important fix:
        # stored mean may be [F], but x is [T, F, 1]
        if _m.ndim == 1:
            _m = _m.unsqueeze(-1)

        return _m

    def _std(self, save_on_disk=False, force=False):
        """Std across all samples for each feature."""
        _s_path = os.path.join(self.normalize_params_path, 'std.csv')

        if not os.path.exists(_s_path) or force:
            if not self.train_mode:
                raise FileNotFoundError(f'No normalization param found {_s_path}')
            else:
                print('Creating std...')
                _m = self.mean
                _sum = sum([((x - _m) ** 2).sum(axis=0) for x, _ in self.data.values()])
                _len = sum([x.shape[0] for x, _ in self.data.values()])
                _s = np.sqrt(_sum / _len)

                if save_on_disk:
                    # If x is [T, F, 1], store squeezed [F]
                    _s_to_store = _s.squeeze(-1) if _s.ndim == 2 and _s.shape[-1] == 1 else _s
                    src.utils.store_tensor(_s_to_store, _s_path)
        else:
            _s = src.utils.load_tensor(_s_path)

        if not torch.is_tensor(_s):
            _s = torch.tensor(_s, dtype=torch.float32)

        # Important fix:
        # stored std may be [F], but x is [T, F, 1]
        if _s.ndim == 1:
            _s = _s.unsqueeze(-1)

        _s = torch.where(_s == 0.0, EPS, _s)
        return _s

    def _read_all_precomputed_stft(self, X, Y, T, pid):
        """
        Precomputed STFT mode:
        - X shape: (N, Wp, Fstft)
        - Y can be scalar labels or frame-level label sequences
        """
        data = {}
        self.ts_data = {} if self.return_timestamps else None

        skip_subjects = {self._normalize_subject_id(_sf) for _sf in self.skip_files}

        pid_norm = np.array([self._normalize_subject_id(p) for p in pid], dtype=object)
        T_norm = np.array([self._normalize_timestamp_value(t) for t in T])

        for i in tqdm(range(len(X))):
            if pid_norm[i] in skip_subjects:
                continue

            if not self._is_sequence_label(Y[i]):
                if self._should_drop_label(Y[i]):
                    continue

            sample_key = self._make_sample_key(pid_norm[i], T_norm[i], i)
            self.sample_to_subject[sample_key] = str(pid_norm[i])

            x = torch.tensor(X[i], dtype=torch.float32)

            if x.ndim == 1:
                x = x.unsqueeze(0)

            if x.ndim != 2:
                raise ValueError(
                    f'When compute_stft=False, each sample must have shape (Wp, Fstft), got {tuple(x.shape)}'
                )

            x = x.unsqueeze(-1)

            y = self._build_precomputed_label_tensor(Y[i], x.shape[0])

            data[sample_key] = (x, y)
            self._y[sample_key] = y.detach().cpu().numpy()
            self.sample_keys.append(sample_key)

            if self.return_timestamps:
                self.ts_data[sample_key] = np.repeat(T_norm[i], x.shape[0])

        if len(data) == 0:
            raise ValueError('No Capture24 samples available after filtering')

        return data

    def read_all(self, root_dir):
        if self.cached_path is not None and os.path.exists(self.cached_path):
            cached = torch.load(self.cached_path)
            self.sample_keys = list(cached.keys())
            if self.return_timestamps:
                self.ts_data = {
                    key: np.repeat(np.datetime64('NaT', 'ns'), value[0].shape[0])
                    for key, value in cached.items()
                }
            else:
                self.ts_data = None
            self._y = {
                key: value[1].detach().cpu().numpy()
                for key, value in cached.items()
            }
            return cached

        X, Y, T, pid = self._load_capture24_arrays(root_dir)
        X, Y, T, pid = self._prepare_capture24_arrays(X, Y, T, pid)

        if self.compute_stft:
            return self._read_all_compute_stft(X, Y, T, pid)
        else:
            self.num_input_channels = 1
        return self._read_all_precomputed_stft(X, Y, T, pid)

    # ------------------------------------------------------------------
    # dataset metadata / compatibility
    # ------------------------------------------------------------------
    @property
    def feature_dim(self):
        if hasattr(self, 'data') and len(self.data) > 0:
            first_key = next(iter(self.data.keys()))
            x = self.data[first_key][0]
            return x.shape[1]
        return super().feature_dim
    @property
    def output_shapes(self):
        '''Shape of y output if given and one-hot encoded'''
        if (self.windowed_labels_kind == 'argmax') and self.compute_stft:
            return self.num_classes + 1
        else:
            return self.num_classes
        
    def y(self, return_probs=False, probs_aggr_window_len=None):
        if not return_probs:
            return self._y

        if self.windowed_labels_kind != 'argmax':
            return self._y

        y_probs = {}
        for key, y_true in self._y.items():
            y_true = np.asarray(y_true, dtype=np.int64)
            probs = np.zeros((len(y_true), self.num_classes), dtype=np.float32)
            probs[np.arange(len(y_true)), y_true] = 1.0
            y_probs[key] = probs
        return y_probs

    def normalize_data_subject_wise(self):
        """
        Subject-wise normalization for Capture24.

        Supports both:
        - compute_stft=True:
            one key usually corresponds to one subject.
        - compute_stft=False:
            multiple sample_keys/windows may belong to the same pid.
            Mean/std are computed over all frames from all windows of the same pid.

        Mean/std are not saved to disk.
        """
        subject_to_keys = {}

        for key in self.data.keys():
            subject_id = self.sample_to_subject.get(key, key)
            subject_to_keys.setdefault(subject_id, []).append(key)

        for subject_id, keys in subject_to_keys.items():
            xs = [self.data[key][0] for key in keys]

            # each x shape: [T, F, C], usually C=1
            total_sum = sum(x.sum(dim=0) for x in xs)
            total_len = sum(x.shape[0] for x in xs)
            mean = total_sum / total_len

            total_sq_sum = sum(((x - mean) ** 2).sum(dim=0) for x in xs)
            std = torch.sqrt(total_sq_sum / total_len)
            std = torch.where(
                std == 0.0,
                torch.as_tensor(EPS, dtype=std.dtype, device=std.device),
                std
            )

            for key in keys:
                x, y = self.data[key]
                mean = mean.to(dtype=x.dtype, device=x.device)
                std = std.to(dtype=x.dtype, device=x.device)
                self.data[key] = ((x - mean) / std, y)

    def post_proc_y(self, t, overlap_kind='mean', return_probs=False, probs_aggr_window_len=None):
        t_dict = {}
        for sample_key, _range in self.data_ranges.items():
            sample = t[slice(_range.start, _range.stop)]
            if torch.is_tensor(sample):
                sample = sample.detach().cpu().numpy()
            else:
                sample = np.asarray(sample)

            if sample.shape[0] == 1:
                sample = sample[0]

            if return_probs:
                t_dict[sample_key] = sample
            else:
                if sample.ndim >= 2:
                    t_dict[sample_key] = np.argmax(sample, axis=-1)
                else:
                    t_dict[sample_key] = sample
        return t_dict
    
    def _is_sequence_label(self, y_value):
        if isinstance(y_value, (str, bytes)):
            return False

        if np.isscalar(y_value):
            return False

        try:
            return len(y_value) > 0
        except TypeError:
            return False


    def _build_precomputed_label_tensor(self, y_value, num_frames):
        """
        y_value can be:
        1. scalar label: "walking"
        2. sequence of frame-level labels: ["walking", ..., "standing", ...]
        3. sequence of encoded ids: [1, 1, 2, ...]
        """
        if not self._is_sequence_label(y_value):
            encoded = self.encode_labels(pd.Series([y_value])).to_numpy()[0]
            return self._build_label_tensor(encoded, num_frames)

        y_arr = np.asarray(y_value)

        if len(y_arr) != num_frames:
            raise ValueError(
                f"Frame-level Y length must match x frames: "
                f"len(Y_i)={len(y_arr)}, num_frames={num_frames}"
            )

        if np.issubdtype(y_arr.dtype, np.integer):
            encoded_arr = y_arr.astype(np.int64)
        else:
            encoded_arr = self.encode_labels(pd.Series(y_arr)).to_numpy().astype(np.int64)

        if self.windowed_labels_kind == "argmax":
            return torch.tensor(encoded_arr, dtype=torch.int64)

        y = torch.zeros((num_frames, self.num_classes), dtype=torch.float32)
        y[np.arange(num_frames), encoded_arr] = 1.0
        return y


class UnlabelledDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        root_dir,
#        columns,
        sequence_length,
        STFT=False,
        stft_n_fft=None,
        stft_hop_len=None,
        normalize=True,
        config_path='',
        skip_night=False,
        skip_files=None,
        num_samples_per_subj=None,
        prop_files=None,
        sample_freq=50,
        phase=False,
        stack_axes=True,  # Stack STFT sensor axes
        already_STFT=False,
        hour_wise_norm=True,
        norm_params_path=None,
        random_rotations=False,
        return_rotation_angles=False
    ):
        '''Returns Unlablled arrays stored in root_dir'''
        self._cache = {}
        self.root_path = root_dir
 #       self.columns = columns
        self.sequence_length = sequence_length
        self.sample_freq = sample_freq
        self.STFT = STFT
        self.n_fft = stft_n_fft
        self.hop_length = self.n_fft//2 if stft_hop_len is None else stft_hop_len
        self.hop_length_in_sec = self.hop_length / sample_freq
        self.normalize = normalize
        self.skip_night = skip_night
        self.skip_files = skip_files
        self.num_samples_per_subj = num_samples_per_subj
        self.num_files_prop = prop_files
        self.phase = phase
        self.stack_axes = stack_axes
        self.paths = self.get_paths() if not prop_files==0 else []
#        self.paths = self.get_paths()
        self.already_STFT = already_STFT
        self.random_rotations = random_rotations
        self.rotated_angles = {}
        if normalize and self.__len__()!=0:
            if norm_params_path is None:
                base_norm_params_path = os.path.join(
                    config_path,
                    'normalization_params_Finland'
                )
            else:
                base_norm_params_path = norm_params_path

            # Finland upstream data uses data dimensionality to separate
            # normalization statistics, e.g. <base>/dim_3x26x1/mean.csv.
            first_x = self._get_x(0)
            norm_params_path = _ensure_dir(os.path.join(
                base_norm_params_path,
                _shape_to_dim_name(first_x.shape[1:])
            ))
            self.normalize_params_path = norm_params_path
            self.mean, self.std = self.get_mean_std(
                save_on_disk=True,
                params_path=norm_params_path,
                hour_wise_norm=hour_wise_norm
            )

    def __getitem__(self, idx):
        x = self._get_x(idx)
        if self.normalize:
            x = normalize(x, self.mean, self.std)
        return x

    def _get_x(self, idx, paths=None):
        '''Get x without normalization'''
        paths = paths if paths else self.paths
        x = self.read(paths[idx])
        if self.random_rotations:
            x, angles = self._rotate_x_randomly(x)
            self.rotated_angles[idx] = angles
        x = self.stft(x) if self.STFT else x
        return x

    def _rotate_x_randomly(self, x):
        '''Rotates 3D accelerometer signals by random roll, pitch, yaw'''
        # Random rotation angles in radians (TODO: think about different distrib)
        roll, pitch, yaw = np.random.uniform(0.0, 2*np.pi, 3)
        r = R.from_euler('xyz', [roll,pitch,yaw], degrees=False)
        rx = []
        for i in range(len(self.columns)//3):
            rx.append(torch.tensor(r.apply(x[:,i*3:(i+1)*3]), dtype=torch.float32))
        x = torch.concat(rx, axis=1)
        return x, [roll, pitch, yaw]

    def __len__(self):
        return len(self.paths)

    @property
    def seq_length(self):
        '''Input sequence length'''
        return self.sequence_length//self.hop_length-1 \
                if self.STFT else self.sequence_length

    @property
    def feature_dim(self):
        '''Input feature dimensionality'''
        if self.STFT:
            if not self.phase:
                return (self.n_fft//2+1)*6
            else:
                return (self.n_fft//2+1)*6*2
        else:
            return 6

    @property
    def input_shape(self):
        return self.feature_dim

    @cached
    def used_files(self):
        return self.paths

    #@cached
    def get_paths(self):
        """Gets all files in root_path as list

        Files are assumed to be on the form `ds_path/subject/file.npz`

        """
        print('Getting paths...')
        def _apply_callbacks(x):
            for c in callbacks:
                x = c(x)
            return x
        def _check(x):
            res = []
            for i in x:
                # Correct file format
                if not i.name.endswith('.npz'): continue
                # Night time filter
                if self.skip_night and self._is_night_time(str(i)):
                    continue
                res.append(i)
            return res
        callbacks = [_check]
        res_paths = [
            str(path)
            for subject in tqdm(pathlib.Path(self.root_path).iterdir())
            for path in _apply_callbacks(subject.iterdir())
        ]
        if self.skip_files:
            #res_paths = [p for p in res_paths if p not in self.skip_files]
            res_paths = list(pd.DataFrame(res_paths+self.skip_files).drop_duplicates(keep=False)[0].values)
        if self.num_samples_per_subj:
            res_paths = self._sample_num_samples_per_subj(res_paths)
        if self.num_files_prop is not None:
            res_paths = self._sample_files(res_paths)
        return res_paths

    def _all_paths(self):
        """Gets all files in root_path as list

        Same as get_paths but no filtering applied
        Files are assumed to be on the form `ds_path/subject/file.npz`

        """
        print('Getting all paths...')
        def _apply_callbacks(x):
            for c in callbacks:
                x = c(x)
            return x
        def _check(x):
            res = []
            for i in x:
                # Correct file format
                if not i.name.endswith('.npz'): continue
                res.append(i)
            return res
        callbacks = [_check]
        res_paths = [
            str(path)
            for subject in tqdm(pathlib.Path(self.root_path).iterdir())
            for path in _apply_callbacks(subject.iterdir())
        ]
        return res_paths

    def _is_night_time(self, path, _from=0, _to=6):
        '''Is time given in filename during night time (12am-6am)?'''
        parts = path.split("_")
        hours = parts[2][:2]
        if _to < _from:
            return hours >= _from or hours <= _to
        return _from <= hours <= _to

    def _sample_num_samples_per_subj(self, paths):
        res = []
        subj_paths = []
        subj_paths.append(os.path.dirname(paths))
        
        for i in range(len(paths)-1):
            e0, e1 = paths[i:i+2]
            if os.path.dirname(e0) == os.path.dirname(e1):
                subj_paths.append(e0)
            else:
                res += self._sample_files_per_subj(subj_paths)
                subj_paths = []
        return res

    def _sample_files_per_subj(self, subj_paths):
        '''Samples num_samples_per_subj from subj_paths if available'''
        if len(subj_paths) < self.num_samples_per_subj: return []
        return random.sample(subj_paths, self.num_samples_per_subj)

    def _sample_files(self, file_list):
        to_sample = int(len(file_list)*self.num_files_prop)
        return random.sample(file_list, to_sample)

    def get_filename_for_idx(self, idx):
        fn = self.paths[idx].split('/')[-2]
        fn = fn[:-3] if fn.endswith('.npz') else fn
        return fn

    def read(self, path):
        data = np.load(path)

        raw_x = data['data']   # shape: [T, 3, 2]
        # Create a zero-padded array of fixed length
        x = np.zeros((self.sequence_length, 3, 2), dtype=raw_x.dtype)
        # Copy valid part
        length = min(raw_x.shape[0], self.sequence_length)
        x[:length] = raw_x[:length]

        return torch.tensor(x, dtype=torch.float32)

    def stft(self, x):
        if not self.already_STFT:
            # In case data is not stored already in STFT form:
            # reshape required for correct STFT computation:
            # [signal_len, axis, num_channels] -> [axis x num_channels, signal_len]
            x = einops.rearrange(x, 'S A C -> (C A) S')
            x = torch.stft(
                input=x,
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                win_length=self.n_fft,
                window=torch.hann_window(self.n_fft),
                center=False,
                return_complex=True
            )  # [num_channels, num_bins, num_frames]
            x_cartesian = src.utils.complex_to_cartesian(x)
            x_magnitude = src.utils.complex_to_magnitude(x, expand=True)
            x = x_cartesian if self.phase else x_magnitude
            if self.stack_axes:
                # Stack all spectrograms and put time dim first:
                # [num_channels, num_bins, num_frames, stft_parts] ->
                # [num_frames, num_channels x num_bins x stft_parts]
                x = einops.rearrange(x, 'C F T P -> T (C F P)')  # P=2
            else:
                x = einops.rearrange(x, 'C F T P -> T C F P')
            return x
        else:
            # In case data is already stored in STFT form:
            if self.stack_axes:
                x = einops.rearrange(x, 'T C F P -> T (C F P)')  # P=2
            return x

    def get_mean_std(self, save_on_disk=True, params_path='', hour_wise_norm=True):
        _m_path = os.path.join(params_path, 'mean.csv')
        _s_path = os.path.join(params_path, 'std.csv')
        if not os.path.exists(_m_path) or not os.path.exists(_s_path):
            if not hour_wise_norm:
                paths = self._all_paths()
                #paths = self.paths
                print('Creating mean...')
                _sums = []
                _lens = []
                for ii in tqdm(range(len(paths))):
                    x = self._get_x(ii, paths=paths)
                    _sums.append(x.sum(axis=0))
                    _lens.append(x.shape[0])
                _sums = sum(_sums)
                _lens = sum(_lens)
                _m = _sums/_lens
                print('Creating std...')
                _sums = []
                _lens = []
                for ii in tqdm(range(len(paths))):
                    x = self._get_x(ii, paths=paths)
                    _sums.append(((x-_m)**2).sum(axis=0))
                    _lens.append(x.shape[0])
                _sums = sum(_sums)
                _lens = sum(_lens)
                _s = np.sqrt(_sums/_lens)
            else:
                paths = self._all_paths()
                moment_shape = self._get_x(0, paths=paths).shape[1:]
                MOMENTS = [
                    MomentEstimator(shape=moment_shape, moments=[1, 2])
                    for _ in range(24)
                ]
                print(f'Computing moments of {self.root_path} into {params_path}')
                #for ii in tqdm(range(self.__len__())):
                for ii in tqdm(range(len(paths))):
                    x = self._get_x(ii, paths=paths)
                    filename = os.path.splitext(os.path.basename(paths[ii]))[0]
                    hour = filename.split("_")[2][:2]
                    hour = int(hour)
                    MOMENTS[hour].update(x)
#                MOMENTS_AGG = MomentEstimator.merge(MOMENTS)
#                _m = MOMENTS_AGG.get(1)
#                _s = (MOMENTS_AGG.get(2) - MOMENTS_AGG.get(1) ** 2) ** 0.5
                _m = torch.stack([MOMENTS[i].get(1) for i in range(24)], dim = 0)
                _s = torch.stack([(MOMENTS[i].get(2) - MOMENTS[i].get(1) ** 2) ** 0.5 for i in range(24)], dim =0)
            if save_on_disk:
                # On disk we save the stacked version
                _m_to_store = _m if self.stack_axes \
                        else einops.rearrange(_m,  'C F P -> (C F P)')
                src.utils.store_tensor(_m_to_store, _m_path)
                _s_to_store = _s if self.stack_axes \
                        else einops.rearrange(_s,  'C F P -> (C F P)')
                src.utils.store_tensor(_s_to_store, _s_path)
        else:
            _m = src.utils.load_tensor(_m_path)
            _m = _m if self.stack_axes \
                    else torch.reshape(_m, self._get_x(0).shape[1:])
            _s = src.utils.load_tensor(_s_path)
            _s = _s if self.stack_axes \
                    else torch.reshape(_s, self._get_x(0).shape[1:])
        _s = torch.where(_s==0.0, EPS, _s)  # Avoid div by 0
        return _m, _s

class FinlandMaskedDataset(UnlabelledDataset):
    def __init__(self, args,
                 root_dir,
                 config_path,
                 test_mode,
                 valid_mode,
                 skip_files=[],
                 **kwargs):
        '''Dataset for upstream task of predicting masked STFTs

        Parameters
        ----------
        root_dir (str): Path to Finland Unlabelled data
            Needs to contain subject folders and each subject folder has
            to contain 6-dim time signal files (f.e. sensor axis)
        config_path (str)
        skip_files (list of str): what files/subjects to skip
        args (dict): Dataset specific parameters
            Needs to include:
                x_columns (list of int): Which columns to use
                    Indices required: 0=Bx, 1=By, 2=Bz, 3=Tx, 4=Ty, 5=Tz
                sequence_length (int): Window size in time samples
                normalize (bool): Whether to normalize the data
                STFT (bool): Whether to compute STFT
                stft_n_fft, stft_hop_len (int,int):
                    Fourier transform window size and shift
                skip_night (bool): Data from 12am-6am not considered
                num_hours (int): How many hours to return
                time_alter_percentage (float): time frames to mask in STFT
                time_alter_width (int): num consec. time frames to mask
                time_swap (bool): Include time window swapping like in (Liu et al. 2021)
                time_alter_range tuple(int,int): Limited range to mask
                time_mask_flip_prob(float): probability of flipping time mask
                freq_alter_percentage (float): frequency bins to mask
                freq_alter_width (int): num consec. frequ. bins to mask
                freq_mask_flip_prob(float): probability of flipping freq mask
                stored_as_STFT (bool): is dataset stored as spectrograms
                hour_wise_norm (bool): Weight normaliz. by amount of hours

        '''
        assert not (test_mode and valid_mode), \
                print('test_mode and valid_mode cannot both be True')
        self.time_alter_percentage = args['time_alter_percentage']
        self.time_alter_width = args['time_alter_width']
        self.time_swap = args['time_swap'] if 'time_swap' in args else True
        self.time_alter_range = args['time_alter_range'] \
                if 'time_alter_range' in args else None
        self.time_mask_flip_prob = args['time_mask_flip_prob'] \
                if 'time_mask_flip_prob' in args else 0.0
        self.freq_alter_percentage = args['freq_alter_percentage']
        self.freq_alter_width = args['freq_alter_width']
        self.freq_mask_flip_prob = args['freq_mask_flip_prob'] \
                if 'freq_mask_flip_prob' in args else 0.0
        if test_mode:
            prop_files = args['num_test_prop']
        elif valid_mode:
            prop_files = args['num_valid_prop']
        else:
            prop_files = args['num_train_prop']
        self.x_cols = [0,1,2]
        self.y_cols = [3,4,5]
        self.columns = self.x_cols + self.y_cols
        self.switch_sensor_prob = args['switch_sensor_prob']
        assert self.switch_sensor_prob==0 or \
            (len(self.x_cols)==len(self.y_cols)), \
            'x_columns and y_columns need same len if switch_sensor_prob>0'
        already_STFT = args['stored_as_STFT'] \
                if 'stored_as_STFT' in args else False
        hour_wise_norm = args['hour_wise_norm'] \
                if 'hour_wise_norm' in args else True
        self.max_perc_to_cut = args['max_perc_to_cut'] \
                if 'max_perc_to_cut' in args else 0.0
        norm_params_path = args['norm_params_path'] \
                if 'norm_params_path' in args else None
        self.return_input_sensor_pos = args['return_input_sensor_pos'] \
                if 'return_input_sensor_pos' in args else False
        self.random_rotations = args['random_rotations'] \
                if 'random_rotations' in args else False
        self.return_rotation_angles = args['return_rotation_angles'] \
                if 'return_rotation_angles' in args else False
        super().__init__(
            root_dir=root_dir,
            sequence_length=args['sequence_length'],
            STFT=args['STFT'],
            stft_n_fft=args['stft_n_fft'],
            stft_hop_len=args['stft_hop_len'],
            normalize=args['normalize'],
            config_path=config_path,
            skip_night=args['skip_night_time'],
            skip_files=skip_files,
            num_samples_per_subj=None,
            prop_files=prop_files,
            sample_freq=args['sample_freq'],
            stack_axes=False,  # Stacking applied after masking
            phase=args['phase'],
            already_STFT=already_STFT,
            hour_wise_norm=hour_wise_norm,
            norm_params_path=norm_params_path,
            random_rotations=self.random_rotations
        )

    def __getitem__(self, idx):
        ''' Masked signal (x), clean signal (y), and corresp. mask (m)

        Mask and y are returned as combined tuple, which is considered
        in loss computation.

        '''
        x = super(FinlandMaskedDataset, self).__getitem__(idx)
        y = x.detach().clone()
        # Maybe swap sensors
        if torch.rand(1) >= self.switch_sensor_prob:
            x = x[:,self.x_cols,:,:]
            y = y[:,self.y_cols,:,:]
            in_sensor_pos = self._get_input_sensor_position(self.x_cols)
        else:
            x = x[:,self.y_cols,:,:]
            y = y[:,self.x_cols,:,:]
            in_sensor_pos = self._get_input_sensor_position(self.y_cols)
        loss_mask = torch.ones_like(y)
        # Maybe mask out / swap time steps
        if self.time_alter_percentage > 0 and self.time_alter_width > 0:
            if self.time_swap:
                x, mask = liu_et_al_mask_swap(
                    x=x,
                    p=self.time_alter_percentage,
                    width=self.time_alter_width,
                    axis=0,
                    limit_range=self.time_alter_range
                )
            else:
                x, mask = randomly_mask_tensor(
                    x=x,
                    p=self.time_alter_percentage,
                    width=self.time_alter_width,
                    axis=0,
                    prob=0.9,
                    limit_range=self.time_alter_range,
                    flip_prob=self.time_mask_flip_prob
                )
            loss_mask *= einops.rearrange(mask, 'T -> T 1 1 1')
        if self.freq_alter_percentage > 0 and self.freq_alter_width > 0:
            x, mask = randomly_mask_tensor(
                x=x,
                p=self.freq_alter_percentage,
                width=self.freq_alter_width,
                axis=2,
                #prob=1.0,
                prob=0.9,
                flip_prob=self.freq_mask_flip_prob
            )
            loss_mask *= einops.rearrange(mask, 'F -> 1 1 F 1')
        loss_mask = 1.0 - loss_mask  # Set 1.0 where changes made
        # Reshape to (#timesteps, #features) by flattening 'C F P'
        x = einops.rearrange(x, 'T C F P -> T (C F P)')
        y = einops.rearrange(y, 'T C F P -> T (C F P)')
        loss_mask = einops.rearrange(loss_mask, 'T C F P -> T (C F P)')
        y = (y, loss_mask)
        if self.return_input_sensor_pos and self.return_rotation_angles:
            y = (y, in_sensor_pos, self._get_applied_rotation_angles(idx))
        elif self.return_input_sensor_pos:
            y = (y, in_sensor_pos)
        elif self.return_rotation_angles:
            y = (y, self._get_applied_rotation_angles(idx))
        else:
            return x, y

    def _get_input_sensor_position(self, used_columns):
        '''Returns whether the back or thigh sensor are used as input

        Back is encoded as 0
        Thigh is encoded as 1

        '''
        if all([c in [0,1,2] for c in used_columns]):
            # back sensor
            return torch.tensor([0]*self.seq_length, dtype=torch.int64)
        if all([c in [3,4,5] for c in used_columns]):
            # thigh sensor
            return torch.tensor([1]*self.seq_length, dtype=torch.int64)

    def _get_applied_rotation_angles(self, idx):
        '''Get rotation angle applied to sample idx'''
        angles = self.rotated_angles[idx]
        return torch.tensor([angles]*self.seq_length, dtype=torch.float32)

    @property
    def output_shapes(self):
        '''Shape of spectrogram bins is the output shape'''
        fd = super(FinlandMaskedDataset, self).feature_dim
        fd = fd // (len(self.columns)/len(self.y_cols))
        if self.return_input_sensor_pos and self.return_rotation_angles:
            return [int(fd), 2, 3]
        elif self.return_input_sensor_pos:
            return [int(fd), 2]
        elif self.return_rotation_angles:
            return [int(fd), 3]
        else:
            return int(fd)

    @property
    def input_shape(self):
        '''Depending on x_cols and y_cols feature dim can be different'''
        fd = super(FinlandMaskedDataset, self).feature_dim
        fd = fd // (len(self.columns)/len(self.x_cols))
        return int(fd)

    def collate_fn(self, data):
        '''Cuts parts of the signal based on max_perc_to_cut

        This simulates that downstream data not always matches upstream
        data sequence lengths

        '''
        # In 50% of cases whole seq_length is used
        if self.max_perc_to_cut == 0 or torch.rand(())<0.5:
            return torch.utils.data.default_collate(data)
        perc_to_keep = 1-np.random.uniform(0,self.max_perc_to_cut)
        width_to_keep = int(self.seq_length*perc_to_keep)
        start_idx = sample_n_choose_k(n=self.seq_length-width_to_keep, k=1)
        end_idx = start_idx + width_to_keep
        new_data = []
        for b in data:
            x = b[0]
            y, loss_mask = b[1]
            new_data.append((x[start_idx:end_idx],
                            (y[start_idx:end_idx], loss_mask[start_idx:end_idx])))
        return torch.utils.data.default_collate(new_data)

class NaiveDataset(torch.utils.data.Dataset):
    def __init__(self, X, Y, T=None, pid=None):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.Y = torch.tensor(Y, dtype=torch.long)
        self.T = T
        self.pid = pid

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.Y[idx]

###########################################################################
#                Helpful globally accessible functions                    #
###########################################################################

def liu_et_al_mask_swap(x, p, width=1, axis=0, limit_range=None):
    """Randomly swaps and masks a tensor

    See: [Liu et al. 2021]

    Swap random tensor elements along a specified axis

    See `swap_tensor`, except with random `idx_src` and `idx_dst`

    Parameters
    ----------
    x : torch.Tensor<...>
        Input tensor
    p : float
        Fraction of values to swap
    width: int
        Number of contiguous value to swap
    axis: int
        Tensor axis to swap along
    limit_range: tuple(int, int) or None
        Range allowed to be masked. None means:
        limit_range=x.shape[axis]-width (default is None)

    Returns
    -------
    torch.Tensor<...>
    torch.Tensor<length>
    """
    v = torch.rand(())
    total_mask = torch.ones(x.shape[axis])
    if v < 0.8:
        x, mask = randomly_mask_tensor(x=x, p=p, width=width, axis=axis,
                                       limit_range=limit_range)
        total_mask *= mask
    elif v < 0.9:
        x, mask = randomly_swap_tensor(x=x, p=p, width=width, axis=axis,
                                       limit_range=limit_range)
        total_mask *= mask
    return x, total_mask


def randomly_mask_tensor(x, p, width=1, axis=0, prob=1.0, limit_range=None, flip_prob=0.0):
    """Zero out random slices along an axis

    See `mask_tensor` except with a randomized mask
    See also `gen_contiguous_mask`

    Parameters
    ----------
    x : torch.Tensor<...>
        Input tensor
    p : float
        Fraction of values to zero out
    width: int
        Number of contiguous zeros in the mask
    axis: int
        Tensor axis to swap along
    prob: float
        Probability of masking. 1.0 means:
        always masking applied (default=1.0)
    limit_range: tuple(int, int) or None
        Range allowed to be masked. None means:
        limit_range=x.shape[axis]-width (default is None)
    flip_prob: float
        Probability of flipping the mask with torch.flip (default is 0.0)

    Returns
    -------
    torch.Tensor<...>
    torch.Tensor<length>
    """
    v = torch.rand(())
    total_mask = torch.ones(x.shape[axis])
    if v < prob:
        shape = x.shape
        if limit_range is None:
            length = shape[axis]
            n = length - width
        else:
            n = limit_range.copy()
            n[1] = n[1] - width
            length = n[1] - n[0]
        ratio = length / width
        num_starts = int(p * ratio)
        starts = sample_n_choose_k(n=n, k=num_starts)
        mask = gen_contiguous_mask(shape[axis], starts, width)
        if torch.rand(()) < flip_prob:
            mask = torch.flip(mask, dims=(0,))
        x = mask_tensor(x, mask=mask, axis=axis)
        total_mask *= mask
    return x, total_mask


def sample_n_choose_k(n, k):
    """Samples k elements from [0...n) or range without replacement

    Parameters
    ----------
    n : int or tuple(int, int)
        Either max value to sample or start and end index to sample from
    k : int

    Returns
    -------
    torch.Tensor<k>
    """
    if isinstance(n, Iterable):
        return torch.tensor(random.sample(range(*n), k))
    return torch.tensor(random.sample(range(n), k))


def gen_contiguous_mask(length, starts, width=1, dtype=torch.float32):
    """Generates a binary mask with contiguous sets of zeros

    Example:
        length = 10         # Length of mask vector
        starts = [1, 5, 6]  # Start of zero-segments
        width = 2           # Size of zero-segments
    Will result in:
        mask = [1, 0, 0, 1, 1, 0, 0, 0, 1, 1]

    Note that the zero-segments [5, 6] and [6, 7] overlaps

    Parameters
    ----------
    length: int
        Length of resulting mask vector
    starts: torch.Tensor[int]
        Start indices of zero-segments
    width: int
        Size of the zero-segments
    dtype: torch datatype
        Datatype of output mask

    Returns
    -------
    mask : torch.Tensor<length>
    """
    # Generate indices for the positions that will be masked
    indices = torch.reshape(starts[:, None] + torch.arange(0, width)[None],
                            (-1, 1)).to(torch.int64)
    updates = torch.ones(starts.shape[0] * width)
    hits = torch.zeros([length])
    # "Paint" in the updates in an empty (zero) array
    hits = hits.scatter_(0, indices[:,0], updates)
    # The mask should be True/1 wherever nothing was "painted"
    return (hits==0).to(dtype)


def mask_tensor(x, mask, axis=0):
    """Masks out a tensor with a provided mask along a given axis

    Example:
        x = [[0, 1, 2, 3],  # Mask this tensor
             [4, 5, 6, 7]]
        mask = [0, 1]       # Using this mask
        axis = 1            # Along this axis (columns)
    Will result in:
        y = [[0, 0, 0, 0],
             [1, 1, 1, 1]]

    Parameters
    ---------
    x : torch.Tensor<...>
        The tensor to mask (must have rank > 0)
    mask : torch.Tensor<?>
        Multiplicative mask vector (must match x along masking axis)
    axis : int
        The axis to apply the mask along

    Returns
    -------
    torch.Tensor<...>
    """
    shape = x.shape
    length = shape[axis]
    rank = len(shape)
    new_shape = [length if i==axis else 1 for i in range(rank)]
    mask = torch.reshape(mask, new_shape)
    return x * mask


def randomly_swap_tensor(x, p, width=1, axis=0, limit_range=None):
    """
    Swap random tensor elements along a specified axis

    See `swap_tensor`, except with random `idx_src` and `idx_dst`

    Parameters
    ----------
    x : torch.Tensor<...>
        Input tensor
    p : float
        Fraction of values to swap
    width: int
        Number of contiguous value to swap
    axis: int
        Tensor axis to swap along
    limit_range: tuple(int, int) or None
        Range allowed to be swapped. None means:
        limit_range=x.shape[axis]-width (default is None)

    Returns
    -------
    torch.Tensor<...>
    """
    # Grab tensor dimensions
    shape = x.shape
    # Generate source and destination start indices
    if limit_range is None:
        length = shape[axis]
        n = length - width
    else:
        n = limit_range.copy()
        n[1] = n[1] - width
        length = n[1] - n[0]
    ratio = length / width
    num_starts = int(p * ratio)
    starts_src = sample_n_choose_k(n=n , k=num_starts)
    starts_dst = sample_n_choose_k(n=n, k=num_starts)
    # Add extra, contiguous indices from each start
    contiguous = torch.arange(width)
    idx_src = torch.reshape(starts_src[:, None] + contiguous[None], (-1,))
    idx_dst = torch.reshape(starts_dst[:, None] + contiguous[None], (-1,))
    # Perform swap src->dst for elements along the specified axis
    return swap_tensor(x, idx_src=idx_src, idx_dst=idx_dst, axis=axis)


def swap_tensor(x, idx_src, idx_dst, axis=0):
    """
    Swaps tensor elements along a specified axis

    Example:
        x = [[0, 1, 2, 3, 4],  # Given this tensor
             [5, 6, 7, 8, 9]]
        idx_src = [0, 2]       # Copy positions (0, 2)
        idx_dst = [4, 0]       # Into positions (4, 2)
        axis = 1               # Along second axis (columns)
    Will result in
        y = [[2, 1, 2, 3, 0],
             [7, 6, 7, 8, 5]]

    Note that this is not a permutation, as column 2
    is duplicated and column 5 is completely lost in
    the example above.

    If multiple "src" indices point to the same "dst" index,
    then the contents of the last conflicting "src" index will
    be present into the end result.

    Parameters
    ----------
    x : torch.Tensor<...>
        Input tensor
    idx_src : torch.Tensor<length>
        Indices of values to copy (along given axis)
    idx_dst : torch.Tensor<length>
        Indices of location to paste value (along given axis)
    axis : int
        Axis to apply swapping

    Returns
    -------
    torch.Tensor<...>
    torch.Tensor<length>
    """
    # Transpose x so that the target axis is at position 0
    x = swap_axes(x, axis_a=0, axis_b=axis)
    x[idx_dst] = x[idx_src]
    # Transpose the swapped axis back to its original position
    x = swap_axes(x, axis_a=axis, axis_b=0)
    # Compute mask that is zero on all dst indices
    mask = gen_contiguous_mask(length=x.shape[axis], starts=idx_dst)
    return x, mask


def swap_axes(x, axis_a, axis_b):
    """Transposes a tensor so that two axes are swapped (np.swapaxes)

    Parameters
    ----------
    x : torch.Tensor<...>
        Tensor to swap on (swap will not h)
    axis_a : int
        Tensor axis to swap from/to
    axis_b : int
        Tensor axis to swap to/form

    Returns
    -------
    torch.Tensor<...>
        The input tensor, except with axis_a and axis_b swapped
    """
    transpose = list(range(len(x.shape)))
    transpose[axis_a], transpose[axis_b] = transpose[axis_b], transpose[axis_a]
    return torch.permute(x, transpose)



def get_num_slices(
    total_amount,
    sequence_length,
    frame_shift=1,
    padding=False
):
    '''Number of windows with frame shift in sliding window

    Parameters
    ----------
    total_amount (int)
    sequence_length (int)
    frame_shift (int), optional
    padding (bool), optional:
        If total_amount cannot be split perfectly into equaly sized
        windows, shall the last window be removed (keep_last=False)
        or not (keep_last=True)? (Default: False)

    Returns
    -------
    (int): Number of slices a tensor of length total_amount can be
        divided given sequence_length and frame_shift

    '''
    if padding:
        return max(1, int(np.ceil(total_amount/frame_shift)))
    else:
        return max(1, int(np.ceil((total_amount+1-sequence_length)/frame_shift)))


def unfold_windows(arr, window_size, window_shift,
                   overlap_kind='mean'):
    '''

    Parameters
    ----------
    arr: np.array
        Either 2 or 3 dimensional
    window_size: int
    window_shift: int
    overlap_kind: str, optional
        What to do with possible overlapping areas. (default is 'sum')
        'sum' adds the values in the overlapping areas
        'mean' computes the mean of the overlapping areas

    Returns
    -------
    : np.arr
        2-dimensional array

    '''
    nseg = arr.shape[0]
    last_dim = arr.shape[-1]
    new_dim = (window_shift * nseg + window_size - window_shift, last_dim)
    buffer = np.zeros(new_dim)
    if overlap_kind == 'sum':
        for i in range(nseg):
            buffer[i*window_shift:i*window_shift+window_size] += arr[i]
        return buffer
    elif overlap_kind == 'mean':
        weights = np.zeros((new_dim[0],1))
        for i in range(nseg):
            buffer[i*window_shift:i*window_shift+window_size] += arr[i]
            weights[i*window_shift:i*window_shift+window_size] += 1.0
        return buffer/weights
    else:
        raise NotImplementedError(f'overlap_kind {overlap_kind}')


def windowed_labels(
    labels,
    num_labels,
    frame_length,
    label_majority_ratio = 0.8,
    frame_step=None,
    pad_end=False,
    kind='density',
):
    """Generates labels that correspond to STFTs

    With kind=None we are able to split the given labels
    array into batches. (T, C) -> (B, T', C)

    Parameters
    ----------
    labels : np.array

    Returns
    -------
    np.array
    """
    # Labels should be a single vector (int-likes) or kind has to be None
    labels = np.asarray(labels)
    if kind is not None and not labels.ndim == 1:
        raise ValueError('Labels must be a vector')
    if not (labels >= 0).all():
        raise ValueError('All labels must be >= 0')
    if not (labels < num_labels).all():
        raise ValueError(f'All labels must be < {num_labels} (num_labels)')
    # Kind determines how labels in each window should be processed
    if not kind in {'counts', 'density', 'onehot', 'argmax', None}:
        raise ValueError('`kind` must be in {counts, density, onehot, argmax, None}')
    # Let frame_step default to one full frame_length
    frame_step = frame_length if frame_step is None else frame_step
    # Process labels with a sliding window. TODO: vectorize?
    output = []
    for i in range(0, len(labels), frame_step):
        chunk = labels[i:i+frame_length]
        # Ignore incomplete end chunk unless padding is enabled
        if len(chunk) < frame_length and not pad_end:
            continue
        # Just append the chunk if kind is None
        if kind == None:
            output.append(chunk)
            continue
        # Count the occurences of each label
        counts = np.bincount(chunk, minlength=num_labels)
        # Then process based on kind
        if kind == 'counts':
            output.append(counts)
        elif kind == 'density':
            output.append(counts / len(chunk))
        elif kind == 'onehot':
            one_hot = np.zeros(num_labels)
            one_hot[np.argmax(counts)] = 1
            output.append(one_hot)
        elif kind == 'argmax':
            density = counts / len(chunk)
            if density.max() < label_majority_ratio:
                output.append(num_labels)  # Add one extra class if no label is dominant
            else:
                output.append(np.argmax(counts))
    if pad_end:
        return output
    else:
        return np.array(output)

def windowed_timestamps(
    timestamps,
    frame_length,
    frame_step=None,
    pad_end=False,
    kind='center'
):    
    """Generates timestamps that correspond to STFTs"""
    # Timestamps should be a single vector (int-likes)
    timestamps = np.asarray(timestamps)
    if not timestamps.ndim == 1:
        raise ValueError('Timestamps must be a vector')
    # Kind determines how timestamps in each window should be processed
    if not kind in {'center', 'start', 'end', None}:
        raise ValueError('`kind` must be in {center, start, end, None}')
    # Let frame_step default to one full frame_length
    frame_step = frame_length if frame_step is None else frame_step
    # Process timestamps with a sliding window. TODO: vectorize?
    output = []
    for i in range(0, len(timestamps), frame_step):
        chunk = timestamps[i:i+frame_length]
        # Ignore incomplete end chunk unless padding is enabled
        if len(chunk) < frame_length and not pad_end:
            continue
        if kind == None:
            output.append(chunk)
        elif kind == 'center':
            delta = (chunk[-1] - chunk[0])
            output.append(chunk[0] + delta/2)
        elif kind == 'start':
            output.append(chunk[0])
        elif kind == 'end':
            output.append(chunk[-1])
    if pad_end:
        return output
    else:        
        return np.array(output)    


def windowed_signals(
    signals,
    frame_length,
    frame_step=None,
    pad_end=False
):
    """Generates signal segments of size frame_length"""
    # Let frame_step default to one full frame_length
    frame_step = frame_length if frame_step is None else frame_step
    # Process signals with a sliding window
    output = []
    for i in range(0, len(signals), frame_step):
        chunk = signals[i:i+frame_length]
        # Ignore incomplete end chunk unless padding is enabled
        if len(chunk) < frame_length and not pad_end:
            continue
        output.append(chunk)
    if pad_end:
        return output
    else:
        return np.array(output)


EPS=1e-10
def normalize(x, mean, std):
    '''Normalizes the given tensor with Standard scaler'''
    return (x - mean) / std

def rev_normalize(x, mean, std):
    '''Undo normalization with Standard scaler'''
    return x*std + mean


def normalize_min_max(x, _min, _max):
    '''Normalizes given tensor with MinMax scaler'''
    return (x-_min)/(_max-_min)


def meter_per_sec_squared2g(x):
    '''Transforms acceleration in m/s^2 to g unit'''
    return x/9.80665

def timestamps_to_tensor(x_ts):

    x_ts = np.asarray(x_ts)
    
    nanoseconds = x_ts.astype('datetime64[ns]').astype(np.int64)

    ts_tensor = torch.from_numpy(nanoseconds).float() / 1e9
    
    return ts_tensor

def capture24toSTFT(X, Y, T, pid):
    """
    Convert Capture24 windowed arrays:
        X:   (N, W, F)
        Y/T/pid: (N,)
    into time-step arrays:
        X1:  (N*W, F)
        Y1/T1/pid1: (N*W,)
    """
    if X.ndim != 3:
        raise ValueError(f'Expected X.ndim == 3, got X.shape={X.shape}')

    N, W, F = X.shape
    X1 = einops.rearrange(X, 'N W F -> (N W) F')
    Y1 = np.repeat(Y, W)
    T1 = np.repeat(T, W)
    pid1 = np.repeat(pid, W)
    return X1, Y1, T1, pid1