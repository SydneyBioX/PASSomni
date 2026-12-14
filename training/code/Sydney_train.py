import os
import cmat
import argparse
import random
import numpy as np
import math
import src.config
import src.Dataset
import src.utils
import src.models
import src.samplers
from datetime import datetime
import torch
import pytorch_lightning as pl
import wandb
from pytorch_lightning.loggers import WandbLogger
from pytorch_lightning.callbacks.early_stopping import EarlyStopping
from pytorch_lightning.callbacks import ModelCheckpoint
import copy
import pandas as pd
from sklearn.model_selection import GroupKFold
import pyreadr
from sklearn.metrics import f1_score

Sensor = "Thigh"

def build_encoded_class_weights(dataset, algorithm_args, num_output_classes):
    """
    Convert YAML-style loss_class_weights into a dense class-weight vector
    aligned with encoded training labels.

    Rules:
    - labels are encoded using dataset.encode_labels()
    - unspecified classes default to 1.0
    - "other" is forced to weight 0.5
    - extra class at index num_output_classes-1 (no majority class) is forced to 0.9
    """
    raw_cfg = algorithm_args.get("loss_class_weights", None)
    weights = np.ones(num_output_classes, dtype=np.float32)

    # 1) Apply user-specified weights after dataset-style encoding
    if raw_cfg is not None:
        for item in raw_cfg:
            raw_label = item["label"]
            weight = float(item["weight"])

            encoded = dataset.encode_labels(pd.Series([raw_label]))
            encoded_label = int(encoded.iloc[0])
            weights[encoded_label] = weight
            
            print(f'raw loss label {raw_label} -> encoded {encoded_label}, weight={weight}')

    # 2) Force "other" class to 0 if resolvable
    try:
        other_encoded = int(dataset.encode_labels(pd.Series(["other"])).iloc[0])
        weights[other_encoded] = 0.9
    except Exception:
        pass

    # 3) Force extra "no majority class" class to 0
    # output_shapes = num_classes + 1 when windowed_labels_kind == 'argmax'
    if num_output_classes != dataset.num_classes:
        extra_class_idx = num_output_classes - 1
        weights[extra_class_idx] = 0.9
    
    return weights.tolist()

def _resolve_root_dirs(root_dir):
    if isinstance(root_dir, (str, os.PathLike)):
        return [os.fspath(root_dir)]
    return [os.fspath(x) for x in root_dir]


def _get_sydney_common_filenames(root_dir, skip_files=None):
    root_paths = _resolve_root_dirs(root_dir)
    skip_files = set(skip_files or [])

    common = None
    for root in root_paths:
        files = {
            fn for fn in os.listdir(root)
            if os.path.isfile(os.path.join(root, fn)) and fn not in skip_files
        }
        common = files if common is None else common.intersection(files)

    return sorted(common) if common is not None else []


def _normalize_capture24_subject_id(pid_value):
    pid_value = str(pid_value)
    pid_value = os.path.basename(pid_value)
    while True:
        stem, suffix = os.path.splitext(pid_value)
        if suffix == '':
            return pid_value
        pid_value = stem

def _get_capture24_subjects(ds_path):
    if isinstance(ds_path, (list, tuple)):
        if len(ds_path) != 1:
            return None
        ds_path = ds_path[0]

    ds_path = os.fspath(ds_path)
    pid = None

    if os.path.isdir(ds_path):
        pid_path = os.path.join(ds_path, 'pid.npy')
        if os.path.exists(pid_path):
            pid = np.load(pid_path, allow_pickle=True)
    elif ds_path.endswith('.npz') and os.path.isfile(ds_path):
        data = np.load(ds_path, allow_pickle=True)
        if 'pid' in data.files:
            pid = data['pid']
        elif 'arr_3' in data.files:
            pid = data['arr_3']

    if pid is None:
        return None

    return sorted({
        _normalize_capture24_subject_id(_pid)
        for _pid in pid
    })

def _get_common_subjects(ds_path):
    capture24_subjects = _get_capture24_subjects(ds_path)
    if capture24_subjects is not None:
        return capture24_subjects

    if isinstance(ds_path, (str, os.PathLike)):
        return sorted([
            fn for fn in os.listdir(ds_path)
            if os.path.isfile(os.path.join(ds_path, fn))
        ])

    common = None
    for root in ds_path:
        files = {
            fn for fn in os.listdir(root)
            if os.path.isfile(os.path.join(root, fn))
        }
        common = files if common is None else common.intersection(files)

    return sorted(common) if common is not None else []


def evaluate_testset(trainer, model, test_dl, test_dataset, config):
    if test_dl is None or test_dataset is None:
        return None, None, None, None

    device = model.device if hasattr(model, "device") else next(model.parameters()).device
    model.eval()

    y_true_all = []
    y_pred_all = []

    with torch.no_grad():
        for batch in test_dl:
            if len(batch) == 3:
                x, y, mask = batch
            elif len(batch) == 2:
                x, y = batch
                mask = None
            else:
                raise ValueError(f"Unexpected batch format with length {len(batch)}")

            if isinstance(x, (list, tuple)):
                x = [xx.to(device) if isinstance(xx, torch.Tensor) else xx for xx in x]
            else:
                x = x.to(device)

            y = y.to(device)

            y_hat = model(x)
            y_pred = torch.argmax(y_hat, dim=-1)

            if mask is not None:
                mask = mask.to(device)
                valid = mask > 0
                y_true_all.append(y[valid].detach().cpu().reshape(-1))
                y_pred_all.append(y_pred[valid].detach().cpu().reshape(-1))
            else:
                y_true_all.append(y.detach().cpu().reshape(-1))
                y_pred_all.append(y_pred.detach().cpu().reshape(-1))

    if len(y_true_all) == 0 or len(y_pred_all) == 0:
        return None, None, None, None

    y_true = torch.cat(y_true_all).reshape(-1).cpu().numpy()
    y_pred = torch.cat(y_pred_all).reshape(-1).cpu().numpy()

    cm = cmat.ConfusionMatrix.create(y_true, y_pred)

    eval_metrics = config.EVAL_METRIC

    if isinstance(eval_metrics, str):
        score = src.utils.get_score(cm, eval_metrics)
        return cm, score, y_true, y_pred

    if isinstance(eval_metrics, (list, tuple)):
        scores = {}
        for metric_name in eval_metrics:
            scores[metric_name] = src.utils.get_score(cm, metric_name)
        return cm, scores, y_true, y_pred

    raise TypeError(
        f"config.EVAL_METRIC must be a string or a list/tuple of strings, "
        f"got {type(eval_metrics)}"
    )

def _parse_trainer_device_config(device_config):
    """Normalize config/CLI device values for Lightning Trainer."""
    if device_config is None:
        return {'accelerator': 'cpu', 'devices': 1}

    if isinstance(device_config, str):
        normalized = device_config.strip().lower()
        if normalized == 'cpu':
            return {'accelerator': 'cpu', 'devices': 1}
        if normalized.startswith('cuda:'):
            return {'accelerator': 'gpu', 'devices': [int(normalized.split(':', 1)[1])]}
        if normalized.isdigit():
            return {'accelerator': 'gpu', 'devices': [int(normalized)]}
        raise ValueError(f'Unsupported device string "{device_config}"')

    if isinstance(device_config, int):
        return {'accelerator': 'gpu', 'devices': [device_config]}

    if isinstance(device_config, (list, tuple)):
        devices = []
        for device in device_config:
            if isinstance(device, str):
                normalized = device.strip().lower()
                if normalized.startswith('cuda:'):
                    devices.append(int(normalized.split(':', 1)[1]))
                elif normalized.isdigit():
                    devices.append(int(normalized))
                else:
                    raise ValueError(f'Unsupported device entry "{device}"')
            else:
                devices.append(int(device))
        return {'accelerator': 'gpu', 'devices': devices}

    raise TypeError(f'Unsupported NUM_GPUS/device value: {device_config}')

# Move to model.py?
class TestEvalCallback(pl.Callback):
    def __init__(self, test_dl, test_dataset, config, wandb_logger=None):
        super().__init__()
        self.test_dl = test_dl
        self.test_dataset = test_dataset
        self.config = config
        self.wandb_logger = wandb_logger
        self.test_history = []

    def on_train_epoch_end(self, trainer, pl_module):
        if self.test_dl is None or self.test_dataset is None:
            return


        cm, score, y_true, y_pred = evaluate_testset(
            trainer=trainer,
            model=pl_module,
            test_dl=self.test_dl,
            test_dataset=self.test_dataset,
            config=self.config
        )
        if score is None:
            return

        epoch_num = trainer.current_epoch + 1

        # Single metric
        if isinstance(score, (int, float)):
            metric_name = self.config.EVAL_METRIC
            print(
                f"[Epoch {epoch_num}] test_{metric_name}: {score}",
                flush=True
            )

            pl_module.log(
                f"test_{metric_name}",
                score,
                prog_bar=True,
                logger=True,
                on_step=False,
                on_epoch=True
            )

            if self.wandb_logger is not None:
                self.wandb_logger.log_metrics(
                    {f"test_{metric_name}": score},
                    step=trainer.global_step
                )

            self.test_history.append({
                "epoch": epoch_num,
                f"test_{metric_name}": score
            })
            return

        # Multiple metrics
        if isinstance(score, dict):
            printable = ", ".join(
                [f"test_{metric_name}: {metric_value}" for metric_name, metric_value in score.items()]
            )
            print(
                f"[Epoch {epoch_num}] {printable}",
                flush=True
            )

            log_dict = {}
            history_entry = {"epoch": epoch_num}

            for metric_name, metric_value in score.items():
                log_name = f"test_{metric_name}"

                pl_module.log(
                    log_name,
                    metric_value,
                    prog_bar=False,   
                    logger=True,
                    on_step=False,
                    on_epoch=True
                )

                log_dict[log_name] = metric_value
                history_entry[log_name] = metric_value

            if self.wandb_logger is not None:
                self.wandb_logger.log_metrics(
                    log_dict,
                    step=trainer.global_step
                )

            self.test_history.append(history_entry)
            return

        raise TypeError(f"Unexpected score type: {type(score)}")

def train(config, ds_path=None, loso=False):
    """Starts model training with the given config and dataset path

    Parameters
    ----------
    config (src.config.Config)
    ds_path (str)
    loso (bool): Whether a leave-one-out CV is performed

    Returns
    -------
    (pytorch_lightning.LightningModule): (best) trained model
    (cmat.ConfusionMatrix): (best) test results as confusion matrix object
    (dict): (best) all recorded metrics during training in a dict

    """
    # Set all seeds:
    torch.manual_seed(config.SEED)
    torch.cuda.manual_seed(config.SEED)
    torch.cuda.manual_seed_all(config.SEED)
    np.random.seed(config.SEED)
    random.seed(config.SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    ds_path = config.TRAIN_DATA if ds_path is None else ds_path
    cmat_path = f'{config.CONFIG_PATH}/cmats/'
    if config.VALID_SPLIT=='test':
        valid_subjects = config.TEST_SUBJECTS.copy()
        valid_split = 0.0
    elif type(config.VALID_SPLIT) == list:
        valid_subjects = config.VALID_SPLIT
        valid_split = 0.0
    else:
        valid_subjects = None
        valid_split = config.VALID_SPLIT
    current_iter = 0
    best_model = None
    best_cmat = None
    best_score = None
    best_args = None
    best_logs = None
    # Iterate over all dataset configs if given
    ds_args=config.DATASET_ARGS
    print(f'Dataset arguments: {ds_args}', flush=True)
        # Iterate over all model configs if given
    args=config.ALGORITHM_ARGS
            ######### Train with given args ##########
    print(f'Evaluating arguments: {args}', flush=True)

    # Create the dataset
    train_skip_files = list(config.TEST_SUBJECTS)
    if valid_subjects:
        train_skip_files = list(set(train_skip_files + list(valid_subjects)))

    dataset = src.Dataset.get_dataset(
        dataset_name=config.DATASET,
        dataset_args=ds_args,
        root_dir=ds_path,
        num_classes=config.num_classes,
        label_map=config.label_index,
        replace_classes=config.replace_classes,
        config_path=config.CONFIG_PATH,
        skip_files=train_skip_files,
        name_label_map=config.class_name_label_map
    )
    # Split into train and validation
    valid_amount = int(np.floor(len(dataset)*valid_split))
    train_amount = len(dataset) - valid_amount
    train_ds, valid_ds = torch.utils.data.random_split(
        dataset,
        lengths=[train_amount, valid_amount],
        generator=torch.Generator().manual_seed(config.SEED)
    )
    if loso or valid_subjects is not None:
        all_subjects = _get_common_subjects(ds_path)
        valid_subjects_set = set(valid_subjects) if valid_subjects is not None else set()
        skip_files = [x for x in all_subjects if x not in valid_subjects_set]

        valid_ds = src.Dataset.get_dataset(
            dataset_name=config.DATASET,
            dataset_args=ds_args,
            root_dir=ds_path,
            config_path=config.CONFIG_PATH,
            num_classes=config.num_classes,
            label_map=config.label_index,
            replace_classes=config.replace_classes,
            skip_files=skip_files,
            valid_mode=True,
            name_label_map=config.class_name_label_map
        )
        if valid_subjects is not None: print(f'Valid subjects: {valid_subjects}')
    # Create the dataloaders
    collate_fn = dataset.collate_fn if hasattr(dataset, 'collate_fn') else None
    # Subsample train if needed:
    subsample_perc = ds_args['subsample_perc'] \
            if 'subsample_perc' in ds_args else 1.0
    if subsample_perc == 1.0 and type(subsample_perc)==float:
        sampler = torch.utils.data.RandomSampler(
            data_source=train_ds,
            num_samples=len(train_ds)
        )
    else:
        sampler = src.samplers.ActivitySubsetRandomSampler(
            data_source=train_ds,
            samples_per_activity=subsample_perc,
            num_acts=config.num_classes
        )
    train_dl = torch.utils.data.DataLoader(
        dataset=train_ds,
        batch_size=args['batch_size'],
        sampler=sampler,
        num_workers=config.NUM_WORKERS,
        collate_fn=collate_fn
    )
    valid_dl = torch.utils.data.DataLoader(
        dataset=valid_ds,
        batch_size=args['batch_size'],
        shuffle=False,
        num_workers=config.NUM_WORKERS,
        collate_fn=collate_fn
    )

    if len(config.TEST_SUBJECTS) != 0:
        all_subjects = _get_common_subjects(ds_path)
        test_subjects_set = set(config.TEST_SUBJECTS)

        # Keep only TEST_SUBJECTS in the test dataset
        test_skip_files = [x for x in all_subjects if x not in test_subjects_set]

        test_dataset = src.Dataset.get_dataset(
            dataset_name=config.DATASET,
            dataset_args=ds_args,
            root_dir=ds_path,
            config_path=config.CONFIG_PATH,
            num_classes=config.num_classes,
            label_map=config.label_index,
            replace_classes=config.replace_classes,
            skip_files=test_skip_files,
            test_mode=True,
            inference_mode=False,
            name_label_map=config.class_name_label_map
        )

        test_collate_fn = test_dataset.collate_fn if hasattr(test_dataset, 'collate_fn') else None

        test_dl = torch.utils.data.DataLoader(
            dataset=test_dataset,
            batch_size=args['batch_size'],
            shuffle=False,
            num_workers=config.NUM_WORKERS,
            collate_fn=test_collate_fn,
        )
    else:
        test_dataset = None
        test_dl = None
    
    _epochs = args['epochs']
    total_step_count = len(train_dl)*_epochs
    val_after_nth_step = args['val_after_nth_step'] if 'val_after_nth_step' in args else 500
    val_check_interval = val_after_nth_step/len(train_dl)
    if val_check_interval <= 1:
        check_val_every_n_epoch = 1
    else:
        check_val_every_n_epoch = int(val_check_interval)
        val_check_interval = 1.0
    train_data_roots = config.TRAIN_DATA
    n_channel = len(train_data_roots) \
            if isinstance(train_data_roots, (list, tuple)) else 1
    args.update({
    'input_dim': dataset.feature_dim,
    'output_dim': dataset.output_shapes,
    'total_step_count': total_step_count,
    'sequence_length': ds_args['sequence_length'],
    'n_channel': n_channel
    })

    # Build class weight vector using dataset.encode_labels()
    if 'loss_class_weights' in args:
        args['class_weights_vector'] = build_encoded_class_weights(
            dataset=dataset,
            algorithm_args=args,
            num_output_classes=dataset.output_shapes
        )
        print('Encoded class_weights_vector:', args['class_weights_vector'], flush=True)

    print('Create the model')
    if args["downstream_model_path"] is not None:
        model = src.models.DownstreamMLP.load_from_checkpoint(
            checkpoint_path=args["downstream_model_path"],
            args=args
        )    
    else:
        model = src.models.get_model(
        algorithm_name=config.ALGORITHM,
        algorithm_args=args
        )

    # Init a trainer and fit
    # Stores all metrics in a dict
    cp_path = config.CONFIG_PATH
    cp_name = str(
        datetime.today()
    ).replace(':','_').replace(' ','__').replace('.','_')

    history_logger = src.models.MetricsHistoryLogger()
    loggers = [history_logger]

    if config.WANDB:
        wandb_logger = WandbLogger(
            project="wearable-downstream-seperate",
            name=cp_name,
            save_dir=cp_path,
            log_model=True
        )

        wandb_logger.log_hyperparams(ds_args)
        wandb_logger.log_hyperparams(vars(args) if hasattr(args, "__dict__") else args)
        wandb_logger.log_hyperparams({
            "Algorithm": config.ALGORITHM,
            "Dataset": config.DATASET,
            "Train_DS_size": len(dataset),
        })

        loggers.append(wandb_logger)

    callbacks = []
    
    if config.EARLY_STOPPING:
        callbacks.append(EarlyStopping(
            monitor="val_MulticlassF1Score()",
            mode="max",
            min_delta=0.00,
            patience=5,
            verbose=True
        ))

    test_eval_callback = None
    if test_dl is not None:
        test_eval_callback = TestEvalCallback(
            test_dl=test_dl,
            test_dataset=test_dataset,
            config=config,
            wandb_logger=wandb_logger if config.WANDB else None
        )
        callbacks.append(test_eval_callback)


    checkpoint_best = ModelCheckpoint(
        monitor='val_MulticlassF1Score()',
        dirpath=cp_path,
        filename=f"{Sensor}-best-{{epoch}}-{{val_MulticlassF1Score():.4f}}",
        save_top_k=1,
        mode='max',
        verbose=True
    )
    callbacks.append(checkpoint_best)
    
    trainer_device_kwargs = _parse_trainer_device_config(config.NUM_GPUS)
    print(f'Using trainer device config: {trainer_device_kwargs}', flush=True)
    trainer = pl.Trainer(
        logger=loggers,
        max_epochs=args['epochs'],
        log_every_n_steps=5,
        check_val_every_n_epoch=check_val_every_n_epoch,
        val_check_interval=val_check_interval,
        callbacks=callbacks,
        **trainer_device_kwargs
    )

    trainer.fit(model, train_dl, valid_dl)

    ######### Final Test of given args #########
    if test_dl is not None:
        cm, score, _, _ = evaluate_testset(
            trainer=trainer,
            model=model,
            test_dl=test_dl,
            test_dataset=test_dataset,
            config=config
        )

        if cm is not None and score is not None:
            cmat_args = args.copy()
            cmat_args.update(ds_args.copy())
            cmat_args.update({
                'algorithm': config.ALGORITHM,
                'dataset': config.DATASET
            })

            if config.STORE_CMATS:
                src.utils.save_intermediate_cmat(
                    path=cmat_path,
                    filename='args_'+str(current_iter).zfill(6)+'.pkl',
                    args=cmat_args,
                    cmats=cm,
                    valid_subjects=config.TEST_SUBJECTS
                )

            if config.WANDB:
                wandb_logger.log_metrics({f"test_{config.EVAL_METRIC}": score})

            if best_score is None or score > best_score:
                best_state_dict = copy.deepcopy(model.state_dict())
                best_cmat = copy.deepcopy(cm)
                best_score = score
                best_logs = copy.deepcopy(history_logger.history)
                best_args = copy.deepcopy(cmat_args)

                if test_eval_callback is not None:
                    best_logs["epoch_test_metrics"] = copy.deepcopy(test_eval_callback.test_history)
    current_iter += 1
    print(f'Best score: {best_score}, with best args: {best_args}')
    return best_state_dict, best_cmat, best_logs, best_args

def train_5fold_sydney(config, ds_path=None):
    torch.manual_seed(config.SEED)
    torch.cuda.manual_seed(config.SEED)
    torch.cuda.manual_seed_all(config.SEED)
    np.random.seed(config.SEED)
    random.seed(config.SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    ds_path = config.TRAIN_DATA if ds_path is None else ds_path
    cmat_path = f'{config.CONFIG_PATH}/cmats/'
    os.makedirs(cmat_path, exist_ok=True)

    ds_args = config.DATASET_ARGS
    base_args = copy.deepcopy(config.ALGORITHM_ARGS)

    all_files = _get_sydney_common_filenames(ds_path)
    groups = np.asarray(all_files)

    gkf = GroupKFold(n_splits=5)

    fold_summaries = []
    all_fold_results = []

    best_fold_f1 = -np.inf
    best_fold_ckpt_path = None
    best_fold_args = None

    for fold, (trainval_idx, test_idx) in enumerate(gkf.split(all_files, groups=groups)):
        print(f"\n========== Fold {fold + 1}/5 ==========", flush=True)

        if fold <= 3:
            continue

        args = copy.deepcopy(base_args)

        test_files = [all_files[i] for i in test_idx]
        trainval_files = [all_files[i] for i in trainval_idx]

        rng = np.random.default_rng(config.SEED + fold)
        rng.shuffle(trainval_files)

        valid_split = config.VALID_SPLIT if isinstance(config.VALID_SPLIT, float) else 0.2
        valid_amount = int(np.floor(len(trainval_files) * valid_split))

        valid_files = trainval_files[:valid_amount]
        train_files = trainval_files[valid_amount:]

        print(
            f"Fold {fold}: train={len(train_files)}, "
            f"valid={len(valid_files)}, test={len(test_files)}",
            flush=True
        )

        train_set = set(train_files)
        valid_set = set(valid_files)
        test_set = set(test_files)

        train_skip_files = [fn for fn in all_files if fn not in train_set]
        valid_skip_files = [fn for fn in all_files if fn not in valid_set]
        test_skip_files = [fn for fn in all_files if fn not in test_set]

        train_ds_args = copy.deepcopy(ds_args)
        valid_ds_args = copy.deepcopy(ds_args)
        test_ds_args = copy.deepcopy(ds_args)

        train_ds_args["force_norm_comp"] = True
        valid_ds_args["force_norm_comp"] = False
        test_ds_args["force_norm_comp"] = False

        dataset = src.Dataset.get_dataset(
            dataset_name=config.DATASET,
            dataset_args=train_ds_args,
            root_dir=ds_path,
            num_classes=config.num_classes,
            label_map=config.label_index,
            replace_classes=config.replace_classes,
            config_path=config.CONFIG_PATH,
            skip_files=train_skip_files,
            name_label_map=config.class_name_label_map
        )
        
        valid_ds = src.Dataset.get_dataset(
            dataset_name=config.DATASET,
            dataset_args=valid_ds_args,
            root_dir=ds_path,
            config_path=config.CONFIG_PATH,
            num_classes=config.num_classes,
            label_map=config.label_index,
            replace_classes=config.replace_classes,
            skip_files=valid_skip_files,
            valid_mode=True,
            name_label_map=config.class_name_label_map
        )

        test_dataset = src.Dataset.get_dataset(
            dataset_name=config.DATASET,
            dataset_args=test_ds_args,
            root_dir=ds_path,
            config_path=config.CONFIG_PATH,
            num_classes=config.num_classes,
            label_map=config.label_index,
            replace_classes=config.replace_classes,
            skip_files=test_skip_files,
            test_mode=True,
            inference_mode=False,
            name_label_map=config.class_name_label_map
        )

        collate_fn = dataset.collate_fn if hasattr(dataset, 'collate_fn') else None
        valid_collate_fn = valid_ds.collate_fn if hasattr(valid_ds, 'collate_fn') else None
        test_collate_fn = test_dataset.collate_fn if hasattr(test_dataset, 'collate_fn') else None

        subsample_perc = ds_args['subsample_perc'] if 'subsample_perc' in ds_args else 1.0

        if subsample_perc == 1.0 and type(subsample_perc) == float:
            sampler = torch.utils.data.RandomSampler(
                data_source=dataset,
                num_samples=len(dataset)
            )
        else:
            sampler = src.samplers.ActivitySubsetRandomSampler(
                data_source=dataset,
                samples_per_activity=subsample_perc,
                num_acts=config.num_classes
            )

        train_dl = torch.utils.data.DataLoader(
            dataset=dataset,
            batch_size=args['batch_size'],
            sampler=sampler,
            num_workers=config.NUM_WORKERS,
            collate_fn=collate_fn
        )

        valid_dl = torch.utils.data.DataLoader(
            dataset=valid_ds,
            batch_size=args['batch_size'],
            shuffle=False,
            num_workers=config.NUM_WORKERS,
            collate_fn=valid_collate_fn
        )

        test_dl = torch.utils.data.DataLoader(
            dataset=test_dataset,
            batch_size=args['batch_size'],
            shuffle=False,
            num_workers=config.NUM_WORKERS,
            collate_fn=test_collate_fn
        )

        _epochs = args['epochs']
        total_step_count = len(train_dl) * _epochs

        val_after_nth_step = args['val_after_nth_step'] if 'val_after_nth_step' in args else 500
        val_check_interval = val_after_nth_step / len(train_dl)

        if val_check_interval <= 1:
            check_val_every_n_epoch = 1
        else:
            check_val_every_n_epoch = int(val_check_interval)
            val_check_interval = 1.0

        train_data_roots = config.TRAIN_DATA
        n_channel = len(train_data_roots) if isinstance(train_data_roots, (list, tuple)) else 1

        args.update({
            'input_dim': dataset.feature_dim,
            'output_dim': dataset.output_shapes,
            'total_step_count': total_step_count,
            'sequence_length': ds_args['sequence_length'],
            'n_channel': n_channel,
        })

        if 'loss_class_weights' in args:
            args['class_weights_vector'] = build_encoded_class_weights(
                dataset=dataset,
                algorithm_args=args,
                num_output_classes=dataset.output_shapes
            )
            print('Encoded class_weights_vector:', args['class_weights_vector'], flush=True)

        print('Create the model', flush=True)

        if args["downstream_model_path"] is not None:
            model = src.models.DownstreamMLP.load_from_checkpoint(
                checkpoint_path=args["downstream_model_path"],
                args=args,
                strict=False
            )
            model.algorithm_args = args
            model.hparams["args"] = args
        else:
            model = src.models.get_model(
                algorithm_name=config.ALGORITHM,
                algorithm_args=args
            )

        cp_path = config.CONFIG_PATH
        cp_name = str(datetime.today()).replace(':', '_').replace(' ', '__').replace('.', '_')
        fold_name = f"{cp_name}_fold_{fold}"

        history_logger = src.models.MetricsHistoryLogger()
        loggers = [history_logger]
        wandb_logger = None

        if config.WANDB:
            wandb_logger = WandbLogger(
                project="wearable-downstream-seperate",
                name=fold_name,
                save_dir=cp_path,
                log_model=True
            )

            wandb_logger.log_hyperparams(ds_args)
            wandb_logger.log_hyperparams(args)
            wandb_logger.log_hyperparams({
                "Algorithm": config.ALGORITHM,
                "Dataset": config.DATASET,
                "Train_DS_size": len(dataset),
                "Valid_DS_size": len(valid_ds),
                "Test_DS_size": len(test_dataset),
                "Fold": fold,
            })

            loggers.append(wandb_logger)

        callbacks = []

        if config.EARLY_STOPPING:
            callbacks.append(EarlyStopping(
                monitor="val_MulticlassF1Score()",
                mode="max",
                min_delta=0.00,
                patience=5,
                verbose=True
            ))

        checkpoint_best = ModelCheckpoint(
            monitor='val_MulticlassF1Score()',
            dirpath=cp_path,
            filename=f"{Sensor}-fold{fold}-best-{{epoch}}-{{val_MulticlassF1Score():.4f}}",
            save_top_k=1,
            mode='max',
            verbose=True
        )
        callbacks.append(checkpoint_best)

        trainer_device_kwargs = _parse_trainer_device_config(config.NUM_GPUS)
        print(f'Using trainer device config: {trainer_device_kwargs}', flush=True)

        trainer = pl.Trainer(
            logger=loggers,
            max_epochs=args['epochs'],
            log_every_n_steps=5,
            check_val_every_n_epoch=check_val_every_n_epoch,
            val_check_interval=val_check_interval,
            callbacks=callbacks,
            **trainer_device_kwargs
        )

        trainer.fit(model, train_dl, valid_dl)

        final_model_path = os.path.join(cp_path, f"{Sensor}-fold{fold}-final.ckpt")
        trainer.save_checkpoint(final_model_path)
        print(f"Saved final model: {final_model_path}", flush=True)

        # ==========================================================
        # Important: reload current fold best model before testing
        # ==========================================================
        best_ckpt_path = checkpoint_best.best_model_path
        print(f"Reload best model for fold {fold}: {best_ckpt_path}", flush=True)

        best_model = src.models.DownstreamMLP.load_from_checkpoint(
            checkpoint_path=best_ckpt_path,
            args=args,
            map_location="cpu",
            strict=False
        )
        best_model.to(next(model.parameters()).device)
        best_model.algorithm_args = args
        best_model.hparams["args"] = args

        cm, score, y_true, y_pred = evaluate_testset(
            trainer=trainer,
            model=best_model,
            test_dl=test_dl,
            test_dataset=test_dataset,
            config=config
        )

        if y_true is not None and y_pred is not None:
            fold_df = pd.DataFrame({
                "fold": fold,
                "y_true": y_true,
                "y_pred": y_pred,
                "correct": (y_true == y_pred)
            })

            fold_df.to_csv(
                f"../results/CV_Sydney/result_{Sensor}_balanced_fold_{fold}.csv",
                index=False
            )

            all_fold_results.append(fold_df)

            test_f1 = f1_score(
                y_true,
                y_pred,
                average="macro",
                zero_division=0
            )
        else:
            test_f1 = np.nan

        print(f"Fold {fold}: test macro F1 = {test_f1}", flush=True)

        if cm is not None and config.STORE_CMATS:
            cmat_args = args.copy()
            cmat_args.update(ds_args.copy())
            cmat_args.update({
                'algorithm': config.ALGORITHM,
                'dataset': config.DATASET,
                'fold': fold,
            })

            src.utils.save_intermediate_cmat(
                path=cmat_path,
                filename=f'fold_{fold}_cmat.pkl',
                args=cmat_args,
                cmats=cm,
                valid_subjects=test_files
            )

        fold_summaries.append({
            "fold": fold,
            "score": score,
            "test_f1": test_f1,
            "best_model_path": best_ckpt_path,
            "final_model_path": final_model_path,
            "n_train_files": len(train_files),
            "n_valid_files": len(valid_files),
            "n_test_files": len(test_files),
        })

        if not np.isnan(test_f1) and test_f1 > best_fold_f1:
            best_fold_f1 = test_f1
            best_fold_ckpt_path = best_ckpt_path
            best_fold_args = copy.deepcopy(args)

        if config.WANDB:
            wandb.finish()

    results_df = pd.DataFrame(fold_summaries)
    results_path = os.path.join("../results/CV_Sydney", f"sydney_5fold_results_{Sensor}.csv")
    results_df.to_csv(results_path, index=False)

    if len(all_fold_results) > 0:
        all_pred_df = pd.concat(all_fold_results, ignore_index=True)
        all_pred_path = os.path.join("../results/CV_Sydney", f"sydney_5fold_predictions_{Sensor}.csv")
        all_pred_df.to_csv(all_pred_path, index=False)
        print(f"Saved all fold predictions to {all_pred_path}", flush=True)

    print(f"Saved Sydney 5-fold results to {results_path}", flush=True)
    print(f"Best fold ckpt: {best_fold_ckpt_path}", flush=True)
    print(f"Best fold test macro F1: {best_fold_f1}", flush=True)

    # ==========================================================
    # Final training on all Sydney data from scratch
    # ==========================================================

    print("\n========== Final training on all Sydney data from scratch ==========", flush=True)

    # Final model should be trained from scratch using all data.
    final_args = copy.deepcopy(base_args)
    final_args["epochs"] = 40

    # ----------------------------------------------------------
    # Final dataset normalization
    # ----------------------------------------------------------
    # For final training:
    #   force_norm_comp=True
    #   compute mean/std using all final training data.
    final_ds_args = copy.deepcopy(ds_args)
    final_ds_args["force_norm_comp"] = True

    full_dataset = src.Dataset.get_dataset(
        dataset_name=config.DATASET,
        dataset_args=final_ds_args,
        root_dir=ds_path,
        num_classes=config.num_classes,
        label_map=config.label_index,
        replace_classes=config.replace_classes,
        config_path=config.CONFIG_PATH,
        skip_files=[],
        name_label_map=config.class_name_label_map
    )

    full_collate_fn = full_dataset.collate_fn if hasattr(full_dataset, "collate_fn") else None

    subsample_perc = final_ds_args["subsample_perc"] if "subsample_perc" in final_ds_args else 1.0

    if subsample_perc == 1.0 and type(subsample_perc) == float:
        full_sampler = torch.utils.data.RandomSampler(
            data_source=full_dataset,
            num_samples=len(full_dataset)
        )
    else:
        full_sampler = src.samplers.ActivitySubsetRandomSampler(
            data_source=full_dataset,
            samples_per_activity=subsample_perc,
            num_acts=config.num_classes
        )

    full_train_dl = torch.utils.data.DataLoader(
        dataset=full_dataset,
        batch_size=final_args["batch_size"],
        sampler=full_sampler,
        num_workers=config.NUM_WORKERS,
        collate_fn=full_collate_fn
    )

    # ----------------------------------------------------------
    # Update final model arguments
    # ----------------------------------------------------------
    final_total_step_count = len(full_train_dl) * final_args["epochs"]

    train_data_roots = config.TRAIN_DATA
    final_n_channel = len(train_data_roots) if isinstance(train_data_roots, (list, tuple)) else 1

    final_args.update({
        "input_dim": full_dataset.feature_dim,
        "output_dim": full_dataset.output_shapes,
        "total_step_count": final_total_step_count,
        "sequence_length": final_ds_args["sequence_length"],
        "n_channel": final_n_channel,
    })

    if "loss_class_weights" in final_args:
        final_args["class_weights_vector"] = build_encoded_class_weights(
            dataset=full_dataset,
            algorithm_args=final_args,
            num_output_classes=full_dataset.output_shapes
        )
        print("Final encoded class_weights_vector:", final_args["class_weights_vector"], flush=True)

    # ----------------------------------------------------------
    # Initialize final model from scratch
    # ----------------------------------------------------------
    print("Create final model from scratch", flush=True)

    final_model = src.models.get_model(
        algorithm_name=config.ALGORITHM,
        algorithm_args=final_args
    )

    final_model.algorithm_args = final_args
    final_model.hparams["args"] = final_args

    # ----------------------------------------------------------
    # Logger
    # ----------------------------------------------------------
    final_cp_name = str(datetime.today()).replace(":", "_").replace(" ", "__").replace(".", "_")

    final_history_logger = src.models.MetricsHistoryLogger()
    final_loggers = [final_history_logger]

    final_wandb_logger = None

    if config.WANDB:
        final_wandb_logger = WandbLogger(
            project="wearable-downstream-seperate",
            name=f"{final_cp_name}_final_all_data_from_scratch",
            save_dir=config.CONFIG_PATH,
            log_model=True
        )

        final_wandb_logger.log_hyperparams(final_ds_args)
        final_wandb_logger.log_hyperparams(final_args)
        final_wandb_logger.log_hyperparams({
            "Algorithm": config.ALGORITHM,
            "Dataset": config.DATASET,
            "Train_DS_size": len(full_dataset),
            "final_training": True,
            "initialization": "scratch",
            "normalization": "compute_mean_std_on_all_final_training_data",
            "final_training_epochs": final_args["epochs"],
        })

        final_loggers.append(final_wandb_logger)

    # ----------------------------------------------------------
    # Checkpoint
    # ----------------------------------------------------------
    # No validation set is used in final training.
    # Therefore do not monitor val_MulticlassF1Score().
    final_checkpoint = ModelCheckpoint(
        monitor="train_loss",
        dirpath=config.CONFIG_PATH,
        filename=f"{Sensor}-final-all-data-from-scratch-best-{{epoch}}-{{train_loss:.4f}}",
        save_top_k=1,
        mode="min",
        verbose=True
    )

    # ----------------------------------------------------------
    # Trainer
    # ----------------------------------------------------------
    final_trainer_device_kwargs = _parse_trainer_device_config(config.NUM_GPUS)

    final_trainer = pl.Trainer(
        logger=final_loggers,
        max_epochs=final_args["epochs"],
        log_every_n_steps=5,
        callbacks=[final_checkpoint],
        **final_trainer_device_kwargs
    )

    final_trainer.fit(final_model, full_train_dl)

    # ----------------------------------------------------------
    # Save final model
    # ----------------------------------------------------------
    final_all_data_model_path = os.path.join(
        config.CONFIG_PATH,
        f"{Sensor}-final-all-data-from-scratch-{final_args['epochs']}epochs.ckpt"
    )

    final_trainer.save_checkpoint(final_all_data_model_path)

    print(f"Saved final all-data model to: {final_all_data_model_path}", flush=True)

    if final_wandb_logger is not None:
        wandb.finish()

    return fold_summaries

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Start ML training.')
    parser.add_argument('-p', '--params_path', required=False, type=str,
                        help='params path with config.yml file',
                        default='../params/models/downstream/Sydney/Wrist/config.yml')
    parser.add_argument('-d', '--dataset_path', required=False, type=str,
                        help='path to dataset.', default=None)
    parser.add_argument('--device', required=False, type=str,
                        help='Trainer device override, e.g. "cuda:1" or "cpu".',
                        default=None)
    args = parser.parse_args()
    config_path = args.params_path
    # Read config
    config = src.config.Config(config_path)
    if args.device is not None:
        config.NUM_GPUS = args.device
    ds_path = args.dataset_path
    #train(config, ds_path)
    train_5fold_sydney(config, ds_path)
