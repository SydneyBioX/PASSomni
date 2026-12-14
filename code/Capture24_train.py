import numpy as np
import pandas as pd
import requests
import os
from tqdm.auto import tqdm
import zipfile
from glob import glob
from sklearn.model_selection import StratifiedGroupKFold

from src.utils import load_all_and_make_windows
from src.Dataset import Capture24Dataset
import src.config
from src.utils import precompute_stft
import torch
from pytorch_lightning.loggers import WandbLogger
from pytorch_lightning.callbacks.early_stopping import EarlyStopping
from pytorch_lightning.callbacks import ModelCheckpoint
from Sydney_train import build_encoded_class_weights
from Sydney_train import _parse_trainer_device_config
import pytorch_lightning as pl
from datetime import datetime
import wandb
import random
from sklearn.metrics import f1_score
import copy


WINSEC = 30 # seconds
SAMPLE_RATE = 100 # Hz
N_JOBS = 5 # Set to higher number for quicker execution, but don't exceed max.

DATAFILES = f"../data/capture24/P[0-9][0-9][0-9].csv.gz"
ANNOFILE = f"../data/capture24/annotation-label-dictionary.csv"
ANNOLABEL = "Willetts2018" # Choose between WillettsSpecific2018, WillettsMET2018, DohertySpecific2018,...
                           # Walmsley2020, Willetts2018
SAVEFOLDER = f"../data/cache/capture24"

SEGMENT_NUM_WINDOWS = 10

device = "cuda:0" if torch.cuda.is_available() else "cpu"

if len(glob(f"{SAVEFOLDER}/*.npy")) == 4:
    X = np.load(f"{SAVEFOLDER}/X.npy")
    Y = np.load(f"{SAVEFOLDER}/Y.npy", allow_pickle=True)
    T = np.load(f"{SAVEFOLDER}/T.npy")
    pid = np.load(f"{SAVEFOLDER}/pid.npy", allow_pickle=True)

else:
    X, Y, T, pid = load_all_and_make_windows(
        datafiles=glob(DATAFILES),
        annofile=ANNOFILE, 
        out_dir=SAVEFOLDER, 
        anno_label=ANNOLABEL,
        sample_rate=SAMPLE_RATE,
        downsampling_method="linear",
        winsec=WINSEC,
        n_jobs=N_JOBS,
    )


config = src.config.Config("../params/models/downstream/Capture24/config.yml")
ds_args=config.DATASET_ARGS
base_args = copy.deepcopy(config.ALGORITHM_ARGS)

torch.manual_seed(config.SEED)
torch.cuda.manual_seed(config.SEED)
torch.cuda.manual_seed_all(config.SEED)
np.random.seed(config.SEED)
random.seed(config.SEED)

skf = StratifiedGroupKFold(n_splits=5)

X_stft = precompute_stft(X, n_fft = ds_args["n_fft"])
FRAMES_PER_WINDOW = X_stft.shape[1]

results = []
fold_test_scores = []
best_fold_f1 = -np.inf
best_fold_ckpt_path = None
best_fold_args = None

def numpy_mode(x):
    x = np.asarray(x).reshape(-1)
    values, counts = np.unique(x, return_counts=True)
    return values[np.argmax(counts)]

def evaluate_window_level_segmented(
    model,
    test_dl,
    fold,
    device,
    segment_num_windows,
    frames_per_window,
):
    model.to(device)
    model.eval()

    fold_results = []

    with torch.no_grad():
        for batch_idx, batch in enumerate(test_dl):
            if len(batch) == 3:
                x, y, mask = batch
            elif len(batch) == 2:
                x, y = batch
                mask = None
            else:
                raise ValueError(f"Unexpected batch length: {len(batch)}")

            x = x.to(device)
            y = y.to(device)

            if mask is not None:
                mask = mask.to(device)

            y_hat = model(x)
            y_pred_frame = torch.argmax(y_hat, dim=-1)

            y_pred_np = y_pred_frame.detach().cpu().numpy()
            y_true_np = y.detach().cpu().numpy()

            if mask is not None:
                mask_np = mask.detach().cpu().numpy()
            else:
                mask_np = np.ones_like(y_true_np, dtype=bool)

            rows = []

            B = y_true_np.shape[0]

            for b in range(B):
                for w in range(segment_num_windows):
                    start = w * frames_per_window
                    end = (w + 1) * frames_per_window

                    valid = mask_np[b, start:end] > 0

                    true_frames = y_true_np[b, start:end][valid]
                    pred_frames = y_pred_np[b, start:end][valid]

                    if len(true_frames) == 0:
                        continue

                    y_true_window = numpy_mode(true_frames)
                    y_pred_window = numpy_mode(pred_frames)

                    rows.append({
                        "fold": fold,
                        "batch_idx": batch_idx,
                        "sample_in_batch": b,
                        "window_in_segment": w,
                        "y_true": int(y_true_window),
                        "y_pred": int(y_pred_window),
                        "correct": int(y_true_window == y_pred_window),
                        "num_frames": int(len(true_frames)),
                    })

            if rows:
                fold_results.append(pd.DataFrame(rows))

    if len(fold_results) == 0:
        return pd.DataFrame(), np.nan

    fold_df = pd.concat(fold_results, ignore_index=True)

    test_f1 = f1_score(
        fold_df["y_true"],
        fold_df["y_pred"],
        average="macro"
    )

    return fold_df, test_f1


for fold, (train_index, test_index) in enumerate(skf.split(X, Y, pid)):

    if fold <= 1:
        continue

    args = copy.deepcopy(base_args)
    X_train0, X_test0 = X_stft[train_index], X_stft[test_index]
    Y_train0, Y_test0 = Y[train_index], Y[test_index]
    T_train0, T_test0 = T[train_index], T[test_index]
    pid_train0, pid_test0 = pid[train_index], pid[test_index]

    X_train, Y_train, T_train, pid_train, train_segment_meta = src.utils.make_stft_window_segments(
        X_stft=X_train0,
        Y=Y_train0,
        T=T_train0,
        pid=pid_train0,
        segment_num_windows=SEGMENT_NUM_WINDOWS,
        drop_last=True,
    )

    X_test, Y_test, T_test, pid_test, test_segment_meta = src.utils.make_stft_window_segments(
        X_stft=X_test0,
        Y=Y_test0,
        T=T_test0,
        pid=pid_test0,
        segment_num_windows=SEGMENT_NUM_WINDOWS,
        drop_last=True,
    )
    train_ds_args = copy.deepcopy(ds_args)
    test_ds_args = copy.deepcopy(ds_args)

    train_ds_args["force_norm_comp"] = True
    test_ds_args["force_norm_comp"] = False

    # TrainDataset
    dataset = Capture24Dataset(
        args=train_ds_args,
        root_dir=None,
        num_classes=config.num_classes,
        config_path="../params/models/downstream/Capture24",
        label_map=config.label_index,
        X=X_train,
        Y=Y_train,
        T=T_train,
        pid=pid_train,
    )
    
    valid_split = config.VALID_SPLIT

    valid_amount = int(np.floor(len(dataset)*valid_split))
    train_amount = len(dataset) - valid_amount
    train_ds, valid_ds = torch.utils.data.random_split(
        dataset,
        lengths=[train_amount, valid_amount],
        generator=torch.Generator().manual_seed(config.SEED)
    )
    collate_fn = dataset.collate_fn if hasattr(dataset, 'collate_fn') else None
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
    # Train mdodel

    _epochs = args['epochs']
    total_step_count = len(train_dl)*_epochs
    val_after_nth_step = args['val_after_nth_step'] if 'val_after_nth_step' in args else 1000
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
    'sequence_length': X_train.shape[1],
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
    cp_name = str(datetime.today()).replace(':', '_').replace(' ', '__').replace('.', '_')
    fold_name = f"{cp_name}__fold_{fold}"

    history_logger = src.models.MetricsHistoryLogger()
    loggers = [history_logger]
    wandb_logger = None

    if config.WANDB:
        wandb_logger = WandbLogger(
            project="wearable-Capture24",
            name=fold_name,
            save_dir=cp_path,
            log_model=True
        )

        wandb_logger.log_hyperparams(ds_args)
        wandb_logger.log_hyperparams(vars(args) if hasattr(args, "__dict__") else args)
        wandb_logger.log_hyperparams({
            "Algorithm": config.ALGORITHM,
            "Dataset": config.DATASET,
            "Train_DS_size": len(dataset),
            "fold": fold,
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
        filename=f"Capture24-balanced-fold{fold}-best-{{epoch}}-{{val_MulticlassF1Score():.4f}}",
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

    # save final model after all epochs / after training ends
    final_model_path = os.path.join(cp_path, f"Capture24-fold{fold}-final.ckpt")
    trainer.save_checkpoint(final_model_path)
    print(f"Saved final model for fold {fold} to: {final_model_path}", flush=True)

    if wandb_logger is not None:
        wandb.finish()
    
    # Test model
    
    test_dataset = Capture24Dataset(
        args=test_ds_args,
        root_dir=None,
        num_classes=config.num_classes,
        config_path="../params/models/downstream/Capture24",
        label_map=config.label_index,
        X=X_test,
        Y=Y_test,
        T=T_test,
        pid=pid_test,
        test_mode=True,
        inference_mode=False,
    )

    test_collate_fn = test_dataset.collate_fn if hasattr(test_dataset, 'collate_fn') else None
    test_dl = torch.utils.data.DataLoader(
        dataset=test_dataset,
        batch_size=args['batch_size'],
        shuffle=False,
        num_workers=config.NUM_WORKERS,
        collate_fn=test_collate_fn
    )

    best_ckpt_path = checkpoint_best.best_model_path
    print(f"Reload best model for fold {fold}: {best_ckpt_path}", flush=True)

    # ===== Test with current fold best model =====
    best_ckpt_path = checkpoint_best.best_model_path
    print(f"Loading best model for fold {fold}: {best_ckpt_path}", flush=True)

    best_model = src.models.DownstreamMLP.load_from_checkpoint(
        checkpoint_path=best_ckpt_path,
        args=args,
        map_location="cpu",
        strict=False,
    )
    best_model.algorithm_args = args
    best_model.hparams["args"] = args

    fold_df, test_f1 = evaluate_window_level_segmented(
        model=best_model,
        test_dl=test_dl,
        fold=fold,
        device=device,
        segment_num_windows=SEGMENT_NUM_WINDOWS,
        frames_per_window=FRAMES_PER_WINDOW,
    )

    
    os.makedirs("../results/CV_Capture24", exist_ok=True)
    fold_df.to_csv(
        f"../results/CV_Capture24/result_balanced_fold_{fold}.csv",
        index=False
    )
    results.append(fold_df)

    fold_test_scores.append({
        "fold": fold,
        "test_f1": test_f1,
        "best_ckpt_path": best_ckpt_path,
    })

    print(f"Fold {fold+1}: test macro F1 = {test_f1:.4f}", flush=True)

    if test_f1 > best_fold_f1:
        best_fold_f1 = test_f1
        best_fold_ckpt_path = best_ckpt_path
        best_fold_args = copy.deepcopy(args)

    print(f"Fold {fold+1}:")

cv_score_df = pd.DataFrame(fold_test_scores)
cv_score_df.to_csv(
    "../results/CV_Capture24/cv_fold_test_scores.csv",
    index=False
)

print(f"Best fold checkpoint: {best_fold_ckpt_path}", flush=True)
print(f"Best fold test F1: {best_fold_f1:.4f}", flush=True)

final_df = pd.concat(results, ignore_index=True)
final_df.to_csv(
    "../results/CV_Capture24/result_balanced.csv",
    index=False
)

# ============================================================
# Train final model from scratch on all data
# ============================================================

print("Start final training from scratch on all data", flush=True)

# final model does NOT use best_fold_args or best_fold_ckpt_path
final_args = copy.deepcopy(base_args)

# You can set this according to your final-training plan
final_args["epochs"] = 40
# final_args["fine_tune_step"] = 0.5  # optional; only keep if your model uses it

# ------------------------------------------------------------
# Make full-data STFT segments
# ------------------------------------------------------------
X_full, Y_full, T_full, pid_full, full_segment_meta = src.utils.make_stft_window_segments(
    X_stft=X_stft,
    Y=Y,
    T=T,
    pid=pid,
    segment_num_windows=SEGMENT_NUM_WINDOWS,
    drop_last=True,
)

# ------------------------------------------------------------
# Normalization setting for final training
# ------------------------------------------------------------
# Final model is trained on all data, so compute mean/std from all final training data.
# This is equivalent to the train stage in CV.
final_ds_args = copy.deepcopy(ds_args)
final_ds_args["force_norm_comp"] = True

full_dataset = Capture24Dataset(
    args=final_ds_args,
    root_dir=None,
    num_classes=config.num_classes,
    config_path="../params/models/downstream/Capture24",
    label_map=config.label_index,
    X=X_full,
    Y=Y_full,
    T=T_full,
    pid=pid_full,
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
    collate_fn=full_collate_fn,
)

# ------------------------------------------------------------
# Update model args
# ------------------------------------------------------------
final_total_step_count = len(full_train_dl) * final_args["epochs"]

train_data_roots = config.TRAIN_DATA
n_channel = len(train_data_roots) if isinstance(train_data_roots, (list, tuple)) else 1

final_args.update({
    "input_dim": full_dataset.feature_dim,
    "output_dim": full_dataset.output_shapes,
    "total_step_count": final_total_step_count,
    "sequence_length": X_full.shape[1],
    "n_channel": n_channel,
})

if "loss_class_weights" in final_args:
    final_args["class_weights_vector"] = build_encoded_class_weights(
        dataset=full_dataset,
        algorithm_args=final_args,
        num_output_classes=full_dataset.output_shapes
    )
    print("Final encoded class_weights_vector:", final_args["class_weights_vector"], flush=True)

# ------------------------------------------------------------
# Initialize final model from scratch
# ------------------------------------------------------------
print("Create final model from scratch", flush=True)

final_model = src.models.get_model(
    algorithm_name=config.ALGORITHM,
    algorithm_args=final_args
)

final_model.algorithm_args = final_args
final_model.hparams["args"] = final_args

# ------------------------------------------------------------
# Logger
# ------------------------------------------------------------
final_cp_name = str(datetime.today()).replace(":", "_").replace(" ", "__").replace(".", "_")

final_loggers = []
final_history_logger = src.models.MetricsHistoryLogger()
final_loggers.append(final_history_logger)

final_wandb_logger = None

if config.WANDB:
    final_wandb_logger = WandbLogger(
        project="wearable-Capture24",
        name=f"{final_cp_name}__final_all_data_from_scratch",
        save_dir=cp_path,
        log_model=True,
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
    })

    final_loggers.append(final_wandb_logger)

# ------------------------------------------------------------
# Callback
# ------------------------------------------------------------
# No validation set is used in final training, so do not monitor val_MulticlassF1Score().
# Use train_loss for saving the best training checkpoint.
final_checkpoint = ModelCheckpoint(
    dirpath=cp_path,
    filename="Capture24-final-all-data-from-scratch-best-{epoch}-{train_loss:.4f}",
    save_top_k=1,
    monitor="train_loss",
    mode="min",
    verbose=True,
)

final_callbacks = [final_checkpoint]

# ------------------------------------------------------------
# Trainer
# ------------------------------------------------------------
final_trainer_device_kwargs = _parse_trainer_device_config(config.NUM_GPUS)

final_trainer = pl.Trainer(
    logger=final_loggers,
    max_epochs=final_args["epochs"],
    log_every_n_steps=5,
    callbacks=final_callbacks,
    **final_trainer_device_kwargs
)

final_trainer.fit(final_model, full_train_dl)

# ------------------------------------------------------------
# Save final checkpoint
# ------------------------------------------------------------
final_all_data_model_path = os.path.join(
    cp_path,
    "Capture24-final-all-data-from-scratch.ckpt"
)

final_trainer.save_checkpoint(final_all_data_model_path)

print(f"Saved final all-data model to: {final_all_data_model_path}", flush=True)

if final_wandb_logger is not None:
    wandb.finish()