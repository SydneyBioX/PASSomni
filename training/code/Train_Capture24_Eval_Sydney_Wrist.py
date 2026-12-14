from glob import glob
import os
import random
import copy
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
import seaborn as sns

import src.config
import src.models
import src.Dataset
import src.utils


# ============================================================
# Paths
# ============================================================

Sydney_Sensor = "Wrist Left Labelled"

# Sydney config is still used to build the Sydney dataset.
SYDNEY_CONFIG_PATH = (
    "../params/models/downstream/Sydney/Wrist/config.yml"
)

# Capture24 model ckpt and corresponding yml/config are here.
CAPTURE24_MODEL_DIR = (
    "../params/models/downstream/Capture24"
)

CAPTURE24_NORM_DIR = (
    "../params/normalization/Capture24"
)

SYDNEY_WRIST_NORM_DIR = (
    "../params/normalization/Sydney/Wrist Left Labelled"
)

RESULT_ROOT = (
    "../results/Trans_Capture2Sydney/Wrist"
)

SETTING_CONFIGS = [
    {
        "setting_name": "Norm_on_Capture",
        "out_dir": os.path.join(RESULT_ROOT, "Norm_on_Capture"),
        "norm_kind": "external",
        "norm_dir": CAPTURE24_NORM_DIR,
    },
    {
        "setting_name": "Norm_on_Sydney",
        "out_dir": os.path.join(RESULT_ROOT, "Norm_on_Sydney"),
        "norm_kind": "external",
        "norm_dir": SYDNEY_WRIST_NORM_DIR,
    },
    {
        "setting_name": "Subject_wise_norm",
        "out_dir": os.path.join(RESULT_ROOT, "Subject_wise_norm"),
        "norm_kind": "subject_wise",
        "norm_dir": None,
    },
]


# ============================================================
# Config / ckpt helpers
# ============================================================

def find_config_yml(model_dir):
    candidates = []

    for name in ["config.yml", "config.yaml"]:
        p = os.path.join(model_dir, name)
        if os.path.exists(p):
            candidates.append(p)

    if not candidates:
        candidates = sorted(glob(os.path.join(model_dir, "*.yml")))
        candidates += sorted(glob(os.path.join(model_dir, "*.yaml")))

    if len(candidates) == 0:
        raise FileNotFoundError(f"No .yml/.yaml config file found in {model_dir}")

    print(f"Using Capture24 config: {candidates[0]}", flush=True)
    return candidates[0]


def find_checkpoints(model_dir):
    ckpt_paths = sorted(glob(os.path.join(model_dir, "*.ckpt")))
    if len(ckpt_paths) == 0:
        raise FileNotFoundError(f"No .ckpt files found in {model_dir}")

    print("Found checkpoints:", flush=True)
    for ckpt_path in ckpt_paths:
        print("  ", ckpt_path, flush=True)

    return ckpt_paths


def safe_ckpt_name(ckpt_path):
    name = os.path.splitext(os.path.basename(ckpt_path))[0]
    name = (
        name.replace(" ", "_")
            .replace("/", "_")
            .replace("\\", "_")
            .replace("=", "-")
            .replace("(", "")
            .replace(")", "")
            .replace(":", "-")
    )
    return name


def inverse_label_map(config):
    return {int(v): str(k) for k, v in config.label_index.items()}


def infer_output_dim_from_checkpoint(ckpt_path):
    """
    Infer classifier output dimension from checkpoint state_dict.
    This avoids size mismatch when different checkpoints have different output classes.
    """
    ckpt = torch.load(ckpt_path, map_location="cpu")
    state_dict = ckpt.get("state_dict", ckpt)

    candidate_suffixes = [
        "prediction_head.mlp.out_layer.weight",
        "mlp.out_layer.weight",
        "out_layer.weight",
    ]

    for suffix in candidate_suffixes:
        for k, v in state_dict.items():
            if k.endswith(suffix) and hasattr(v, "shape") and len(v.shape) == 2:
                return int(v.shape[0])

    for k, v in state_dict.items():
        if k.endswith("out_layer.bias") and hasattr(v, "shape") and len(v.shape) == 1:
            return int(v.shape[0])

    raise ValueError(f"Could not infer output_dim from checkpoint: {ckpt_path}")


# ============================================================
# Dataset clone / manual normalization helpers
# ============================================================

def clone_dataset_data(data):
    """
    Deep clone dataset.data without re-reading raw files.

    data format:
        {fn: (x_tensor, y_tensor)}
    """
    cloned = {}
    for key, (x, y) in data.items():
        x_clone = x.clone()
        y_clone = y.clone() if torch.is_tensor(y) else copy.deepcopy(y)
        cloned[key] = (x_clone, y_clone)
    return cloned


def restore_dataset_data(dataset, raw_data):
    """
    Restore dataset.data to the original unnormalized tensors.
    This is much faster than rebuilding SydneyDataset.
    """
    dataset.data = clone_dataset_data(raw_data)


def load_mean_std_from_dir(norm_dir):
    mean_path = os.path.join(norm_dir, "mean.csv")
    std_path = os.path.join(norm_dir, "std.csv")

    if not os.path.exists(mean_path):
        raise FileNotFoundError(f"Missing mean.csv: {mean_path}")
    if not os.path.exists(std_path):
        raise FileNotFoundError(f"Missing std.csv: {std_path}")

    mean = src.utils.load_tensor(mean_path)
    std = src.utils.load_tensor(std_path)

    if not torch.is_tensor(mean):
        mean = torch.tensor(mean, dtype=torch.float32)
    if not torch.is_tensor(std):
        std = torch.tensor(std, dtype=torch.float32)

    return mean.float(), std.float()


def prepare_external_mean_std_for_sydney(mean, std, example_x):
    """
    Convert external mean/std to a shape broadcastable to Sydney x.

    Sydney x shape:
        [T, F, C]

    Possible loaded mean/std:
        [F]
        [F, 1]
        [F, C]

    Capture24 stats are usually [F] or [F, 1].
    Sydney wrist stats are usually [F] or [F, 1].

    For multi-root Sydney data, [F] or [F,1] will be repeated across C.
    """
    if example_x.ndim != 3:
        raise ValueError(f"Expected Sydney x shape [T,F,C], got {tuple(example_x.shape)}")

    F = example_x.shape[1]
    C = example_x.shape[2]

    def fix_shape(t, name):
        t = t.float()

        if t.ndim == 1:
            t = t.unsqueeze(-1)

        if t.ndim != 2:
            raise ValueError(
                f"{name} must have shape [F], [F,1], or [F,C]. "
                f"Got shape {tuple(t.shape)}"
            )

        if t.shape[0] != F:
            raise ValueError(
                f"{name} feature dimension mismatch: "
                f"mean/std has F={t.shape[0]}, but Sydney data has F={F}. "
                "This usually means Capture24 and Sydney STFT feature dimensions do not match."
            )

        if t.shape[1] == 1 and C > 1:
            t = t.repeat(1, C)

        if t.shape[1] != C:
            raise ValueError(
                f"{name} channel dimension mismatch: "
                f"mean/std has C={t.shape[1]}, but Sydney data has C={C}."
            )

        return t

    mean = fix_shape(mean, "mean")
    std = fix_shape(std, "std")
    std = torch.where(std == 0.0, torch.as_tensor(src.Dataset.EPS, dtype=std.dtype), std)

    return mean, std


def apply_external_normalization_to_sydney_dataset(dataset, norm_dir):
    """
    Equivalent to SydneyDataset.normalize_data(), but without rebuilding dataset.

    It reads:
        norm_dir / mean.csv
        norm_dir / std.csv

    and applies:
        x = (x - mean) / std
    """
    mean, std = load_mean_std_from_dir(norm_dir)

    first_x = next(iter(dataset.data.values()))[0]
    mean, std = prepare_external_mean_std_for_sydney(mean, std, first_x)

    for fn, (x, y) in dataset.data.items():
        _mean = mean.to(dtype=x.dtype, device=x.device)
        _std = std.to(dtype=x.dtype, device=x.device)
        _std = torch.where(
            _std == 0.0,
            torch.as_tensor(src.Dataset.EPS, dtype=x.dtype, device=x.device),
            _std
        )
        dataset.data[fn] = ((x - _mean) / _std, y)


def apply_subject_wise_normalization_to_sydney_dataset(dataset):
    """
    Same logic as SydneyDataset.normalize_data_subject_wise().

    For each file/sample:
        mean = x.mean(dim=0, keepdim=True)
        std  = x.std(dim=0, keepdim=True, unbiased=False)
        x    = (x - mean) / std
    """
    for fn, (x, y) in dataset.data.items():
        mean = x.mean(dim=0, keepdim=True)
        std = x.std(dim=0, keepdim=True, unbiased=False)
        std = torch.where(
            std == 0.0,
            torch.as_tensor(src.Dataset.EPS, dtype=x.dtype, device=x.device),
            std
        )
        dataset.data[fn] = ((x - mean) / std, y)


def apply_normalization_setting(dataset, raw_data, setting):
    """
    Reset to unnormalized data, then apply one normalization condition.
    """
    restore_dataset_data(dataset, raw_data)

    if setting["norm_kind"] == "external":
        apply_external_normalization_to_sydney_dataset(
            dataset=dataset,
            norm_dir=setting["norm_dir"],
        )
        return

    if setting["norm_kind"] == "subject_wise":
        apply_subject_wise_normalization_to_sydney_dataset(dataset)
        return

    raise ValueError(f"Unknown norm_kind: {setting['norm_kind']}")


# ============================================================
# Evaluation helpers
# ============================================================

def numpy_mode(x):
    x = np.asarray(x).reshape(-1)
    values, counts = np.unique(x, return_counts=True)
    return values[np.argmax(counts)]


def numpy_mode_and_purity(x):
    x = np.asarray(x).reshape(-1)
    values, counts = np.unique(x, return_counts=True)
    max_idx = np.argmax(counts)
    mode_value = values[max_idx]
    purity = counts[max_idx] / counts.sum()
    return mode_value, purity


def evaluate_30s_window_majority(
    model,
    test_dl,
    device,
    sydney_inv_label,
    capture_inv_label,
    frames_per_30s_window=59,
    frame_stride_per_30s_window=60,
    label_purity_threshold=0.8,
    drop_low_purity=False,
):
    model.to(device)
    model.eval()

    rows = []
    n_total_windows = 0
    n_kept_windows = 0
    n_dropped_low_purity = 0

    with torch.no_grad():
        for batch_idx, batch in enumerate(test_dl):
            if len(batch) == 3:
                x, y, mask = batch
            elif len(batch) == 2:
                x, y = batch
                mask = None
            else:
                raise ValueError(f"Unexpected batch length: {len(batch)}")

            if isinstance(x, (list, tuple)):
                x = [xx.to(device) if torch.is_tensor(xx) else xx for xx in x]
            else:
                x = x.to(device)

            y = y.to(device)

            if mask is not None:
                mask = mask.to(device)

            y_hat = model(x)
            y_pred_frame = torch.argmax(y_hat, dim=-1)

            y_true_np = y.detach().cpu().numpy()
            y_pred_np = y_pred_frame.detach().cpu().numpy()

            if mask is not None:
                mask_np = mask.detach().cpu().numpy()
            else:
                mask_np = np.ones_like(y_true_np, dtype=bool)

            B, T_total = y_true_np.shape

            for b in range(B):
                n_30s_windows = (
                    (T_total - frames_per_30s_window)
                    // frame_stride_per_30s_window
                    + 1
                )

                for w in range(n_30s_windows):
                    start = w * frame_stride_per_30s_window
                    end = start + frames_per_30s_window

                    if end > T_total:
                        continue

                    valid = mask_np[b, start:end] > 0

                    true_frames = y_true_np[b, start:end][valid]
                    pred_frames = y_pred_np[b, start:end][valid]

                    if len(true_frames) == 0:
                        continue

                    n_total_windows += 1

                    y_true_id, true_purity = numpy_mode_and_purity(true_frames)

                    if drop_low_purity and true_purity < label_purity_threshold:
                        n_dropped_low_purity += 1
                        continue

                    y_true_id = int(y_true_id)
                    y_pred_id = int(numpy_mode(pred_frames))

                    y_true_name = sydney_inv_label.get(
                        y_true_id,
                        f"sydney_id_{y_true_id}"
                    )
                    y_pred_name = capture_inv_label.get(
                        y_pred_id,
                        f"capture24_id_{y_pred_id}"
                    )

                    n_kept_windows += 1

                    rows.append({
                        "batch_idx": batch_idx,
                        "sample_in_batch": b,
                        "window_in_300s_segment": w,
                        "frame_start": start,
                        "frame_end": end,

                        "y_true_sydney_id": y_true_id,
                        "y_true_sydney_label": y_true_name,

                        "y_pred_capture24_id": y_pred_id,
                        "y_pred_capture24_label": y_pred_name,

                        "same_label_name": int(y_true_name == y_pred_name),

                        "true_purity": float(true_purity),
                        "num_frames": int(len(true_frames)),
                    })

    print(
        f"30s-window evaluation: total={n_total_windows}, "
        f"kept={n_kept_windows}, "
        f"dropped_low_purity={n_dropped_low_purity}, "
        f"purity_threshold={label_purity_threshold}, "
        f"drop_low_purity={drop_low_purity}",
        flush=True,
    )

    return pd.DataFrame(rows)


def plot_cross_dataset_heatmap(df, sydney_labels, capture24_labels, out_fig, setting_name):
    cm = pd.crosstab(
        df["y_true_sydney_label"],
        df["y_pred_capture24_label"]
    )

    cm = cm.reindex(
        index=sydney_labels,
        columns=capture24_labels,
        fill_value=0
    )

    row_sum = cm.sum(axis=1).replace(0, np.nan)
    cm_pct = cm.div(row_sum, axis=0) * 100

    annot = cm.copy().astype(str)

    for r in cm.index:
        for c in cm.columns:
            count = cm.loc[r, c]
            pct = cm_pct.loc[r, c]

            if np.isnan(pct):
                annot.loc[r, c] = "0%\n0"
            else:
                count_str = f"{count / 1000:.1f}k" if count >= 1000 else str(int(count))
                annot.loc[r, c] = f"{pct:.0f}%\n{count_str}"

    plt.figure()

    sns.heatmap(
        cm_pct,
        annot=annot,
        fmt="",
        cmap="Blues",
        vmin=0,
        vmax=100,
        cbar=False,
        linewidths=0.5,
        linecolor="white"
    )

    plt.title(
        "Cross-dataset Confusion Matrix\n"
        f"Observed: Sydney {Sydney_Sensor} | Predicted: Capture24 model | {setting_name}"
    )
    plt.xlabel("Predicted label from Capture24-trained model")
    plt.ylabel("Observed label from Sydney")
    plt.xticks(rotation=30, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(out_fig, dpi=300)
    plt.close()

    print(f"Saved heatmap to: {out_fig}", flush=True)


# ============================================================
# Build Sydney dataset once
# ============================================================

def build_sydney_dataset_once(sydney_config):
    """
    Load Sydney data only once.

    Important:
        normalize=False
        subject_wise_normalization=False

    After loading, normalization is applied manually by changing dataset.data.
    """
    sydney_ds_args = dict(sydney_config.DATASET_ARGS)

    sydney_ds_args["normalize"] = False
    sydney_ds_args["subject_wise_normalization"] = False
    sydney_ds_args["force_norm_comp"] = False

    print("\nBuilding Sydney dataset once with normalize=False ...", flush=True)

    dataset = src.Dataset.get_dataset(
        dataset_name=sydney_config.DATASET,
        dataset_args=sydney_ds_args,
        root_dir=sydney_config.TRAIN_DATA,
        config_path=sydney_config.CONFIG_PATH,
        num_classes=sydney_config.num_classes,
        label_map=sydney_config.label_index,
        replace_classes=sydney_config.replace_classes,
        skip_files=[],
        test_mode=True,
        inference_mode=False,
        name_label_map=sydney_config.class_name_label_map,
    )

    raw_data = clone_dataset_data(dataset.data)

    print("Sydney dataset loaded once.", flush=True)
    print("Dataset size:", len(dataset), flush=True)
    print("Feature dim:", dataset.feature_dim, flush=True)

    return dataset, raw_data, sydney_ds_args


def make_loader(dataset, batch_size, num_workers):
    collate_fn = dataset.collate_fn if hasattr(dataset, "collate_fn") else None
    return torch.utils.data.DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
    )


# ============================================================
# One setting
# ============================================================

def run_one_setting(
    setting,
    dataset,
    raw_data,
    sydney_ds_args,
    sydney_config,
    capture_config,
    capture_ckpt_paths,
):
    setting_name = setting["setting_name"]
    out_dir = setting["out_dir"]
    out_fig_dir = os.path.join(out_dir, "figures")

    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(out_fig_dir, exist_ok=True)

    print("\n" + "#" * 90, flush=True)
    print(f"Running setting: {setting_name}", flush=True)
    print(f"Output dir: {out_dir}", flush=True)

    apply_normalization_setting(
        dataset=dataset,
        raw_data=raw_data,
        setting=setting,
    )

    capture_base_model_args = dict(capture_config.ALGORITHM_ARGS)
    capture_base_model_args["downstream_model_path"] = None

    test_dl = make_loader(
        dataset=dataset,
        batch_size=capture_base_model_args["batch_size"],
        num_workers=sydney_config.NUM_WORKERS,
    )

    sydney_inv_label = inverse_label_map(sydney_config)
    capture_inv_label_base = inverse_label_map(capture_config)

    sydney_labels = [
        sydney_inv_label[i]
        for i in sorted(sydney_inv_label.keys())
    ]

    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    n_fft = sydney_ds_args["n_fft"]
    hop_length = n_fft // 2 if sydney_ds_args.get("hop_length") is None else sydney_ds_args["hop_length"]

    raw_samples_per_30s = 1500
    frames_per_30s_window = (raw_samples_per_30s - n_fft) // hop_length + 1
    frame_stride_per_30s_window = raw_samples_per_30s // hop_length

    print("Sydney observed labels:", sydney_labels, flush=True)
    print("Sydney dataset feature_dim:", dataset.feature_dim, flush=True)
    print("frames_per_30s_window:", frames_per_30s_window, flush=True)
    print("frame_stride_per_30s_window:", frame_stride_per_30s_window, flush=True)

    summary_rows = []

    for ckpt_idx, ckpt_path in enumerate(capture_ckpt_paths):
        ckpt_name = safe_ckpt_name(ckpt_path)

        print("=" * 80, flush=True)
        print(f"[{ckpt_idx + 1}/{len(capture_ckpt_paths)}] {setting_name}: {ckpt_path}", flush=True)

        ckpt_output_dim = infer_output_dim_from_checkpoint(ckpt_path)

        capture_model_args = dict(capture_base_model_args)
        capture_model_args.update({
            "input_dim": dataset.feature_dim,
            "output_dim": ckpt_output_dim,
            "total_step_count": 1,
            "sequence_length": sydney_ds_args["sequence_length"],
            "n_channel": 1,
        })

        capture_inv_label = {
            i: capture_inv_label_base.get(i, f"capture24_id_{i}")
            for i in range(ckpt_output_dim)
        }
        capture24_labels = [
            capture_inv_label[i]
            for i in sorted(capture_inv_label.keys())
        ]

        print("Checkpoint output_dim:", ckpt_output_dim, flush=True)
        print("Capture24 predicted labels:", capture24_labels, flush=True)

        model = src.models.DownstreamMLP.load_from_checkpoint(
            checkpoint_path=ckpt_path,
            args=capture_model_args,
            map_location="cpu",
            strict=False,
        )

        model.algorithm_args = capture_model_args
        model.hparams["args"] = capture_model_args

        result_df = evaluate_30s_window_majority(
            model=model,
            test_dl=test_dl,
            device=device,
            sydney_inv_label=sydney_inv_label,
            capture_inv_label=capture_inv_label,
            frames_per_30s_window=frames_per_30s_window,
            frame_stride_per_30s_window=frame_stride_per_30s_window,
            label_purity_threshold=0.8,
            drop_low_purity=False,
        )

        result_df["setting_name"] = setting_name
        result_df["normalization"] = setting_name
        result_df["checkpoint_path"] = ckpt_path
        result_df["checkpoint_name"] = ckpt_name

        out_csv = os.path.join(
            out_dir,
            f"{ckpt_name}_on_sydney_{Sydney_Sensor}_{setting_name}.csv"
        )
        result_df.to_csv(out_csv, index=False)
        print(f"Saved predictions to: {out_csv}", flush=True)

        out_fig = os.path.join(
            out_fig_dir,
            f"{ckpt_name}_on_sydney_{Sydney_Sensor}_{setting_name}.png"
        )

        plot_cross_dataset_heatmap(
            df=result_df,
            sydney_labels=sydney_labels,
            capture24_labels=capture24_labels,
            out_fig=out_fig,
            setting_name=setting_name,
        )

        if len(result_df) > 0:
            same_label_acc = result_df["same_label_name"].mean()
            n_windows = len(result_df)
        else:
            same_label_acc = np.nan
            n_windows = 0

        summary_rows.append({
            "setting_name": setting_name,
            "checkpoint_name": ckpt_name,
            "checkpoint_path": ckpt_path,
            "checkpoint_output_dim": ckpt_output_dim,
            "n_windows": n_windows,
            "same_label_accuracy": same_label_acc,
            "out_csv": out_csv,
            "out_fig": out_fig,
            "norm_kind": setting["norm_kind"],
            "norm_dir": setting["norm_dir"],
        })

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    summary_df = pd.DataFrame(summary_rows)

    summary_csv = os.path.join(
        out_dir,
        f"summary_all_capture24_models_on_sydney_{Sydney_Sensor}_{setting_name}.csv"
    )
    summary_df.to_csv(summary_csv, index=False)

    print("=" * 80, flush=True)
    print(f"Saved setting summary to: {summary_csv}", flush=True)
    print(summary_df, flush=True)

    return summary_df


# ============================================================
# Main
# ============================================================

def main():
    capture_config_path = find_config_yml(CAPTURE24_MODEL_DIR)
    capture_ckpt_paths = find_checkpoints(CAPTURE24_MODEL_DIR)

    sydney_config = src.config.Config(SYDNEY_CONFIG_PATH)
    capture_config = src.config.Config(capture_config_path)

    torch.manual_seed(sydney_config.SEED)
    torch.cuda.manual_seed(sydney_config.SEED)
    torch.cuda.manual_seed_all(sydney_config.SEED)
    np.random.seed(sydney_config.SEED)
    random.seed(sydney_config.SEED)

    dataset, raw_data, sydney_ds_args = build_sydney_dataset_once(sydney_config)

    all_summaries = []

    for setting in SETTING_CONFIGS:
        summary_df = run_one_setting(
            setting=setting,
            dataset=dataset,
            raw_data=raw_data,
            sydney_ds_args=sydney_ds_args,
            sydney_config=sydney_config,
            capture_config=capture_config,
            capture_ckpt_paths=capture_ckpt_paths,
        )
        all_summaries.append(summary_df)

    all_summary_df = pd.concat(all_summaries, ignore_index=True)

    os.makedirs(RESULT_ROOT, exist_ok=True)
    all_summary_csv = os.path.join(
        RESULT_ROOT,
        f"summary_all_normalizations_capture24_on_sydney_{Sydney_Sensor}.csv"
    )
    all_summary_df.to_csv(all_summary_csv, index=False)

    print("\n" + "#" * 90, flush=True)
    print(f"Saved all-normalization summary to: {all_summary_csv}", flush=True)
    print(all_summary_df, flush=True)


if __name__ == "__main__":
    main()
