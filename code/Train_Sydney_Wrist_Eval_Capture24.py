"""
Sydney Wrist model -> Capture24 Wrist data.

Capture24 data is loaded.
Then three normalization settings are tested:
1) Sydney Wrist normalization params
2) Capture24 normalization params
3) subject-wise normalization

"""

import os
from glob import glob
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
from src.Dataset import Capture24Dataset
from src.utils import precompute_stft
from src.utils import load_all_and_make_windows


# ============================================================
# User paths
# ============================================================

Sydney_Sensor = "Wrist Left Labelled"
Target_Data = "Capture24_Wrist"

SYDNEY_CONFIG_PATH = (
    "../params/models/downstream/Sydney/Wrist/config.yml"
)

CAPTURE_CONFIG_PATH = (
    "../params/models/downstream/Capture24/config.yml"
)

SYDNEY_WRIST_MODEL_DIR = (
    "../params/models/downstream/Sydney/Wrist"
)

# Set to None if this filters out valid checkpoints.
CKPT_KEYWORD = "Wrist"

SYDNEY_WRIST_NORM_DIR = (
    "../params/normalization/Sydney/Wrist Left Labelled"
)

CAPTURE24_NORM_DIR = (
    "../params/normalization/Capture24"
)

OUT_ROOT = (
    "../results/Trans_Sydney_Wrist2Capture24"
)

SETTING_CONFIGS = [
    {
        "setting_name": "Norm_on_Sydney_Wrist",
        "out_dir": os.path.join(OUT_ROOT, "Norm_on_Sydney_Wrist"),
        "norm_kind": "external",
        "norm_dir": SYDNEY_WRIST_NORM_DIR,
    },
    {
        "setting_name": "Norm_on_Capture24",
        "out_dir": os.path.join(OUT_ROOT, "Norm_on_Capture24"),
        "norm_kind": "external",
        "norm_dir": CAPTURE24_NORM_DIR,
    },
    {
        "setting_name": "Subject_wise_norm",
        "out_dir": os.path.join(OUT_ROOT, "Subject_wise_norm"),
        "norm_kind": "subject_wise",
        "norm_dir": None,
    },
]


# ============================================================
# Capture24 raw data settings
# ============================================================

SAVEFOLDER = "../data/cache/capture24"

DATAFILES = (
    "../data/capture24/P[0-9][0-9][0-9].csv.gz"
)

ANNOFILE = (
    "../data/capture24/annotation-label-dictionary.csv"
)

ANNOLABEL = "Willetts2018"

WINSEC = 30
SAMPLE_RATE = 100
N_JOBS = 5
SEGMENT_NUM_WINDOWS = 10


# ============================================================
# Helpers
# ============================================================

def find_config_yml(model_dir, fallback_config_path=None):
    candidates = []
    for name in ["config.yml", "config.yaml"]:
        p = os.path.join(model_dir, name)
        if os.path.exists(p):
            candidates.append(p)

    if not candidates:
        candidates = sorted(glob(os.path.join(model_dir, "**", "*.yml"), recursive=True))
        candidates += sorted(glob(os.path.join(model_dir, "**", "*.yaml"), recursive=True))

    if candidates:
        print(f"Using model config: {candidates[0]}", flush=True)
        return candidates[0]

    if fallback_config_path is not None and os.path.exists(fallback_config_path):
        print(f"[WARN] No config.yml found in {model_dir}. Using fallback: {fallback_config_path}", flush=True)
        return fallback_config_path

    raise FileNotFoundError(f"No .yml/.yaml config file found in {model_dir}")


def find_checkpoints(model_dir, include_keyword=None):
    ckpt_paths = sorted(glob(os.path.join(model_dir, "**", "*.ckpt"), recursive=True))
    if include_keyword is not None:
        ckpt_paths = [
            p for p in ckpt_paths
            if include_keyword.lower() in os.path.basename(p).lower()
        ]

    if not ckpt_paths:
        raise FileNotFoundError(
            f"No .ckpt files found in {model_dir}"
            + (f" with keyword {include_keyword}" if include_keyword else "")
        )

    print("Found checkpoints:", flush=True)
    for p in ckpt_paths:
        print("  ", p, flush=True)
    return ckpt_paths


def safe_ckpt_name(ckpt_path):
    name = os.path.splitext(os.path.basename(ckpt_path))[0]
    return (
        name.replace(" ", "_")
            .replace("/", "_")
            .replace("\\", "_")
            .replace("=", "-")
            .replace("(", "")
            .replace(")", "")
            .replace(":", "-")
    )


def inverse_label_map(config):
    return {int(v): str(k) for k, v in config.label_index.items()}


def infer_output_dim_from_checkpoint(ckpt_path):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    state_dict = ckpt.get("state_dict", ckpt)

    candidate_suffixes = [
        "prediction_head.mlp.out_layer.weight",
        "model.prediction_head.mlp.out_layer.weight",
        "mlp.out_layer.weight",
        "out_layer.weight",
    ]

    for suffix in candidate_suffixes:
        for k, v in state_dict.items():
            if k.endswith(suffix) and torch.is_tensor(v) and v.ndim == 2:
                print(f"[INFO] Infer output_dim from {k}: {tuple(v.shape)}", flush=True)
                return int(v.shape[0])

    for k, v in state_dict.items():
        if k.endswith("out_layer.bias") and torch.is_tensor(v) and v.ndim == 1:
            print(f"[INFO] Infer output_dim from {k}: {tuple(v.shape)}", flush=True)
            return int(v.shape[0])

    raise KeyError(f"Could not infer output_dim from checkpoint: {ckpt_path}")


def clone_dataset_data(data):
    cloned = {}
    for key, (x, y) in data.items():
        cloned[key] = (x.clone(), y.clone() if torch.is_tensor(y) else copy.deepcopy(y))
    return cloned


def restore_dataset_data(dataset, raw_data):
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


def prepare_mean_std_for_data(mean, std, example_x):
    """Make [F], [F,1], or [F,C] stats broadcastable to x [T,F,C]."""
    if example_x.ndim != 3:
        raise ValueError(f"Expected x shape [T,F,C], got {tuple(example_x.shape)}")

    F = example_x.shape[1]
    C = example_x.shape[2]

    def fix(t, name):
        t = t.float()
        if t.ndim == 1:
            t = t.unsqueeze(-1)
        if t.ndim != 2:
            raise ValueError(f"{name} must have shape [F], [F,1], or [F,C], got {tuple(t.shape)}")
        if t.shape[0] != F:
            raise ValueError(f"{name} feature mismatch: stat F={t.shape[0]}, data F={F}")
        if t.shape[1] == 1 and C > 1:
            t = t.repeat(1, C)
        if t.shape[1] != C:
            raise ValueError(f"{name} channel mismatch: stat C={t.shape[1]}, data C={C}")
        return t

    mean = fix(mean, "mean")
    std = fix(std, "std")
    std = torch.where(std == 0.0, torch.as_tensor(src.Dataset.EPS, dtype=std.dtype), std)
    return mean, std


def apply_external_normalization(dataset, norm_dir):
    mean, std = load_mean_std_from_dir(norm_dir)
    first_x = next(iter(dataset.data.values()))[0]
    mean, std = prepare_mean_std_for_data(mean, std, first_x)

    for fn, (x, y) in dataset.data.items():
        _mean = mean.to(dtype=x.dtype, device=x.device)
        _std = std.to(dtype=x.dtype, device=x.device)
        _std = torch.where(_std == 0.0, torch.as_tensor(src.Dataset.EPS, dtype=x.dtype, device=x.device), _std)
        dataset.data[fn] = ((x - _mean) / _std, y)


def apply_subject_wise_normalization(dataset):
    for fn, (x, y) in dataset.data.items():
        mean = x.mean(dim=0, keepdim=True)
        std = x.std(dim=0, keepdim=True, unbiased=False)
        std = torch.where(std == 0.0, torch.as_tensor(src.Dataset.EPS, dtype=x.dtype, device=x.device), std)
        dataset.data[fn] = ((x - mean) / std, y)


def apply_norm_setting(dataset, raw_data, setting):
    restore_dataset_data(dataset, raw_data)
    if setting["norm_kind"] == "external":
        apply_external_normalization(dataset, setting["norm_dir"])
    elif setting["norm_kind"] == "subject_wise":
        apply_subject_wise_normalization(dataset)
    else:
        raise ValueError(f"Unknown norm_kind: {setting['norm_kind']}")


def make_loader(dataset, batch_size, num_workers):
    collate_fn = dataset.collate_fn if hasattr(dataset, "collate_fn") else None
    return torch.utils.data.DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
    )


def numpy_mode(x):
    x = np.asarray(x).reshape(-1)
    values, counts = np.unique(x, return_counts=True)
    return values[np.argmax(counts)]


def plot_transfer_heatmap(df, true_col, pred_col, true_labels, pred_labels, out_fig, title, xlabel, ylabel):
    cm = pd.crosstab(df[true_col], df[pred_col])
    cm = cm.reindex(index=true_labels, columns=pred_labels, fill_value=0)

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
    sns.heatmap(cm_pct, annot=annot, fmt="", cmap="Blues", vmin=0, vmax=100, cbar=False, linewidths=0.5, linecolor="white")
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.xticks(rotation=30, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(out_fig, dpi=300)
    plt.close()
    print(f"Saved heatmap to: {out_fig}", flush=True)


def evaluate_segmented_majority(model, test_dl, device, segment_num_windows, frames_per_window, true_inv_label, pred_inv_label):
    model.to(device)
    model.eval()
    rows = []

    with torch.no_grad():
        for batch_idx, batch in enumerate(test_dl):
            if len(batch) == 3:
                x, y, mask = batch
            elif len(batch) == 2:
                x, y = batch
                mask = None
            else:
                raise ValueError(f"Unexpected batch length: {len(batch)}")

            x = [xx.to(device) if torch.is_tensor(xx) else xx for xx in x] if isinstance(x, (list, tuple)) else x.to(device)
            y = y.to(device)
            if mask is not None:
                mask = mask.to(device)

            y_hat = model(x)
            y_pred = torch.argmax(y_hat, dim=-1)

            y_true_np = y.detach().cpu().numpy()
            y_pred_np = y_pred.detach().cpu().numpy()
            mask_np = mask.detach().cpu().numpy() if mask is not None else np.ones_like(y_true_np, dtype=bool)

            B = y_true_np.shape[0]
            for b in range(B):
                for w in range(segment_num_windows):
                    start = w * frames_per_window
                    end = (w + 1) * frames_per_window
                    if end > y_true_np.shape[1]:
                        continue

                    valid = mask_np[b, start:end] > 0
                    true_frames = y_true_np[b, start:end][valid]
                    pred_frames = y_pred_np[b, start:end][valid]
                    if len(true_frames) == 0:
                        continue

                    y_true_id = int(numpy_mode(true_frames))
                    y_pred_id = int(numpy_mode(pred_frames))
                    y_true_label = true_inv_label.get(y_true_id, f"capture24_id_{y_true_id}")
                    y_pred_label = pred_inv_label.get(y_pred_id, f"sydney_id_{y_pred_id}")

                    rows.append({
                        "batch_idx": batch_idx,
                        "sample_in_batch": b,
                        "window_in_segment": w,
                        "frame_start": start,
                        "frame_end": end,
                        "y_true_capture24_id": y_true_id,
                        "y_true_capture24_label": y_true_label,
                        "y_pred_sydney_id": y_pred_id,
                        "y_pred_sydney_label": y_pred_label,
                        "same_label_name": int(y_true_label == y_pred_label),
                        "num_frames": int(len(true_frames)),
                    })

    print(f"Segmented majority evaluation: n_windows={len(rows)}", flush=True)
    return pd.DataFrame(rows)


# ============================================================
# Main logic
# ============================================================

def build_capture24_dataset_once(capture_config):
    capture_ds_args = copy.deepcopy(capture_config.DATASET_ARGS)
    capture_ds_args["compute_stft"] = False
    capture_ds_args["normalize"] = False
    capture_ds_args["subject_wise_normalization"] = False
    capture_ds_args["force_norm_comp"] = False

    if len(glob(f"{SAVEFOLDER}/*.npy")) == 4:
        X = np.load(f"{SAVEFOLDER}/X.npy")
        Y = np.load(f"{SAVEFOLDER}/Y.npy", allow_pickle=True)
        T = np.load(f"{SAVEFOLDER}/T.npy", allow_pickle=True)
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

    print("Raw Capture24 X shape:", X.shape, flush=True)

    stft_device = "cuda:0" if torch.cuda.is_available() else "cpu"
    X_stft = precompute_stft(
        X,
        n_fft=capture_ds_args["n_fft"],
        hop_length=capture_ds_args.get("hop_length", None),
        phase=capture_ds_args.get("phase", False),
        device=stft_device,
        batch_size=64,
    )

    print("Capture24 STFT X shape before segmenting:", X_stft.shape, flush=True)
    frames_per_capture24_window = X_stft.shape[1]

    X_seg, Y_seg, T_seg, pid_seg, segment_meta = src.utils.make_stft_window_segments(
        X_stft=X_stft,
        Y=Y,
        T=T,
        pid=pid,
        segment_num_windows=SEGMENT_NUM_WINDOWS,
        drop_last=True,
    )

    print("Capture24 segmented X shape:", X_seg.shape, flush=True)
    print("Capture24 segmented Y length:", len(Y_seg), flush=True)
    print("Frames per original Capture24 30s window:", frames_per_capture24_window, flush=True)

    dataset = Capture24Dataset(
        args=capture_ds_args,
        root_dir=None,
        num_classes=capture_config.num_classes,
        config_path="../params/models/downstream/Capture24",
        label_map=capture_config.label_index,
        replace_classes=capture_config.replace_classes,
        name_label_map=capture_config.class_name_label_map,
        X=X_seg,
        Y=Y_seg,
        T=T_seg,
        pid=pid_seg,
        test_mode=True,
        inference_mode=False,
    )

    raw_data = clone_dataset_data(dataset.data)
    print("Capture24 dataset loaded once.", flush=True)
    print("Dataset size:", len(dataset), flush=True)
    print("Feature dim:", dataset.feature_dim, flush=True)
    return dataset, raw_data, capture_ds_args, frames_per_capture24_window


def run_one_setting(setting, dataset, raw_data, capture_ds_args, frames_per_capture24_window, sydney_config, capture_config, ckpt_paths):
    setting_name = setting["setting_name"]
    out_dir = setting["out_dir"]
    fig_dir = os.path.join(out_dir, "figures")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)

    print("\n" + "#" * 90, flush=True)
    print(f"Running setting: {setting_name}", flush=True)

    apply_norm_setting(dataset, raw_data, setting)

    model_base_args = copy.deepcopy(sydney_config.ALGORITHM_ARGS)
    model_base_args["downstream_model_path"] = None

    test_dl = make_loader(dataset, batch_size=model_base_args["batch_size"], num_workers=capture_config.NUM_WORKERS)

    # Required label logic: inverse_label_map only.
    sydney_inv_label = inverse_label_map(sydney_config)
    capture_inv_label_base = inverse_label_map(capture_config)

    true_labels = [capture_inv_label_base[i] for i in sorted(capture_inv_label_base.keys())]
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    summary_rows = []

    for ckpt_idx, ckpt_path in enumerate(ckpt_paths):
        ckpt_name = safe_ckpt_name(ckpt_path)
        print("=" * 90, flush=True)
        print(f"[{ckpt_idx + 1}/{len(ckpt_paths)}] {setting_name}: {ckpt_path}", flush=True)

        output_dim = infer_output_dim_from_checkpoint(ckpt_path)
        model_args = copy.deepcopy(model_base_args)
        model_args.update({
            "input_dim": dataset.feature_dim,
            "output_dim": output_dim,
            "total_step_count": 1,
            "sequence_length": capture_ds_args["sequence_length"],
            "n_channel": 1,
        })

        pred_inv_label = {i: sydney_inv_label.get(i, f"sydney_id_{i}") for i in range(output_dim)}
        pred_labels = [pred_inv_label[i] for i in sorted(pred_inv_label.keys())]

        model = src.models.DownstreamMLP.load_from_checkpoint(
            checkpoint_path=ckpt_path,
            args=model_args,
            map_location="cpu",
            strict=False,
        )
        model.algorithm_args = model_args
        model.hparams["args"] = model_args

        result_df = evaluate_segmented_majority(
            model=model,
            test_dl=test_dl,
            device=device,
            segment_num_windows=SEGMENT_NUM_WINDOWS,
            frames_per_window=frames_per_capture24_window,
            true_inv_label=capture_inv_label_base,
            pred_inv_label=pred_inv_label,
        )

        result_df["setting_name"] = setting_name
        result_df["checkpoint_name"] = ckpt_name
        result_df["checkpoint_path"] = ckpt_path

        out_csv = os.path.join(out_dir, f"{ckpt_name}_sydney_wrist_model_on_capture24_{setting_name}.csv")
        result_df.to_csv(out_csv, index=False)

        out_fig = os.path.join(fig_dir, f"{ckpt_name}_sydney_wrist_model_on_capture24_{setting_name}.png")

        if len(result_df) > 0:
            plot_transfer_heatmap(
                df=result_df,
                true_col="y_true_capture24_label",
                pred_col="y_pred_sydney_label",
                true_labels=true_labels,
                pred_labels=pred_labels,
                out_fig=out_fig,
                title=f"Sydney Wrist model -> Capture24 Wrist | {setting_name}\n{ckpt_name}",
                xlabel="Predicted Sydney label",
                ylabel="Observed Capture24 label",
            )
            acc = float(result_df["same_label_name"].mean())
            n_rows = int(len(result_df))
        else:
            acc = np.nan
            n_rows = 0

        summary_rows.append({
            "setting_name": setting_name,
            "checkpoint_name": ckpt_name,
            "checkpoint_path": ckpt_path,
            "model_output_dim": output_dim,
            "n_windows": n_rows,
            "same_label_accuracy": acc,
            "out_csv": out_csv,
            "out_fig": out_fig,
            "norm_kind": setting["norm_kind"],
            "norm_dir": setting["norm_dir"],
        })

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    summary_df = pd.DataFrame(summary_rows)
    summary_csv = os.path.join(out_dir, f"summary_sydney_wrist_model_on_capture24_{setting_name}.csv")
    summary_df.to_csv(summary_csv, index=False)
    print(f"Saved summary to: {summary_csv}", flush=True)
    return summary_df


def main():
    model_config_path = find_config_yml(SYDNEY_WRIST_MODEL_DIR, fallback_config_path=SYDNEY_CONFIG_PATH)
    sydney_config = src.config.Config(model_config_path)
    capture_config = src.config.Config(CAPTURE_CONFIG_PATH)

    try:
        ckpt_paths = find_checkpoints(SYDNEY_WRIST_MODEL_DIR, include_keyword=CKPT_KEYWORD)
    except FileNotFoundError:
        ckpt_paths = find_checkpoints(SYDNEY_WRIST_MODEL_DIR, include_keyword=None)

    torch.manual_seed(sydney_config.SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(sydney_config.SEED)
        torch.cuda.manual_seed_all(sydney_config.SEED)
    np.random.seed(sydney_config.SEED)
    random.seed(sydney_config.SEED)

    dataset, raw_data, capture_ds_args, frames_per_capture24_window = build_capture24_dataset_once(capture_config)

    all_summaries = []
    for setting in SETTING_CONFIGS:
        summary_df = run_one_setting(
            setting=setting,
            dataset=dataset,
            raw_data=raw_data,
            capture_ds_args=capture_ds_args,
            frames_per_capture24_window=frames_per_capture24_window,
            sydney_config=sydney_config,
            capture_config=capture_config,
            ckpt_paths=ckpt_paths,
        )
        all_summaries.append(summary_df)

    all_summary = pd.concat(all_summaries, ignore_index=True)
    os.makedirs(OUT_ROOT, exist_ok=True)
    all_summary_csv = os.path.join(OUT_ROOT, "summary_all_sydney_wrist_model_on_capture24.csv")
    all_summary.to_csv(all_summary_csv, index=False)

    print("\n" + "#" * 90, flush=True)
    print(f"Saved all summary to: {all_summary_csv}", flush=True)
    print(all_summary, flush=True)


if __name__ == "__main__":
    main()
