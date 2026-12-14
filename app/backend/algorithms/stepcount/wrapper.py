import pandas as pd
import torch
import json
import argparse
from pathlib import Path
from stepcount import sslmodel
from stepcount import utils
from stepcount.step_utils import (
    summarize_steps,
    summarize_cadence,
    summarize_enmo,
    load_model,
)


def main():
    parser = argparse.ArgumentParser(
        description="Process input file and write results to output folder."
    )
    parser.add_argument("input_file", type=str)
    parser.add_argument("output_folder", type=str)
    parser.add_argument("model_file", type=str)
    parser.add_argument("--model-type", type=str, default="ssl", choices=["ssl", "rf"])
    parser.add_argument("--pytorch-device", type=str, default=None)
    parser.add_argument("--ssl-repo-path", type=str, default=None)
    parser.add_argument("--force-download", action="store_true")
    parser.add_argument("--min-wear-per-day", type=float, default=None)
    parser.add_argument("--min-wear-per-hour", type=float, default=None)
    parser.add_argument("--min-wear-per-minute", type=float, default=None)
    parser.add_argument("--min-walk-per-day", type=float, default=None)
    parser.add_argument("--bouts-min-walk", type=float, default=None)
    parser.add_argument("--bouts-max-idle", type=float, default=None)
    parser.add_argument("--verbose", action="store_true", default=True)
    args = parser.parse_args()

    data, info_read = utils.read(args.input_file)
    basename = utils.resolve_path(args.input_file)[1]

    process(
        data,
        info_read,
        output_folder=args.output_folder,
        model_file=args.model_file,
        basename=basename,
        model_type=args.model_type,
        pytorch_device=args.pytorch_device,
        ssl_repo_path=args.ssl_repo_path,
        force_download=args.force_download,
        min_wear_per_day=args.min_wear_per_day,
        min_wear_per_hour=args.min_wear_per_hour,
        min_wear_per_minute=args.min_wear_per_minute,
        min_walk_per_day=args.min_walk_per_day,
        bouts_min_walk=args.bouts_min_walk,
        bouts_max_idle=args.bouts_max_idle,
        verbose=args.verbose,
    )


def process(
    data: pd.DataFrame,
    info_read: dict,
    output_folder: str,
    model_file: str,
    basename: str,
    model_type: str = "ssl",
    pytorch_device: str = None,
    ssl_repo_path: str = None,
    force_download: bool = False,
    min_wear_per_day: float = 21 * 60,
    min_wear_per_hour: float = 50,
    min_wear_per_minute: float = 0.5,
    min_walk_per_day: float = 5,
    verbose: bool = True,
    run_adjustment: bool = False,
    persist_outputs: bool = True,
    return_steps: bool = False,
):
    """
    Run the stepcount model on an already-loaded dataframe and write all
    output files (Steps, StepTimes, Info, Hourly, Minutely, Daily, Bouts,
    and their -Adjusted counterparts) to `output_folder`.

    By default returns the `info` dict and preserves standalone output files.
    Dashboard callers can disable persistence and request ``(info, steps)`` to
    consume the same predictions directly without serializing intermediate data.
    """

    if model_type == "rf":
        # Issue with using of random forest from sklearn 1.1.1 in Python 3.13
        print("Random forest model not yet implemented. Exiting early...")
        return info_read

    outdir = Path(output_folder) / basename
    if persist_outputs:
        outdir.mkdir(parents=True, exist_ok=True)

    info = dict(info_read)
    info.update(utils.calculate_wear_stats(data))

    # Bail out early if there's no usable data
    if len(data) == 0 or data[["x", "y", "z"]].isna().any(axis=1).all():
        if persist_outputs:
            with open(outdir / "wrist-info.json", "w") as f:
                json.dump(info, f, indent=4, cls=utils.NpEncoder)
        if verbose:
            print("No data to process. Exiting early...")
        return (info, None) if return_steps else info

    # --- Load model ---
    if verbose:
        print("Loading model...")

    model = load_model(
        model_file, model_type, check_md5=False, force_download=force_download
    )

    if model_type == "ssl" and (
        ssl_repo_path is None or not Path(ssl_repo_path).exists()
    ):
        print("Caching ssl-wearables repo...")
        sslmodel.get_sslnet(tag="v1.0.0", pretrained=False, repo_path=ssl_repo_path)
        print("Done caching ssl-wearables repo.")

    model.wd.sample_rate = model.sample_rate
    model.verbose = verbose
    model.wd.verbose = verbose
    model.wd.ssl_repo_path = ssl_repo_path

    if pytorch_device is not None:
        model.wd.device = pytorch_device

    elif model_type == "ssl":
        if torch.cuda.is_available():
            model.wd.device = "cuda:0"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            model.wd.device = "mps"
        else:
            model.wd.device = "cpu"

    Y, _, T_steps = model.predict_from_frame(data)

    # --- Save step counts / step times ---
    if persist_outputs:
        Y.to_csv(outdir / f"{basename}-Steps.csv.gz")
        T_steps.to_csv(outdir / f"{basename}-StepTimes.csv.gz", index=False)

    # --- ENMO summary ---
    enmo_summary = summarize_enmo(
        data,
        adjust_estimates=False,
        min_wear_per_day=min_wear_per_day,
        min_wear_per_hour=min_wear_per_hour,
        min_wear_per_minute=min_wear_per_minute,
    )
    info["ENMO(mg)"] = enmo_summary["avg"]
    info["ENMO(mg)_Weekend"] = enmo_summary["weekend_avg"]
    info["ENMO(mg)_Weekday"] = enmo_summary["weekday_avg"]
    info.update(
        {f"ENMO(mg)_Hour{h:02}": enmo_summary["hour_avgs"].loc[h] for h in range(24)}
    )
    info.update(
        {
            f"ENMO(mg)_Hour{h:02}_Weekend": enmo_summary["weekend_hour_avgs"].loc[h]
            for h in range(24)
        }
    )
    info.update(
        {
            f"ENMO(mg)_Hour{h:02}_Weekday": enmo_summary["weekday_hour_avgs"].loc[h]
            for h in range(24)
        }
    )

    if run_adjustment:
        # --- ENMO summary, adjusted ---
        enmo_summary_adj = summarize_enmo(
            data,
            adjust_estimates=True,
            min_wear_per_day=min_wear_per_day,
            min_wear_per_hour=min_wear_per_hour,
            min_wear_per_minute=min_wear_per_minute,
        )
        info["ENMOAdjusted(mg)"] = enmo_summary_adj["avg"]
        info["ENMOAdjusted(mg)_Weekend"] = enmo_summary_adj["weekend_avg"]
        info["ENMOAdjusted(mg)_Weekday"] = enmo_summary_adj["weekday_avg"]
        info.update(
            {
                f"ENMOAdjusted(mg)_Hour{h:02}": enmo_summary_adj["hour_avgs"].loc[h]
                for h in range(24)
            }
        )
        info.update(
            {
                f"ENMOAdjusted(mg)_Hour{h:02}_Weekend": enmo_summary_adj[
                    "weekend_hour_avgs"
                ].loc[h]
                for h in range(24)
            }
        )
        info.update(
            {
                f"ENMOAdjusted(mg)_Hour{h:02}_Weekday": enmo_summary_adj[
                    "weekday_hour_avgs"
                ].loc[h]
                for h in range(24)
            }
        )

    # --- Steps summary ---
    steps_summary = summarize_steps(
        Y,
        model.steptol,
        adjust_estimates=False,
        min_wear_per_day=min_wear_per_day,
        min_wear_per_hour=min_wear_per_hour,
        min_wear_per_minute=min_wear_per_minute,
    )
    info["TotalSteps"] = steps_summary["total_steps"]
    info["StepsDayAvg"] = steps_summary["avg_steps"]
    info["StepsDayMed"] = steps_summary["med_steps"]
    info["StepsDayMin"] = steps_summary["min_steps"]
    info["StepsDayMax"] = steps_summary["max_steps"]
    info["TotalSteps_Weekend"] = steps_summary["weekend_total_steps"]
    info["StepsDayAvg_Weekend"] = steps_summary["weekend_avg_steps"]
    info["StepsDayMed_Weekend"] = steps_summary["weekend_med_steps"]
    info["StepsDayMin_Weekend"] = steps_summary["weekend_min_steps"]
    info["StepsDayMax_Weekend"] = steps_summary["weekend_max_steps"]
    info["TotalSteps_Weekday"] = steps_summary["weekday_total_steps"]
    info["StepsDayAvg_Weekday"] = steps_summary["weekday_avg_steps"]
    info["StepsDayMed_Weekday"] = steps_summary["weekday_med_steps"]
    info["StepsDayMin_Weekday"] = steps_summary["weekday_min_steps"]
    info["StepsDayMax_Weekday"] = steps_summary["weekday_max_steps"]
    info["TotalWalking(mins)"] = steps_summary["total_walk"]
    info["WalkingDayAvg(mins)"] = steps_summary["avg_walk"]
    info["WalkingDayMed(mins)"] = steps_summary["med_walk"]
    info["WalkingDayMin(mins)"] = steps_summary["min_walk"]
    info["WalkingDayMax(mins)"] = steps_summary["max_walk"]
    info["TotalWalking(mins)_Weekend"] = steps_summary["weekend_total_walk"]
    info["WalkingDayAvg(mins)_Weekend"] = steps_summary["weekend_avg_walk"]
    info["WalkingDayMed(mins)_Weekend"] = steps_summary["weekend_med_walk"]
    info["WalkingDayMin(mins)_Weekend"] = steps_summary["weekend_min_walk"]
    info["WalkingDayMax(mins)_Weekend"] = steps_summary["weekend_max_walk"]
    info["TotalWalking(mins)_Weekday"] = steps_summary["weekday_total_walk"]
    info["WalkingDayAvg(mins)_Weekday"] = steps_summary["weekday_avg_walk"]
    info["WalkingDayMed(mins)_Weekday"] = steps_summary["weekday_med_walk"]
    info["WalkingDayMin(mins)_Weekday"] = steps_summary["weekday_min_walk"]
    info["WalkingDayMax(mins)_Weekday"] = steps_summary["weekday_max_walk"]
    info["Steps5thAt"] = steps_summary["ptile_at_avgs"]["p05_at"]
    info["Steps25thAt"] = steps_summary["ptile_at_avgs"]["p25_at"]
    info["Steps50thAt"] = steps_summary["ptile_at_avgs"]["p50_at"]
    info["Steps75thAt"] = steps_summary["ptile_at_avgs"]["p75_at"]
    info["Steps95thAt"] = steps_summary["ptile_at_avgs"]["p95_at"]
    info.update(
        {f"Steps_Hour{h:02}": steps_summary["hour_steps"].loc[h] for h in range(24)}
    )
    info.update(
        {
            f"Steps_Hour{h:02}_Weekend": steps_summary["weekend_hour_steps"].loc[h]
            for h in range(24)
        }
    )
    info.update(
        {
            f"Steps_Hour{h:02}_Weekday": steps_summary["weekday_hour_steps"].loc[h]
            for h in range(24)
        }
    )
    info.update(
        {
            f"Walking(mins)_Hour{h:02}": steps_summary["hour_walks"].loc[h]
            for h in range(24)
        }
    )
    info.update(
        {
            f"Walking(mins)_Hour{h:02}_Weekend": steps_summary[
                "weekend_hour_walks"
            ].loc[h]
            for h in range(24)
        }
    )
    info.update(
        {
            f"Walking(mins)_Hour{h:02}_Weekday": steps_summary[
                "weekday_hour_walks"
            ].loc[h]
            for h in range(24)
        }
    )


    if run_adjustment:
        # --- Steps summary, adjusted ---
        steps_summary_adj = summarize_steps(
            Y,
            model.steptol,
            adjust_estimates=True,
            min_wear_per_day=min_wear_per_day,
            min_wear_per_hour=min_wear_per_hour,
            min_wear_per_minute=min_wear_per_minute,
        )
        info["TotalStepsAdjusted"] = steps_summary_adj["total_steps"]
        info["StepsDayAvgAdjusted"] = steps_summary_adj["avg_steps"]
        info["StepsDayMedAdjusted"] = steps_summary_adj["med_steps"]
        info["StepsDayMinAdjusted"] = steps_summary_adj["min_steps"]
        info["StepsDayMaxAdjusted"] = steps_summary_adj["max_steps"]
        info["TotalStepsAdjusted_Weekend"] = steps_summary_adj["weekend_total_steps"]
        info["StepsDayAvgAdjusted_Weekend"] = steps_summary_adj["weekend_avg_steps"]
        info["StepsDayMedAdjusted_Weekend"] = steps_summary_adj["weekend_med_steps"]
        info["StepsDayMinAdjusted_Weekend"] = steps_summary_adj["weekend_min_steps"]
        info["StepsDayMaxAdjusted_Weekend"] = steps_summary_adj["weekend_max_steps"]
        info["TotalStepsAdjusted_Weekday"] = steps_summary_adj["weekday_total_steps"]
        info["StepsDayAvgAdjusted_Weekday"] = steps_summary_adj["weekday_avg_steps"]
        info["StepsDayMedAdjusted_Weekday"] = steps_summary_adj["weekday_med_steps"]
        info["StepsDayMinAdjusted_Weekday"] = steps_summary_adj["weekday_min_steps"]
        info["StepsDayMaxAdjusted_Weekday"] = steps_summary_adj["weekday_max_steps"]
        info["TotalWalkingAdjusted(mins)"] = steps_summary_adj["total_walk"]
        info["WalkingDayAvgAdjusted(mins)"] = steps_summary_adj["avg_walk"]
        info["WalkingDayMedAdjusted(mins)"] = steps_summary_adj["med_walk"]
        info["WalkingDayMinAdjusted(mins)"] = steps_summary_adj["min_walk"]
        info["WalkingDayMaxAdjusted(mins)"] = steps_summary_adj["max_walk"]
        info["TotalWalkingAdjusted(mins)_Weekend"] = steps_summary_adj["weekend_total_walk"]
        info["WalkingDayAvgAdjusted(mins)_Weekend"] = steps_summary_adj["weekend_avg_walk"]
        info["WalkingDayMedAdjusted(mins)_Weekend"] = steps_summary_adj["weekend_med_walk"]
        info["WalkingDayMinAdjusted(mins)_Weekend"] = steps_summary_adj["weekend_min_walk"]
        info["WalkingDayMaxAdjusted(mins)_Weekend"] = steps_summary_adj["weekend_max_walk"]
        info["TotalWalkingAdjusted(mins)_Weekday"] = steps_summary_adj["weekday_total_walk"]
        info["WalkingDayAvgAdjusted(mins)_Weekday"] = steps_summary_adj["weekday_avg_walk"]
        info["WalkingDayMedAdjusted(mins)_Weekday"] = steps_summary_adj["weekday_med_walk"]
        info["WalkingDayMinAdjusted(mins)_Weekday"] = steps_summary_adj["weekday_min_walk"]
        info["WalkingDayMaxAdjusted(mins)_Weekday"] = steps_summary_adj["weekday_max_walk"]
        info["Steps5thAtAdjusted"] = steps_summary_adj["ptile_at_avgs"]["p05_at"]
        info["Steps25thAtAdjusted"] = steps_summary_adj["ptile_at_avgs"]["p25_at"]
        info["Steps50thAtAdjusted"] = steps_summary_adj["ptile_at_avgs"]["p50_at"]
        info["Steps75thAtAdjusted"] = steps_summary_adj["ptile_at_avgs"]["p75_at"]
        info["Steps95thAtAdjusted"] = steps_summary_adj["ptile_at_avgs"]["p95_at"]
        info.update(
            {
                f"StepsAdjusted_Hour{h:02}": steps_summary_adj["hour_steps"].loc[h]
                for h in range(24)
            }
        )
        info.update(
            {
                f"StepsAdjusted_Hour{h:02}_Weekend": steps_summary_adj[
                    "weekend_hour_steps"
                ].loc[h]
                for h in range(24)
            }
        )
        info.update(
            {
                f"StepsAdjusted_Hour{h:02}_Weekday": steps_summary_adj[
                    "weekday_hour_steps"
                ].loc[h]
                for h in range(24)
            }
        )
        info.update(
            {
                f"WalkingAdjusted(mins)_Hour{h:02}": steps_summary_adj["hour_walks"].loc[h]
                for h in range(24)
            }
        )
        info.update(
            {
                f"WalkingAdjusted(mins)_Hour{h:02}_Weekend": steps_summary_adj[
                    "weekend_hour_walks"
                ].loc[h]
                for h in range(24)
            }
        )
        info.update(
            {
                f"WalkingAdjusted(mins)_Hour{h:02}_Weekday": steps_summary_adj[
                    "weekday_hour_walks"
                ].loc[h]
                for h in range(24)
            }
        )

    # --- Cadence summary ---
    cadence_summary = summarize_cadence(
        Y, model.steptol, min_walk_per_day=min_walk_per_day
    )
    info["CadencePeak1(steps/min)"] = cadence_summary["cadence_peak1"]
    info["CadencePeak30(steps/min)"] = cadence_summary["cadence_peak30"]
    info["Cadence95th(steps/min)"] = cadence_summary["cadence_p95"]
    info["CadencePeak1(steps/min)_Weekend"] = cadence_summary["weekend_cadence_peak1"]
    info["CadencePeak30(steps/min)_Weekend"] = cadence_summary["weekend_cadence_peak30"]
    info["Cadence95th(steps/min)_Weekend"] = cadence_summary["weekend_cadence_p95"]
    info["CadencePeak1(steps/min)_Weekday"] = cadence_summary["weekday_cadence_peak1"]
    info["CadencePeak30(steps/min)_Weekday"] = cadence_summary["weekday_cadence_peak30"]
    info["Cadence95th(steps/min)_Weekday"] = cadence_summary["weekday_cadence_p95"]

    # --- Cadence summary, adjusted ---
    if run_adjustment:
        cadence_summary_adj = summarize_cadence(
            Y, model.steptol, min_walk_per_day=min_walk_per_day, adjust_estimates=True
        )
        info["CadencePeak1Adjusted(steps/min)"] = cadence_summary_adj["cadence_peak1"]
        info["CadencePeak30Adjusted(steps/min)"] = cadence_summary_adj["cadence_peak30"]
        info["Cadence95thAdjusted(steps/min)"] = cadence_summary_adj["cadence_p95"]
        info["CadencePeak1Adjusted(steps/min)_Weekend"] = cadence_summary_adj[
            "weekend_cadence_peak1"
        ]
        info["CadencePeak30Adjusted(steps/min)_Weekend"] = cadence_summary_adj[
            "weekend_cadence_peak30"
        ]
        info["Cadence95thAdjusted(steps/min)_Weekend"] = cadence_summary_adj[
            "weekend_cadence_p95"
        ]
        info["CadencePeak1Adjusted(steps/min)_Weekday"] = cadence_summary_adj[
            "weekday_cadence_peak1"
        ]
        info["CadencePeak30Adjusted(steps/min)_Weekday"] = cadence_summary_adj[
            "weekday_cadence_peak30"
        ]
        info["Cadence95thAdjusted(steps/min)_Weekday"] = cadence_summary_adj[
            "weekday_cadence_p95"
        ]

    # --- Save Info.json ---
    if persist_outputs:
        with open(outdir / "wrist-info.json", "w") as f:
            json.dump(info, f, indent=4, cls=utils.NpEncoder)

    return (info, Y) if return_steps else info


if __name__ == "__main__":
    main()
