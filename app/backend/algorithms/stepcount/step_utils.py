import warnings
import os
import pathlib
import urllib
import shutil
from collections import defaultdict
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from stepcount import utils

__model_version__ = {
    "rf": "20230713",
    "ssl": "ssl-20230208"
}
__model_md5__ = {
    "rf": "9a6ef63ca4d651c937c18b25d5af4e72",
    "ssl": "eea6179f079b554d5e2c8c98ccea8423"
}

warnings.filterwarnings('ignore', message='Mean of empty slice')  # shut .median() warning when all-NaN


def download_models(force_download=False, ssl_repo_path=None):
    """Download all model files for offline use."""

    for model_type in ('ssl', 'rf'):
        pth = pathlib.Path(__file__).parent / f"{__model_version__[model_type]}.joblib.lzma"
        if force_download or not pth.exists():
            url = f"https://wearables-files.ndph.ox.ac.uk/files/models/stepcount/{__model_version__[model_type]}.joblib.lzma"
            print(f"Downloading {url}...")
            tmp_pth = pth.with_suffix('.tmp')
            try:
                with urllib.request.urlopen(url, timeout=60) as f_src, open(tmp_pth, "wb") as f_dst:
                    shutil.copyfileobj(f_src, f_dst)
                if utils.md5(tmp_pth) != __model_md5__[model_type]:
                    raise ValueError(
                        f"MD5 mismatch for {model_type} model. Download may be corrupted."
                    )
                os.replace(tmp_pth, pth)
            except Exception:
                if tmp_pth.exists():
                    tmp_pth.unlink()
                raise
            print(f"Saved to {pth}")
        else:
            print(f"Already exists: {pth}")

    # Cache ssl-wearables repo
    if ssl_repo_path is None:
        from stepcount import sslmodel
        print("Caching ssl-wearables repo...")
        sslmodel.get_sslnet(tag='v1.0.0', pretrained=False)
        print("Done caching ssl-wearables repo.")
    else:
        if not pathlib.Path(ssl_repo_path).is_dir():
            raise FileNotFoundError(
                f"--ssl-repo-path does not exist or is not a directory: {ssl_repo_path}"
            )
        print(f"Using local ssl-wearables repo: {ssl_repo_path}")

    print("All models downloaded.")


def load_model(
    model_path: str,
    model_type: str,
    check_md5: bool = True,
    force_download: bool = False
):
    """
    Load a trained model from the specified path. Download the model if it does not exist.

    This function attempts to load a trained model from the given path. If the model file does not 
    exist or if `force_download` is set to True, it downloads the model from a predefined URL. 
    Optionally, it can check the MD5 checksum of the downloaded file to ensure its integrity.

    Parameters:
    - model_path (str or pathlib.Path): The path to the model file.
    - model_type (str): The type of model: "rf" for random forest model, or "ssl" for self-supervised learning model.
    - check_md5 (bool, optional): Whether to check the MD5 checksum of the model file. Defaults to True.
    - force_download (bool, optional): Whether to force download the model file even if it exists. Defaults to False.

    Returns:
    - The loaded model object.

    Raises:
    - AssertionError: If the MD5 checksum of the model file does not match the expected value.

    Example:
        model = load_model("path/to/model.joblib", "ssl")
    """

    pth = pathlib.Path(model_path)

    if force_download or not pth.exists():

        url = f"https://wearables-files.ndph.ox.ac.uk/files/models/stepcount/{__model_version__[model_type]}.joblib.lzma"

        print(f"Downloading {url}...")

        with urllib.request.urlopen(url) as f_src, open(pth, "wb") as f_dst:
            shutil.copyfileobj(f_src, f_dst)

    if check_md5:
        assert utils.md5(pth) == __model_md5__[model_type], (
            "Model file is corrupted. Please run with --force-download "
            "to download the model file again."
        )

    return joblib.load(pth)


def summarize_enmo(
    data: pd.DataFrame,
    adjust_estimates: bool = False,
    min_wear_per_day: float = 21 * 60,
    min_wear_per_hour: float = 50,
    min_wear_per_minute: float = 0.5,
):
    """
    Summarize ENMO information from raw accelerometer data, e.g. daily and hourly averages, percentiles, etc.

    Parameters:
    - data (pd.DataFrame): A pandas DataFrame of raw accelerometer data with columns 'x', 'y', 'z'.
    - adjust_estimates (bool, optional): Whether to adjust estimates to account for missing data. Defaults to False.
    - min_wear_per_day (float, optional): The minimum required wear time (in minutes) for a day to be considered valid. Defaults to 21 hours.
    - min_wear_per_hour (float, optional): The minimum required wear time (in minutes) for an hour bin to be considered valid. Defaults to 50 minutes.
    - min_wear_per_minute (float, optional): The minimum required wear time (in minutes) for a minute bin to be considered valid. Defaults to 0.5 minutes (30 seconds).

    Returns:
    - dict: A dictionary containing various summary ENMO statistics.

    Example:
        summary = summarize_enmo(data, adjust_estimates=True)
    """

    def _is_enough(x, min_wear=None, dt=None):
        if min_wear is None:
            return True  # no minimum wear time, then default to True
        if dt is None:
            dt = utils.infer_freq(x.index).total_seconds()
        return x.notna().sum() * dt / 60 > min_wear

    def _mean(x, min_wear=None, dt=None):
        if not _is_enough(x, min_wear, dt):
            return np.nan
        return x.mean()

    # Truncated ENMO: Euclidean norm minus one and clipped at zero
    v = np.sqrt(data['x'] ** 2 + data['y'] ** 2 + data['z'] ** 2)
    v = np.clip(v - 1, a_min=0, a_max=None)
    v *= 1000  # convert to mg
    # promptly downsample to minutely to reduce future computation and memory at minimal loss to accuracy
    v = v.resample('min').mean()

    dt = utils.infer_freq(v.index).total_seconds()

    if adjust_estimates:
        v = utils.impute_missing(v)

    if adjust_estimates:
        # adjusted estimates account for NAs
        minutely = v.resample('min').agg(_mean, min_wear=min_wear_per_minute, dt=dt).rename('ENMO(mg)')  # up to 30s/min missingness
        hourly = v.resample('h').agg(_mean, min_wear=min_wear_per_hour, dt=dt).rename('ENMO(mg)')  # up to 10min/h missingness
        daily = v.resample('D').agg(_mean, min_wear=min_wear_per_day, dt=dt).rename('ENMO(mg)')  # up to 3h/d missingness
        # adjusted estimates first form a 7-day representative week before final aggregation
        # TODO: 7-day padding for shorter recordings
        day_of_week = utils.impute_days(daily).groupby(daily.index.weekday).mean()
        avg = day_of_week.mean()
        weekend_avg = day_of_week[day_of_week.index >= 5].mean()
        weekday_avg = day_of_week[day_of_week.index < 5].mean()
    else:
        # crude (unadjusted) estimates ignore NAs
        minutely = v.resample('min').mean().rename('ENMO(mg)')
        hourly = v.resample('h').mean().rename('ENMO(mg)')
        daily = v.resample('D').mean().rename('ENMO(mg)')
        avg = daily.mean()
        weekend_avg = daily[daily.index.weekday >= 5].mean()
        weekday_avg = daily[daily.index.weekday < 5].mean()

    # hour of day averages, 24-hour profile
    hour_avgs = hourly.groupby(hourly.index.hour).mean().reindex(range(24))
    weekend_hour_avgs = hourly[hourly.index.weekday >= 5].pipe(lambda x: x.groupby(x.index.hour).mean()).reindex(range(24))
    weekday_hour_avgs = hourly[hourly.index.weekday < 5].pipe(lambda x: x.groupby(x.index.hour).mean()).reindex(range(24))

    return {
        'avg': avg,
        'weekend_avg': weekend_avg,
        'weekday_avg': weekday_avg,
        'hourly': hourly,
        'daily': daily,
        'minutely': minutely,
        'hour_avgs': hour_avgs,
        'weekend_hour_avgs': weekend_hour_avgs,
        'weekday_hour_avgs': weekday_hour_avgs,
    }


def summarize_steps(
    Y: pd.Series, 
    steptol: int = 3, 
    adjust_estimates: bool = False,
    min_wear_per_day: float = 21 * 60,
    min_wear_per_hour: float = 50,
    min_wear_per_minute: float = 0.5,
):
    """
    Summarize a series of step counts, e.g. daily and hourly averages, percentiles, etc.

    Parameters:
    - Y (pd.Series): A pandas Series of step counts.
    - steptol (int, optional): The minimum number of steps per window for the window to be considered valid for calculation. Defaults to 3 steps per window.
    - adjust_estimates (bool, optional): Whether to adjust estimates to account for missing data. Defaults to False.
    - min_wear_per_day (float, optional): The minimum required wear time (in minutes) for a day to be considered valid. Defaults to 21 hours.
    - min_wear_per_hour (float, optional): The minimum required wear time (in minutes) for an hour bin to be considered valid. Defaults to 50 minutes.
    - min_wear_per_minute (float, optional): The minimum required wear time (in minutes) for a minute bin to be considered valid. Defaults to 0.5 minutes (30 seconds).

    Returns:
    - dict: A dictionary containing various summary step count statistics.

    Example:
        summary = summarize_steps(Y, steptol=3, adjust_estimates=True)
    """

    # there's a bug with .resample().sum(skipna)
    # https://github.com/pandas-dev/pandas/issues/29382

    def _is_enough(x, min_wear=None, dt=None):
        if min_wear is None:
            return True  # no minimum wear time, then default to True
        if dt is None:
            dt = utils.infer_freq(x.index).total_seconds()
        return x.notna().sum() * dt / 60 > min_wear

    def _sum(x, min_wear=None, dt=None):
        if x.isna().all():  # have to explicitly check this because pandas' .sum() returns 0 if all-NaN
            return np.nan
        if not _is_enough(x, min_wear, dt):
            return np.nan
        return x.sum()

    def _mean(x, min_wear=None, dt=None):
        if not _is_enough(x, min_wear, dt):
            return np.nan
        return x.mean()

    def _min(x, min_wear=None, dt=None):
        if not _is_enough(x, min_wear, dt):
            return np.nan
        return x.min()

    def _max(x, min_wear=None, dt=None):
        if not _is_enough(x, min_wear, dt):
            return np.nan
        return x.max()

    def _median(x, min_wear=None, dt=None):
        if not _is_enough(x, min_wear, dt):
            return np.nan
        return x.median()

    def _percentile_at(x, ps=(5, 25, 50, 75, 95), min_wear=None, dt=None):
        percentiles = {f'p{p:02}_at': np.nan for p in ps}
        if not _is_enough(x, min_wear, dt):
            return percentiles
        z = x.cumsum() / x.sum()
        for p in ps:
            try:
                p_at = z[z >= p / 100].index[0]
                p_at = p_at - p_at.floor('D')
                percentiles[f'p{p:02}_at'] = p_at
            except IndexError:
                pass
        return percentiles

    def _tdelta_to_str(tdelta):
        if pd.isna(tdelta):
            return np.nan
        hours, rem = divmod(tdelta.seconds, 3600)
        minutes, seconds = divmod(rem, 60)
        return f"{hours:02}:{minutes:02}:{seconds:02}"

    dt = utils.infer_freq(Y.index).total_seconds()
    W = Y.mask(~Y.isna(), Y >= steptol).astype('float')

    if adjust_estimates:
        Y = utils.impute_missing(Y)
        W = utils.impute_missing(W)

    # steps
    if adjust_estimates:
        # adjusted estimates account for NAs
        minutely_steps = Y.resample('min').agg(_sum, min_wear=min_wear_per_minute, dt=dt).rename('Steps')  # up to 30s/min missingness
        hourly_steps = Y.resample('h').agg(_sum, min_wear=min_wear_per_hour, dt=dt).rename('Steps')  # up to 10min/h missingness
        daily_steps = Y.resample('D').agg(_sum, min_wear=min_wear_per_day, dt=dt).rename('Steps')  # up to 3h/d missingness
        # adjusted estimates first form a 7-day representative week before final aggregation
        # TODO: 7-day padding for shorter recordings
        day_of_week = utils.impute_days(daily_steps).groupby(daily_steps.index.weekday).mean()
        avg_steps = day_of_week.mean()
        med_steps = day_of_week.median()
        min_steps = day_of_week.min()
        max_steps = day_of_week.max()
        # weekend stats
        weekend_avg_steps = day_of_week[day_of_week.index >= 5].mean()
        weekend_med_steps = day_of_week[day_of_week.index >= 5].median()
        weekend_min_steps = day_of_week[day_of_week.index >= 5].min()
        weekend_max_steps = day_of_week[day_of_week.index >= 5].max()
        # weekday stats
        weekday_avg_steps = day_of_week[day_of_week.index < 5].mean()
        weekday_med_steps = day_of_week[day_of_week.index < 5].median()
        weekday_min_steps = day_of_week[day_of_week.index < 5].min()
        weekday_max_steps = day_of_week[day_of_week.index < 5].max()
    else:
        # crude (unadjusted) estimates ignore NAs
        minutely_steps = Y.resample('min').agg(_sum).rename('Steps')
        hourly_steps = Y.resample('h').agg(_sum).rename('Steps')
        daily_steps = Y.resample('D').agg(_sum).rename('Steps')
        avg_steps = daily_steps.mean()
        med_steps = daily_steps.median()
        min_steps = daily_steps.min()
        max_steps = daily_steps.max()
        # weekend stats
        weekend_avg_steps = daily_steps[daily_steps.index.weekday >= 5].mean()
        weekend_med_steps = daily_steps[daily_steps.index.weekday >= 5].median()
        weekend_min_steps = daily_steps[daily_steps.index.weekday >= 5].min()
        weekend_max_steps = daily_steps[daily_steps.index.weekday >= 5].max()
        # weekday stats
        weekday_avg_steps = daily_steps[daily_steps.index.weekday < 5].mean()
        weekday_med_steps = daily_steps[daily_steps.index.weekday < 5].median()
        weekday_min_steps = daily_steps[daily_steps.index.weekday < 5].min()
        weekday_max_steps = daily_steps[daily_steps.index.weekday < 5].max()

    total_steps = daily_steps.sum() if not daily_steps.isna().all() else np.nan  # note that .sum() returns 0 if all-NaN
    # weekend/weekday totals
    weekend_total_steps = daily_steps[daily_steps.index.weekday >= 5].pipe(lambda x: x.sum() if not x.isna().all() else np.nan)
    weekday_total_steps = daily_steps[daily_steps.index.weekday < 5].pipe(lambda x: x.sum() if not x.isna().all() else np.nan)

    # walking
    if adjust_estimates:
        # adjusted estimates account for NAs
        # minutely_walk = (W.resample('min').agg(_sum, min_wear=min_wear_per_minute, dt=dt) * dt / 60).rename('Walk(mins)')  # up to 30s/min missingness
        hourly_walk = (W.resample('h').agg(_sum, min_wear=min_wear_per_hour, dt=dt) * dt / 60).rename('Walk(mins)')  # up to 10min/h missingness
        daily_walk = (W.resample('D').agg(_sum, min_wear=min_wear_per_day, dt=dt) * dt / 60).rename('Walk(mins)')  # up to 3h/d missingness
        # adjusted estimates first form a 7-day representative week before final aggregation
        # TODO: 7-day padding for shorter recordings
        day_of_week_walk = utils.impute_days(daily_walk).groupby(daily_walk.index.weekday).mean()
        avg_walk = day_of_week_walk.mean()
        med_walk = day_of_week_walk.median()
        min_walk = day_of_week_walk.min()
        max_walk = day_of_week_walk.max()
        # weekend stats
        weekend_avg_walk = day_of_week_walk[day_of_week_walk.index >= 5].mean()
        weekend_med_walk = day_of_week_walk[day_of_week_walk.index >= 5].median()
        weekend_min_walk = day_of_week_walk[day_of_week_walk.index >= 5].min()
        weekend_max_walk = day_of_week_walk[day_of_week_walk.index >= 5].max()
        # weekday stats
        weekday_avg_walk = day_of_week_walk[day_of_week_walk.index < 5].mean()
        weekday_med_walk = day_of_week_walk[day_of_week_walk.index < 5].median()
        weekday_min_walk = day_of_week_walk[day_of_week_walk.index < 5].min()
        weekday_max_walk = day_of_week_walk[day_of_week_walk.index < 5].max()
    else:
        # crude (unadjusted) estimates ignore NAs
        # minutely_walk = (W.resample('min').agg(_sum) * dt / 60).rename('Walk(mins)')
        hourly_walk = (W.resample('h').agg(_sum) * dt / 60).rename('Walk(mins)')
        daily_walk = (W.resample('D').agg(_sum) * dt / 60).rename('Walk(mins)')
        avg_walk = daily_walk.mean()
        med_walk = daily_walk.median()
        min_walk = daily_walk.min()
        max_walk = daily_walk.max()
        # weekend stats
        weekend_avg_walk = daily_walk[daily_walk.index.weekday >= 5].mean()
        weekend_med_walk = daily_walk[daily_walk.index.weekday >= 5].median()
        weekend_min_walk = daily_walk[daily_walk.index.weekday >= 5].min()
        weekend_max_walk = daily_walk[daily_walk.index.weekday >= 5].max()
        # weekday stats
        weekday_avg_walk = daily_walk[daily_walk.index.weekday < 5].mean()
        weekday_med_walk = daily_walk[daily_walk.index.weekday < 5].median()
        weekday_min_walk = daily_walk[daily_walk.index.weekday < 5].min()
        weekday_max_walk = daily_walk[daily_walk.index.weekday < 5].max()

    total_walk = daily_walk.sum() if not daily_walk.isna().all() else np.nan  # note that .sum() returns 0 if all-NaN
    # weekend/weekday walking totals
    weekend_total_walk = daily_walk[daily_walk.index.weekday >= 5].pipe(lambda x: x.sum() if not x.isna().all() else np.nan)
    weekday_total_walk = daily_walk[daily_walk.index.weekday < 5].pipe(lambda x: x.sum() if not x.isna().all() else np.nan)

    # time of accumulated steps
    if adjust_estimates:
        # adjusted estimates account for NAs
        daily_ptile_at = Y.groupby(pd.Grouper(freq='D')).apply(_percentile_at, min_wear=min_wear_per_day, dt=dt).unstack(1)  # up to 3h/d missingness
    else:
        # crude (unadjusted) estimates ignore NAs
        daily_ptile_at = Y.groupby(pd.Grouper(freq='D')).apply(_percentile_at).unstack(1)
    ptile_at_avgs = daily_ptile_at.mean()

    # hour of day averages, 24-hour profile
    hour_steps = hourly_steps.groupby(hourly_steps.index.hour).mean().reindex(range(24))
    weekend_hour_steps = hourly_steps[hourly_steps.index.weekday >= 5].pipe(lambda x: x.groupby(x.index.hour).mean()).reindex(range(24))
    weekday_hour_steps = hourly_steps[hourly_steps.index.weekday < 5].pipe(lambda x: x.groupby(x.index.hour).mean()).reindex(range(24))
    hour_walks = hourly_walk.groupby(hourly_walk.index.hour).mean().reindex(range(24))
    weekend_hour_walks = hourly_walk[hourly_walk.index.weekday >= 5].pipe(lambda x: x.groupby(x.index.hour).mean()).reindex(range(24))
    weekday_hour_walks = hourly_walk[hourly_walk.index.weekday < 5].pipe(lambda x: x.groupby(x.index.hour).mean()).reindex(range(24))

    # daily stats
    daily_steps = pd.concat([
        daily_walk,
        daily_steps.round().astype(pd.Int64Dtype()),
        # convert timedelta to human-friendly format
        daily_ptile_at.rename(columns={
            'p05_at': 'Steps5thAt',
            'p25_at': 'Steps25thAt',
            'p50_at': 'Steps50thAt',
            'p75_at': 'Steps75thAt',
            'p95_at': 'Steps95thAt'
        }).map(_tdelta_to_str).astype(pd.StringDtype()),
    ], axis=1)

    # round steps
    minutely_steps = minutely_steps.round().astype(pd.Int64Dtype())
    hourly_steps = hourly_steps.round().astype(pd.Int64Dtype())
    total_steps = utils.nanint(np.round(total_steps))
    avg_steps = utils.nanint(np.round(avg_steps))
    med_steps = utils.nanint(np.round(med_steps))
    min_steps = utils.nanint(np.round(min_steps))
    max_steps = utils.nanint(np.round(max_steps))
    weekend_total_steps = utils.nanint(np.round(weekend_total_steps))
    weekend_avg_steps = utils.nanint(np.round(weekend_avg_steps))
    weekend_med_steps = utils.nanint(np.round(weekend_med_steps))
    weekend_min_steps = utils.nanint(np.round(weekend_min_steps))
    weekend_max_steps = utils.nanint(np.round(weekend_max_steps))
    weekday_total_steps = utils.nanint(np.round(weekday_total_steps))
    weekday_avg_steps = utils.nanint(np.round(weekday_avg_steps))
    weekday_med_steps = utils.nanint(np.round(weekday_med_steps))
    weekday_min_steps = utils.nanint(np.round(weekday_min_steps))
    weekday_max_steps = utils.nanint(np.round(weekday_max_steps))
    hour_steps = hour_steps.round().astype(pd.Int64Dtype())
    weekend_hour_steps = weekend_hour_steps.round().astype(pd.Int64Dtype())
    weekday_hour_steps = weekday_hour_steps.round().astype(pd.Int64Dtype())
    # convert timedelta to human-friendly format
    ptile_at_avgs = ptile_at_avgs.map(_tdelta_to_str)

    return {
        'minutely_steps': minutely_steps,
        'hourly_steps': hourly_steps,
        'daily_steps': daily_steps,
        # steps, overall stats
        'total_steps': total_steps,
        'avg_steps': avg_steps,
        'med_steps': med_steps,
        'min_steps': min_steps,
        'max_steps': max_steps,
        # steps, weekend stats
        'weekend_total_steps': weekend_total_steps,
        'weekend_avg_steps': weekend_avg_steps,
        'weekend_med_steps': weekend_med_steps,
        'weekend_min_steps': weekend_min_steps,
        'weekend_max_steps': weekend_max_steps,
        # steps, weekday stats
        'weekday_total_steps': weekday_total_steps,
        'weekday_avg_steps': weekday_avg_steps,
        'weekday_med_steps': weekday_med_steps,
        'weekday_min_steps': weekday_min_steps,
        'weekday_max_steps': weekday_max_steps,
        # walking, overall stats
        'total_walk': total_walk,
        'avg_walk': avg_walk,
        'med_walk': med_walk,
        'min_walk': min_walk,
        'max_walk': max_walk,
        # walking, weekend stats
        'weekend_total_walk': weekend_total_walk,
        'weekend_avg_walk': weekend_avg_walk,
        'weekend_med_walk': weekend_med_walk,
        'weekend_min_walk': weekend_min_walk,
        'weekend_max_walk': weekend_max_walk,
        # walking, weekday stats
        'weekday_total_walk': weekday_total_walk,
        'weekday_avg_walk': weekday_avg_walk,
        'weekday_med_walk': weekday_med_walk,
        'weekday_min_walk': weekday_min_walk,
        'weekday_max_walk': weekday_max_walk,
        # hour of day averages
        'hour_steps': hour_steps,
        'weekend_hour_steps': weekend_hour_steps,
        'weekday_hour_steps': weekday_hour_steps,
        'hour_walks': hour_walks,
        'weekend_hour_walks': weekend_hour_walks,
        'weekday_hour_walks': weekday_hour_walks,
        # time of accumulated steps
        'ptile_at_avgs': ptile_at_avgs,
    }


def summarize_cadence(
    Y: pd.Series,
    steptol: int = 3,
    min_walk_per_day: int = 5,
    adjust_estimates: bool = False
):
    """
    Summarize cadence information from a series of step counts.

    Parameters:
    - Y (pd.Series): A pandas Series of step counts.
    - steptol (int, optional): The minimum number of steps per window for the window to be considered valid for calculation. Defaults to 3 steps per window.
    - min_walk_per_day (int, optional): The minimum number of walking minutes per day for cadence calculation. Defaults to 5 minutes.
    - adjust_estimates (bool, optional): Whether to adjust estimates to account for missing data. Defaults to False.

    Returns:
    - dict: A dictionary containing various summary cadence statistics.

    Example:
        summary = summarize_cadence(Y, steptol=3, adjust_estimates=True)
    """

    # TODO: split walking and running cadence?

    dt = utils.infer_freq(Y.index).total_seconds()
    min_steps_per_min = steptol * 60 / dt  # rescale steptol to steps/min

    def _cadence_max(x, min_steps_per_min=min_steps_per_min, min_walk_per_day=min_walk_per_day, n=1):
        y = x[x >= min_steps_per_min]
        # if not enough walking time, return NA.
        # note: min_walk_per_day in minutes, x must be minutely
        if len(y) < min_walk_per_day:
            return np.nan
        return y.nlargest(n, keep='all').mean()

    def _cadence_p95(x, min_steps_per_min=min_steps_per_min, min_walk_per_day=min_walk_per_day):
        y = x[x >= min_steps_per_min]
        # if not enough walking time, return NA.
        # note: min_walk_per_day in minutes, x must be minutely
        if len(y) < min_walk_per_day:
            return np.nan
        return y.quantile(.95)

    minutely = Y.resample('min').sum().rename('Steps')  # steps/min

    # cadence https://jamanetwork.com/journals/jama/fullarticle/2763292

    daily_cadence_peak1 = minutely.resample('D').agg(_cadence_max, n=1).rename('CadencePeak1(steps/min)')
    daily_cadence_peak30 = minutely.resample('D').agg(_cadence_max, n=30).rename('CadencePeak30(steps/min)')
    daily_cadence_p95 = minutely.resample('D').agg(_cadence_p95).rename('Cadence95th(steps/min)')

    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='Mean of empty slice')

        if adjust_estimates:
            # adjusted estimates first form a 7-day representative week before final aggregation
            # TODO: 7-day padding for shorter recordings
            # TODO: maybe impute output daily_cadence? but skip user-excluded days
            day_of_week_cadence_peak1 = utils.impute_days(daily_cadence_peak1, method='median').groupby(daily_cadence_peak1.index.weekday).median()
            day_of_week_cadence_peak30 = utils.impute_days(daily_cadence_peak30, method='median').groupby(daily_cadence_peak30.index.weekday).median()
            day_of_week_cadence_p95 = utils.impute_days(daily_cadence_p95, method='median').groupby(daily_cadence_p95.index.weekday).median()

            cadence_peak1 = day_of_week_cadence_peak1.median()
            cadence_peak30 = day_of_week_cadence_peak30.median()
            cadence_p95 = day_of_week_cadence_p95.median()
            # weekend stats
            weekend_cadence_peak1 = day_of_week_cadence_peak1[day_of_week_cadence_peak1.index >= 5].median()
            weekend_cadence_peak30 = day_of_week_cadence_peak30[day_of_week_cadence_peak30.index >= 5].median()
            weekend_cadence_p95 = day_of_week_cadence_p95[day_of_week_cadence_p95.index >= 5].median()
            # weekday stats
            weekday_cadence_peak1 = day_of_week_cadence_peak1[day_of_week_cadence_peak1.index < 5].median()
            weekday_cadence_peak30 = day_of_week_cadence_peak30[day_of_week_cadence_peak30.index < 5].median()
            weekday_cadence_p95 = day_of_week_cadence_p95[day_of_week_cadence_p95.index < 5].median()

        else:
            cadence_peak1 = daily_cadence_peak1.median()
            cadence_peak30 = daily_cadence_peak30.median()
            cadence_p95 = daily_cadence_p95.median()
            # weekend stats
            weekend_cadence_peak1 = daily_cadence_peak1[daily_cadence_peak1.index.weekday >= 5].median()
            weekend_cadence_peak30 = daily_cadence_peak30[daily_cadence_peak30.index.weekday >= 5].median()
            weekend_cadence_p95 = daily_cadence_p95[daily_cadence_p95.index.weekday >= 5].median()
            # weekday stats
            weekday_cadence_peak1 = daily_cadence_peak1[daily_cadence_peak1.index.weekday < 5].median()
            weekday_cadence_peak30 = daily_cadence_peak30[daily_cadence_peak30.index.weekday < 5].median()
            weekday_cadence_p95 = daily_cadence_p95[daily_cadence_p95.index.weekday < 5].median()

    daily = pd.concat([
        daily_cadence_peak1.round().astype(pd.Int64Dtype()),
        daily_cadence_peak30.round().astype(pd.Int64Dtype()),
        daily_cadence_p95.round().astype(pd.Int64Dtype()),
    ], axis=1)

    return {
        'daily': daily,
        'cadence_peak1': utils.nanint(np.round(cadence_peak1)),
        'cadence_peak30': utils.nanint(np.round(cadence_peak30)),
        'cadence_p95': utils.nanint(np.round(cadence_p95)),
        # weekend stats
        'weekend_cadence_peak1': utils.nanint(np.round(weekend_cadence_peak1)),
        'weekend_cadence_peak30': utils.nanint(np.round(weekend_cadence_peak30)),
        'weekend_cadence_p95': utils.nanint(np.round(weekend_cadence_p95)),
        # weekday stats
        'weekday_cadence_peak1': utils.nanint(np.round(weekday_cadence_peak1)),
        'weekday_cadence_peak30': utils.nanint(np.round(weekday_cadence_peak30)),
        'weekday_cadence_p95': utils.nanint(np.round(weekday_cadence_p95)),
    }


def plot(Y, title=None):
    """
    Plot time series of steps per minute for each day.

    Parameters:
    - Y: pandas Series or DataFrame with a 'Steps' column. Must have a DatetimeIndex.

    Returns:
    - fig: matplotlib figure object
    """

    MAX_STEPS_PER_MINUTE = 180

    if isinstance(Y, pd.DataFrame):
        Y = Y['Steps']

    assert isinstance(Y, pd.Series), "Y must be a pandas Series, or a DataFrame with a 'Steps' column"

    # Resample to 1 minute intervals
    # Note: .sum() returns 0 when all values are NaN, so we need to use a custom function
    def _sum(x):
        if x.isna().all():
            return np.nan
        return x.sum()

    Y = Y.resample('1min').agg(_sum)

    dates_index = Y.index.normalize()
    unique_dates = dates_index.unique()

    # Set the plot figure and size
    fig = plt.figure(figsize=(10, len(unique_dates) * 2))

    # Group by each day
    for i, (day, y) in enumerate(Y.groupby(dates_index)):
        ax = fig.add_subplot(len(unique_dates), 1, i + 1)

        # Plot steps
        ax.plot(y.index, y, label='steps/min')

        # Grey shading where NA
        ax.fill_between(y.index, -10, MAX_STEPS_PER_MINUTE, where=y.isna(), color='grey', alpha=0.3, interpolate=True, label='missing')

        # Formatting the x-axis to show hours and minutes
        ax.xaxis.set_major_locator(mdates.HourLocator(interval=1))
        ax.xaxis.set_minor_locator(mdates.MinuteLocator(interval=15))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))

        # Set x-axis limits to start at 00:00 and end at 24:00
        ax.set_xlim(day, day + pd.DateOffset(days=1))
        # Set y-axis limits
        ax.set_ylim(-10, MAX_STEPS_PER_MINUTE)

        ax.tick_params(axis='x', rotation=45)
        ax.set_ylabel('steps/min')
        ax.set_title(day.strftime('%Y-%m-%d'))
        ax.grid(True)
        ax.legend(loc='upper left')

    if title:
        fig.suptitle(title)

    fig.tight_layout()

    return fig
