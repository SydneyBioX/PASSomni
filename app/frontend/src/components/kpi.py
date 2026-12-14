from datetime import datetime
from html import escape
import re

import pandas as pd


def _first_available_value(df, column_names):
    for column in column_names:
        if column in df.columns and not df[column].dropna().empty:
            return df[column].dropna().iloc[0]
    return None


def _numeric_values(df, column_names):
    for column in column_names:
        if column in df.columns:
            values = df[column].dropna()
            if not values.empty:
                numeric = pd.to_numeric(values, errors="coerce").dropna()
                if not numeric.empty:
                    return numeric
    return None


def _numeric_values_by_source(df, column_names):
    for column in column_names:
        if column in df.columns:
            values = df[["source_file", column]].copy() if "source_file" in df.columns else df[[column]].copy()
            values[column] = pd.to_numeric(values[column], errors="coerce")
            values = values.dropna(subset=[column])
            if values.empty:
                continue
            if "source_file" in values.columns:
                values = values.drop_duplicates(subset=["source_file"])
            return values[column]
    return None


def _numeric_activity_values_by_source(df, column_names, activity_name):
    if "activity" not in df.columns:
        return None

    activity_key = "_".join(str(activity_name).strip().lower().replace("-", " ").split())
    activity_values = df["activity"].map(
        lambda value: "_".join(str(value).strip().lower().replace("-", " ").split())
    )
    return _numeric_values_by_source(df[activity_values == activity_key], column_names)


def _format_steps_per_day(df):
    steps_per_day = _numeric_values_by_source(
        df,
        ["StepsDayAvg", "steps_per_day", "total_steps_per_day", "StepsDayAvgAdjusted"],
    )
    if steps_per_day is not None:
        return f"{float(steps_per_day.mean()):,.0f}"

    step_count = _numeric_values(df, ["step_count"])
    if step_count is not None:
        recording_days = _numeric_values_by_source(df, ["recording_days"])
        if recording_days is not None and float(recording_days.sum()) > 0:
            return f"{float(step_count.sum()) / float(recording_days.sum()):,.0f}"
        duration_hours = _numeric_values_by_source(df, ["duration_hour"])
        if duration_hours is not None and float(duration_hours.sum()) > 0:
            return f"{float(step_count.sum()) / (float(duration_hours.sum()) / 24):,.0f}"

    return "--"


def _format_cadence(df):
    cadence = _numeric_values_by_source(
        df,
        [
            "CadencePeak1(steps/min)",
            "cadence_peak1_steps_per_min",
            "CadencePeak30(steps/min)",
        ],
    )

    if cadence is None:
        cadence = _numeric_activity_values_by_source(
            df,
            ["cadence_steps_per_min"],
            "walking",
        )

    if cadence is None:
        cadence = _numeric_values_by_source(df, ["cadence_steps_per_min"])

    if cadence is None:
        return "--"
    cadence = cadence[cadence > 0]
    if cadence.empty:
        return "--"
    return f"{float(cadence.mean()):,.0f}"


def _format_intensity(df):
    intensity = _first_available_value(
        df,
        ["activity_intensity_mean", "intensity_mean", "activity_intensity", "intensity", "intensity_level"],
    )
    if intensity is None:
        return "--"
    try:
        return f"{float(intensity):.2f}"
    except (TypeError, ValueError):
        pass
    return str(intensity).title()


def _participant_id(df):
    pid = _first_available_value(df, ["participant_id", "participant", "pid"])
    if pid is None:
        return "--"
    return str(pid).split("_")[0].split("-")[0]


def _format_date_text(text):
    text = str(text)
    for fmt in ("%Y-%m-%d", "%Y/%m/%d", "%d/%m/%Y"):
        try:
            return datetime.strptime(text[:10], fmt).strftime("%d %b %Y").lstrip("0")
        except ValueError:
            continue
    return text


def _date_from_file_names(file_names):
    if file_names is None:
        return None
    if isinstance(file_names, (str, bytes)):
        file_names = [file_names]
    for file_name in file_names:
        # Paths can originate on Windows even when this UI runs on another OS.
        basename = str(file_name).replace("\\", "/").rsplit("/", 1)[-1]
        pattern = r"(?<![A-Za-z0-9])((?:19|20)\d{2})[-_.]?(\d{2})[-_.]?(\d{2})(?![A-Za-z0-9])"
        for match in re.finditer(pattern, basename):
            try:
                parsed = datetime(*(int(value) for value in match.groups()))
            except ValueError:
                continue
            return parsed.strftime("%d %b %Y").lstrip("0")
    return None


def _collection_date(df, metadata=None):
    metadata = metadata or {}
    file_date = _date_from_file_names(metadata.get("file_names"))
    if file_date:
        return file_date

    date_value = _first_available_value(df, ["collection_date", "recording_date", "date"])
    if date_value is not None:
        for fmt in ("%Y-%m-%d", "%Y/%m/%d", "%d/%m/%Y"):
            try:
                return datetime.strptime(str(date_value)[:10], fmt).strftime("%d %b %Y").lstrip("0")
            except ValueError:
                continue
    if "source_file" in df:
        source_date = _date_from_file_names(df["source_file"].dropna().unique())
        if source_date:
            return source_date
    pid = _first_available_value(df, ["pid"])
    if pid is not None:
        # The live source key appends a ten-character SHA-1 prefix, not a date.
        original_stem = re.sub(r"_[0-9a-fA-F]{10}$", "", str(pid))
        return _date_from_file_names([original_stem]) or "--"
    return "--"


def _metadata_card(label, value):
    return f"""
        <div style="background:#FFFFFF; border:1px solid #D8E0EA; border-radius:8px; padding:12px 14px;">
            <div style="font-size:11px; color:#64748B; text-transform:uppercase; font-weight:700;">{escape(label)}</div>
            <div style="font-size:20px; font-weight:800; color:#111827; margin-top:4px;">{escape(str(value))}</div>
        </div>
    """


def _metric_icon(kind):
    if kind == "steps":
        return """
            <svg viewBox="0 0 24 24" width="28" height="28" aria-hidden="true" style="display:block;">
                <path d="M8.8 3.5c1.9 0 3.2 1.6 2.7 3.4l-.8 3.2c-.3 1.3-1.5 2.2-2.8 2.2H6.6c-1.8 0-3.1-1.6-2.7-3.4l.8-3.2c.4-1.3 1.5-2.2 2.9-2.2h1.2Z" fill="#2563EB"/>
                <path d="M16.9 11.1c1.7 0 2.9 1.4 2.5 3.1l-.6 2.6c-.3 1.2-1.4 2-2.6 2h-1.1c-1.7 0-2.9-1.4-2.5-3.1l.6-2.6c.3-1.2 1.4-2 2.6-2h1.1Z" fill="#60A5FA"/>
            </svg>
        """
    if kind == "cadence":
        return """
            <svg viewBox="0 0 24 24" width="28" height="28" aria-hidden="true" style="display:block;">
                <path d="M12 3a9 9 0 1 0 9 9h-3a6 6 0 1 1-6-6V3Z" fill="#0D9488"/>
                <path d="M13 2v11l6-6-6-5Z" fill="#14B8A6"/>
            </svg>
        """
    return """
        <svg viewBox="0 0 24 24" width="28" height="28" aria-hidden="true" style="display:block;">
            <path d="M13.3 2 4.8 13.4h6.1L9.8 22l9.4-12.7h-6.4L13.3 2Z" fill="#EA580C"/>
        </svg>
    """


def _dataset_cards(df, metadata):
    metadata = metadata or {}
    total_hours = float(df["duration_hour"].sum()) if not df.empty else 0.0
    duration_label = f"{total_hours:,.0f} h"

    return [
        ("Participant ID", _participant_id(df)),
        ("Files", metadata.get("file_count", "--")),
        ("Sensor", metadata.get("sensor", "--")),
        ("Collection Date", _collection_date(df, metadata)),
        ("Duration", duration_label),
        ("Run Time", metadata.get("runtime_minutes", "--")),
    ]


def _metric_cards(df, runtime):
    return [
        ("Average Steps/Day", _format_steps_per_day(df), _metric_icon("steps")),
        ("Cadence Steps/Min", _format_cadence(df), _metric_icon("cadence")),
    ]


def build_dataset_summary_html(df, metadata=None):
    """
    Constructs the full-width dataset identity row.
    """
    dataset_html = "".join(_metadata_card(label, value) for label, value in _dataset_cards(df, metadata or {}))

    return f"""
    <div style="font-family: inherit; margin-bottom:14px;">
        <div style="font-size:20px; font-weight:700; color:#111827; margin-bottom:12px;">Dataset Summary</div>
        <div style="display:grid; grid-template-columns: repeat(6, minmax(0, 1fr)); gap:10px;">
            {dataset_html}
        </div>
    </div>
    """


def build_kpi_html(df, runtime, metadata=None):
    """
    Constructs a responsive grid of analysis metric cards.
    """
    metrics = _metric_cards(df, runtime)

    # Generate individual card HTML
    card_html = "".join(f"""
        <div style="background:#F7F8FA; border:1px solid #E5E7EB; border-radius:8px; padding:18px 18px; min-height:168px; display:flex; flex-direction:column; justify-content:space-between;">
            <div style="width:44px; height:44px; border-radius:8px; background:#EFF6FF; display:flex; align-items:center; justify-content:center;">
                {icon}
            </div>
            <div>
                <div style="font-size:11px; color:#6B7280; text-transform:uppercase; font-weight:700;">{escape(label)}</div>
                <div style="font-size:28px; font-weight:800; color:#111827; margin-top:6px;">{escape(str(value))}</div>
            </div>
        </div>
    """ for label, value, icon in metrics)

    return f"""
    <div style="font-family: inherit;">
        <div style="font-size:20px; font-weight:700; color:#111827; margin-bottom:10px;">Analysis Metrics</div>
        <div style="display:grid; grid-template-columns: repeat(2, 1fr); gap:12px;">
            {card_html}
        </div>
    </div>
    """
