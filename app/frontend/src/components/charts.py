from frontend.src.constants import ACTIVITY_LABELS, ACTIVITY_COLORS
from html import escape

import pandas as pd

def format_activity_name(activity):
    return ACTIVITY_LABELS.get(activity, activity.replace("-", " ").title())

def build_bar_chart_html(df):
    if df.empty: return "<div>No activity data available.</div>"

    value_column = next(
        (
            column
            for column in (
                "kilojoules_mean",
                "mean_kilojoules",
                "kilojoules",
                "activity_intensity_mean",
                "intensity_mean",
                "activity_intensity",
                "intensity",
            )
            if column in df.columns
        ),
        None,
    )
    if value_column is None:
        return "<div>No kilojoule data available.</div>"

    chart_df = df.copy()
    chart_df[value_column] = pd.to_numeric(chart_df[value_column], errors="coerce")
    chart_df = chart_df.dropna(subset=[value_column])
    if chart_df.empty:
        return "<div>No kilojoule data available.</div>"

    chart_df = chart_df.groupby("activity", as_index=False)[value_column].mean()
    chart_df = chart_df.sort_values(value_column, ascending=False)
    max_kilojoules = max(float(chart_df[value_column].max()), 1.0)

    rows = []
    for _, row in chart_df.iterrows():
        act, kilojoules = str(row["activity"]), float(row[value_column])
        width = max(8.0, (kilojoules / max_kilojoules) * 100.0)
        color = ACTIVITY_COLORS.get(act, "#6B7280")
        rows.append(f"""
            <div style="margin-bottom:14px;">
                <div style="display:flex;justify-content:space-between;font-size:14px;">
                    <span style="font-weight:600;">{escape(format_activity_name(act))}</span>
                    <span>{kilojoules:.2f}</span>
                </div>
                <div style="background:#EEF2F7;border-radius:999px;height:12px;">
                    <div style="width:{width}%;height:100%;background:{color};border-radius:999px;"></div>
                </div>
            </div>
        """)
    return f"""
        <div style="font-family:inherit; height:100%; display:flex; flex-direction:column;">
            <div style="font-size:20px; font-weight:700; color:#111827; margin-bottom:10px;">Mean Kilojoules</div>
            <div style="background:#FFFFFF; border:1px solid #E5E7EB; border-radius:8px; padding:18px; flex:1; min-height:0;">
                {''.join(rows)}
            </div>
        </div>
    """
