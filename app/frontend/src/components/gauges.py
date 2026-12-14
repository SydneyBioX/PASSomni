from frontend.src.constants import ACTIVITY_LABELS, ACTIVITY_COLORS
from html import escape

def build_gauge_html(df):
    """
    Generates a compact stacked distribution chart for each activity type.
    """
    if df.empty:
        return "<div style='color:#6B7280;'>No percentage data available.</div>"

    # Aggregate data
    stats = df.groupby("activity")["duration_sec"].sum()
    total_seconds = float(stats.sum())
    
    if total_seconds <= 0:
        return "<div>No duration recorded.</div>"

    segments_html = []
    legend_html = []
    for activity, seconds in stats.sort_values(ascending=False).items():
        pct = (seconds / total_seconds) * 100.0
        color = ACTIVITY_COLORS.get(activity, "#6B7280")
        label = escape(ACTIVITY_LABELS.get(activity, activity.title()))
        hours = seconds / 3600
        segment_width = max(pct, 1.2) if pct > 0 else 0
        percent_label = f"{pct:.0f}%" if pct >= 5 else ""
        
        segments_html.append(f"""
            <div title="{label}: {pct:.1f}%" style="width:{segment_width:.2f}%; min-width:12px; height:100%; background:{color}; display:flex; align-items:center; justify-content:center; color:#FFFFFF; font-size:12px; font-weight:800; line-height:1; overflow:hidden; white-space:nowrap;">
                {percent_label}
            </div>
        """)
        legend_html.append(f"""
            <div style="display:inline-flex; align-items:center; gap:6px; min-width:0;">
                <span style="width:9px; height:9px; border-radius:50%; background:{color}; flex:0 0 auto;"></span>
                <span style="font-size:13px; font-weight:700; color:#334155;">{label}</span>
                <span style="font-size:13px; color:#64748B;">{hours:.1f} h</span>
                <span style="font-size:13px; font-weight:800; color:#111827;">{pct:.0f}%</span>
            </div>
        """)

    return f"""
    <div style="font-family:inherit;">
        <div style="font-size:20px; font-weight:700; color:#111827; margin-bottom:12px;">Activity Distribution</div>
        <div style="background:#FFFFFF; border:1px solid #E5E7EB; border-radius:8px; padding:16px;">
            <div style="height:34px; display:flex; overflow:hidden; border-radius:999px; background:#EEF2F7; border:1px solid #D8E0EA;">
                {"".join(segments_html)}
            </div>
            <div style="display:flex; align-items:center; flex-wrap:wrap; gap:10px 18px; margin-top:12px;">
                {"".join(legend_html)}
            </div>
        </div>
    </div>
    """
