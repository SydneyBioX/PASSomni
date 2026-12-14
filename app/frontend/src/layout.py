import gradio as gr
import uuid
from html import escape

MEDICAL_BLUE = "#2563EB"
MEDICAL_BLUE_DARK = "#1E40AF"
MEDICAL_BLUE_PALE = "#DBEAFE"
MEDICAL_BORDER = "#D8E0EA"
SUPPORTED_FORMATS = (".cwa", ".gt3x", ".csv", ".csv.gz", ".npy", ".npz", ".bin", ".datx")
SUPPORTED_FORMATS_LABEL = ", ".join(SUPPORTED_FORMATS)
APP_THEME = gr.themes.Soft(
    primary_hue="blue",
    secondary_hue="sky",
    neutral_hue="slate",
)
APP_CSS = """
.gradio-container {
    --button-primary-background-fill: #2563EB !important;
    --button-primary-background-fill-hover: #1E40AF !important;
    --button-primary-border-color: #2563EB !important;
    --button-primary-border-color-hover: #1E40AF !important;
    --loader-color: #2563EB !important;
    --border-color-primary: #D8E0EA !important;
    --block-border-color: #D8E0EA !important;
    --input-border-color: #D8E0EA !important;
}

.gradio-container footer,
.gradio-container .footer {
    display: none !important;
}

.gradio-container button.primary,
.gradio-container button.primary:hover,
.gradio-container button.primary:focus {
    background: #2563EB !important;
    border-color: #2563EB !important;
    color: #FFFFFF !important;
}

.gradio-container button.primary:hover {
    background: #1E40AF !important;
    border-color: #1E40AF !important;
}

.gradio-container .wrap .loader,
.gradio-container .loader,
.gradio-container .spinner,
.gradio-container [class*="spinner"],
.gradio-container [class*="loader"] {
    border-color: #DBEAFE !important;
    border-top-color: #2563EB !important;
    color: #2563EB !important;
}

.gradio-container .block,
.gradio-container .panel,
.gradio-container .form,
.gradio-container .row,
.gradio-container .wrap,
.gradio-container hr {
    border-color: #D8E0EA !important;
}

.gradio-container .analysis-results-row {
    align-items: stretch !important;
}

.gradio-container .analysis-results-left,
.gradio-container .analysis-results-right {
    gap: 12px !important;
}

.gradio-container .analysis-results-right,
.gradio-container .analysis-results-right > div,
.gradio-container .analysis-results-right .html-container {
    height: 100% !important;
}
"""


def _html_text(value):
    return escape(str(value))


def _normalise_files(file_list):
    if not file_list:
        return []
    if isinstance(file_list, (str, bytes)):
        return [file_list]
    return list(file_list)


def _file_count_label(file_count):
    return f"{file_count} file" if file_count == 1 else f"{file_count} files"


def build_progress_html(
    percent=0,
    label="Waiting",
    step_label="Ready",
    elapsed="--",
    show_elapsed=False,
):
    percent = max(0, min(100, int(percent)))
    label = _html_text(label)
    step_label = _html_text(step_label)
    elapsed = _html_text(elapsed)
    detail_columns = "repeat(2, minmax(0, 1fr))" if show_elapsed else "minmax(0, 1fr)"
    elapsed_html = ""
    if show_elapsed:
        elapsed_html = f"""
                <div>
                    <div style="font-size:11px; color:#64748B; text-transform:uppercase; font-weight:700;">Run timing</div>
                    <div style="font-size:13px; color:#111827; font-weight:700;">{elapsed}</div>
                </div>
        """
    return f"""
        <div style="font-family:inherit; padding:12px 16px; background:#FFFFFF; border:1px solid {MEDICAL_BORDER}; border-radius:8px;">
            <div style="display:flex; justify-content:space-between; align-items:flex-start; gap:12px; margin-bottom:8px;">
                <div>
                    <div style="font-size:16px; font-weight:800; color:#111827;">Analysis Status</div>
                    <div style="font-size:13px; font-weight:700; color:{MEDICAL_BLUE}; margin-top:2px;">{step_label}</div>
                </div>
                <div style="font-size:13px; font-weight:800; color:{MEDICAL_BLUE};">{percent}%</div>
            </div>
            <div style="height:14px; background:{MEDICAL_BLUE_PALE}; border-radius:999px; overflow:hidden; border:1px solid {MEDICAL_BORDER};">
                <div style="width:{percent}%; height:100%; background:{MEDICAL_BLUE}; border-radius:999px; transition:width 220ms ease;"></div>
            </div>
            <div style="display:grid; grid-template-columns:{detail_columns}; gap:10px; margin-top:10px;">
                <div>
                    <div style="font-size:11px; color:#64748B; text-transform:uppercase; font-weight:700;">Current Task</div>
                    <div style="font-size:13px; color:#111827; font-weight:700;">{label}</div>
                </div>
                {elapsed_html}
            </div>
        </div>
    """


def build_app_ui(process_fn, show_analytics_fn, reset_fn, stop_fn):
    with gr.Blocks(title="PASSomni Dashboard") as demo:
        results_state = gr.State({})
        request_state = gr.State("")
        gr.Markdown("# PASSomni\nWearable Activity Analysis")
        with gr.Row():
            sensor = gr.Dropdown(label="Sensor Location", choices=["Wrist", "Thigh"], value="Wrist")
            mode = gr.Radio(["Upload", "Directory"], value="Upload", label="Input mode")
        files = gr.File(label=f"Upload files: {SUPPORTED_FORMATS_LABEL}", file_count="directory", file_types=list(SUPPORTED_FORMATS))
        directory = gr.Textbox(label="Input directory on this machine", visible=False)
        run_directory = gr.Textbox(label="Run directory — leave blank for a new run; reuse to resume")
        retry = gr.Checkbox(label="Retry failed participants on resume", value=True)
        gr.Markdown("DATX: experimental activPAL raw reader; only 8-bit ±2g triaxial recordings. Real-recording validation pending.")
        with gr.Row():
            start = gr.Button("Run / Resume", variant="primary")
            stop = gr.Button("Stop after current participant")
            reset = gr.Button("New analysis")
        gr.Markdown('To reconnect after refreshing the browser, enter the existing run directory and choose Run / Resume. Processing time excludes downtime; calendar span includes it.')
        show = gr.Button("Show Analytics", visible=False, interactive=False)
        progress = gr.HTML(visible=False)
        dataset = gr.HTML(visible=False)
        with gr.Row():
            with gr.Column():
                kpi = gr.HTML(visible=False)
                gauges = gr.HTML(visible=False)
            bar = gr.HTML(visible=False)
        mode.change(lambda value: (gr.update(visible=value == 'Upload'), gr.update(visible=value == 'Directory')),
                    inputs=mode, outputs=[files, directory], queue=False)
        def prepare():
            return gr.update(interactive=False), gr.update(interactive=False), uuid.uuid4().hex
        start.click(prepare, outputs=[start, reset, request_state]).then(
            process_fn, inputs=[files, sensor, mode, directory, run_directory, retry, request_state],
            outputs=[show, results_state, progress, dataset, kpi, bar, gauges, run_directory, request_state],
        ).then(lambda: (gr.update(interactive=True), gr.update(interactive=True)), outputs=[start, reset])
        # Unqueued callback remains available while the processing generator runs.
        stop.click(stop_fn, inputs=request_state, outputs=progress, queue=False)
        show.click(show_analytics_fn, inputs=results_state, outputs=[dataset, kpi, bar, gauges])
        reset.click(reset_fn, outputs=[files, dataset, kpi, bar, gauges, show, start, results_state, progress, sensor]).then(
            lambda: ('', '', ''), outputs=[run_directory, directory, request_state])
    return demo
