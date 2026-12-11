# Fire and Smoke Detection - Gradio app (YOLO26n)
# Run:  pip install -r requirements.txt   then   python app.py
import os
import shutil
import subprocess
import tempfile
from collections import deque
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from ultralytics import YOLO

try:
    import spaces

    def gpu(fn):
        return spaces.GPU(duration=120)(fn)
except ImportError:
    def gpu(fn):
        return fn

ROOT = Path(__file__).resolve().parent
MODEL = YOLO(str(ROOT / "models" / "best.pt"))
NAMES = {int(k): str(v) for k, v in MODEL.names.items()}
HAZARDS = [NAMES[k] for k in sorted(NAMES)]
MAX_PROCESSED_FRAMES = 900
PLOT_COLORS = {"fire": "tab:red", "smoke": "tab:gray"}


def frame_scores(result):
    """Highest confidence per class in one frame."""
    scores = {n: 0.0 for n in HAZARDS}
    for box in result.boxes:
        name = NAMES[int(box.cls)]
        scores[name] = max(scores[name], float(box.conf))
    return scores


@gpu
def detect_image(image, conf, alert_conf):
    """Image detection: boxes + confidence, a table and an alert message."""
    cols = ["Class", "Confidence", "Box (x1, y1, x2, y2)"]
    if image is None:
        return None, pd.DataFrame(columns=cols), "Upload an image first."
    result = MODEL.predict(image, conf=float(conf), imgsz=640, verbose=False)[0]
    annotated = cv2.cvtColor(result.plot(), cv2.COLOR_BGR2RGB)
    rows = []
    for box in result.boxes:
        x1, y1, x2, y2 = [round(float(v)) for v in box.xyxy[0]]
        rows.append({
            "Class": NAMES[int(box.cls)],
            "Confidence": round(float(box.conf), 3),
            "Box (x1, y1, x2, y2)": f"{x1}, {y1}, {x2}, {y2}"
        })
    scores = frame_scores(result)
    hits = [n for n in HAZARDS if scores[n] >= alert_conf]
    if hits:
        msg = "## 🚨 ALERT: " + " and ".join(n.upper() for n in hits) + " detected"
    else:
        msg = "## ✅ No fire or smoke detected"
    return annotated, pd.DataFrame(rows, columns=cols), msg


def alert_spans(flags, times):
    """Turn a list of True/False alert flags into (start s, end s, frames) segments."""
    spans, start = [], None
    for i, f in enumerate(flags):
        if f and start is None:
            start = i
        if not f and start is not None:
            spans.append((start, i - 1))
            start = None
    if start is not None:
        spans.append((start, len(flags) - 1))
    return [(times[a], times[b], b - a + 1) for a, b in spans]


@gpu
def detect_video(video_path, conf, alert_conf, window, min_hits, stride, progress=gr.Progress()):
    """Video detection with the alert rule: at least min_hits detections in the last window frames."""
    event_cols = ["Class", "Alert start (s)", "Alert end (s)", "Frames in alert"]
    if not video_path:
        return None, "Upload a video first.", pd.DataFrame(columns=event_cols), None
    window = max(1, int(window))
    min_hits = min(max(1, int(min_hits)), window)
    stride = max(1, int(stride))

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    tmp = tempfile.mkdtemp()
    raw_path = os.path.join(tmp, "raw.mp4")
    writer = None
    recent = {n: deque(maxlen=window) for n in HAZARDS}
    times = []
    score_log = {n: [] for n in HAZARDS}
    alert_log = {n: [] for n in HAZARDS}
    idx = processed = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % stride == 0:
            result = MODEL.predict(frame, conf=float(conf), imgsz=640, verbose=False)[0]
            annotated = result.plot()
            height, width = annotated.shape[:2]
            if writer is None:
                writer = cv2.VideoWriter(raw_path, cv2.VideoWriter_fourcc(*"mp4v"), max(1.0, fps / stride), (width, height))
            scores = frame_scores(result)
            active = []
            for n in HAZARDS:
                recent[n].append(scores[n] >= alert_conf)
                is_alert = sum(recent[n]) >= min_hits
                score_log[n].append(scores[n])
                alert_log[n].append(is_alert)
                if is_alert:
                    active.append(n.upper())
            if active:
                cv2.rectangle(annotated, (0, 0), (width, 46), (0, 0, 255), -1)
                cv2.putText(annotated, "ALERT: " + " + ".join(active), (12, 32),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
            writer.write(annotated)
            times.append(idx / fps)
            processed += 1
            if processed >= MAX_PROCESSED_FRAMES:
                break
            if total:
                try:
                    progress(min(idx / total, 1.0), desc="Detecting")
                except Exception:
                    pass
        idx += 1
    cap.release()
    if writer is not None:
        writer.release()
    if processed == 0:
        return None, "Could not read any frames from this video.", pd.DataFrame(columns=event_cols), None

    final_path = raw_path
    if shutil.which("ffmpeg"):
        out_path = os.path.join(tmp, "out.mp4")
        run = subprocess.run(
            ["ffmpeg", "-y", "-i", raw_path, "-vcodec", "libx264", "-pix_fmt", "yuv420p", out_path],
            capture_output=True
        )
        if run.returncode == 0:
            final_path = out_path

    events = []
    for n in HAZARDS:
        for start, end, count in alert_spans(alert_log[n], times):
            events.append({
                "Class": n,
                "Alert start (s)": round(start, 2),
                "Alert end (s)": round(end, 2),
                "Frames in alert": count
            })
    events_df = pd.DataFrame(events, columns=event_cols)

    rule = (f"Rule: alert when a class is detected (confidence >= {alert_conf}) in at least "
            f"{min_hits} of the last {window} processed frames.")
    if events:
        first = min(events, key=lambda e: e["Alert start (s)"])
        classes = sorted({e["Class"].upper() for e in events})
        head = f"## 🚨 ALERT: {' and '.join(classes)} (first alert at {first['Alert start (s)']} s)"
    else:
        head = "## ✅ No alert raised"
    summary = f"{head}\n\nProcessed {processed} frames (every {stride}th frame). {rule}"

    t = np.array(times)
    fig = Figure(figsize=(8, 3.2))
    ax = fig.subplots()
    for n in HAZARDS:
        color = PLOT_COLORS.get(n.lower(), None)
        ax.plot(t, score_log[n], label=f"{n} confidence", color=color)
        arr = np.array(alert_log[n])
        if arr.any():
            ax.fill_between(t, 0, 1, where=arr, alpha=0.2, color=color, label=f"{n} alert")
    ax.axhline(alert_conf, ls="--", color="k", lw=1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("max confidence")
    ax.set_title("Detections over time")
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    return final_path, summary, events_df, fig


IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
IMG_EXAMPLES = [[str(p)] for p in sorted((ROOT / "examples").iterdir()) if p.suffix.lower() in IMG_EXTS] if (ROOT / "examples").exists() else []
VID_EXAMPLES = [[str(p)] for p in sorted((ROOT / "examples").glob("*.mp4"))] if (ROOT / "examples").exists() else []

with gr.Blocks(title="Fire and Smoke Detection") as demo:
    gr.Markdown("# 🔥 Fire and Smoke Detection (YOLO26n)\n"
                "Upload an image or a video. An alert is raised when fire or smoke is detected consistently.")
    with gr.Tab("Image"):
        with gr.Row():
            with gr.Column():
                img_in = gr.Image(type="pil", label="Upload an image")
                conf_i = gr.Slider(0.05, 0.9, value=0.25, step=0.05, label="Detection confidence threshold")
                alert_i = gr.Slider(0.05, 0.9, value=0.35, step=0.05, label="Alert confidence threshold")
                btn_i = gr.Button("Detect", variant="primary")
            with gr.Column():
                img_out = gr.Image(label="Detections")
                msg_i = gr.Markdown()
                table_i = gr.Dataframe(label="Detections")
        btn_i.click(detect_image, [img_in, conf_i, alert_i], [img_out, table_i, msg_i])
        if IMG_EXAMPLES:
            gr.Examples(examples=IMG_EXAMPLES, inputs=[img_in], cache_examples=False)
    with gr.Tab("Video"):
        with gr.Row():
            with gr.Column():
                vid_in = gr.Video(label="Upload a video")
                conf_v = gr.Slider(0.05, 0.9, value=0.25, step=0.05, label="Detection confidence threshold")
                alert_v = gr.Slider(0.05, 0.9, value=0.35, step=0.05, label="Alert confidence threshold")
                win_v = gr.Slider(2, 30, value=10, step=1, label="Alert window (last N processed frames)")
                hits_v = gr.Slider(1, 30, value=5, step=1, label="Detections needed inside the window")
                stride_v = gr.Slider(1, 10, value=3, step=1, label="Process every n-th frame")
                btn_v = gr.Button("Process video", variant="primary")
            with gr.Column():
                vid_out = gr.Video(label="Video with detections")
                msg_v = gr.Markdown()
                events_v = gr.Dataframe(label="Alert events")
                plot_v = gr.Plot(label="Detections over time")
        btn_v.click(detect_video, [vid_in, conf_v, alert_v, win_v, hits_v, stride_v],
                    [vid_out, msg_v, events_v, plot_v])
        if VID_EXAMPLES:
            gr.Examples(examples=VID_EXAMPLES, inputs=[vid_in], cache_examples=False)

if __name__ == "__main__":
    demo.launch()
