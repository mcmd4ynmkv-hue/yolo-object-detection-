import gradio as gr
import cv2
import numpy as np
from ultralytics import YOLO
from PIL import Image
import tempfile
import os

model = YOLO("yolov8m.pt")
np.random.seed(42)
COLORS = np.random.randint(0, 255, size=(80, 3), dtype=np.uint8)


def detect_webcam(frame, confidence):
    if frame is None:
        return None, "No webcam frame received."
    img_array = np.array(frame)
    img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
    results = model.predict(img_bgr, conf=confidence / 100, verbose=False)
    detections = []
    for result in results:
        for box in result.boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            label = model.names[cls_id]
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            color = COLORS[cls_id % 80].tolist()
            cv2.rectangle(img_bgr, (x1, y1), (x2, y2), color, 3)
            text = f"{label.upper()} {conf:.0%}"
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
            cv2.rectangle(img_bgr, (x1, y1 - th - 14), (x1 + tw + 8, y1), color, -1)
            cv2.putText(img_bgr, text, (x1 + 4, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
            detections.append(f"- {label.upper()}  =>  {conf:.1%} confidence")
    output_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    output_pil = Image.fromarray(output_rgb)
    if detections:
        summary = f"DETECTED {len(detections)} OBJECT(S):\n\n" + "\n".join(detections)
    else:
        summary = "No objects detected yet. Place object in front of camera."
    return output_pil, summary


def detect_image(image, confidence):
    if image is None:
        return None, "No image uploaded."
    img_array = np.array(image)
    img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
    results = model.predict(img_bgr, conf=confidence / 100, verbose=False)
    detections = []
    for result in results:
        for box in result.boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            label = model.names[cls_id]
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            color = COLORS[cls_id % 80].tolist()
            cv2.rectangle(img_bgr, (x1, y1), (x2, y2), color, 3)
            text = f"{label.upper()} {conf:.0%}"
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
            cv2.rectangle(img_bgr, (x1, y1 - th - 14), (x1 + tw + 8, y1), color, -1)
            cv2.putText(img_bgr, text, (x1 + 4, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
            detections.append(f"- {label.upper()}  =>  {conf:.1%} confidence")
    output_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    output_pil = Image.fromarray(output_rgb)
    if detections:
        summary = f"DETECTED {len(detections)} OBJECT(S):\n\n" + "\n".join(detections)
    else:
        summary = "No objects detected. Try lowering the confidence threshold."
    return output_pil, summary


def detect_video(video_path, confidence):
    if video_path is None:
        return None, "No video uploaded."
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    tmp = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
    out_path = tmp.name
    tmp.close()
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(out_path, fourcc, fps, (width, height))
    all_labels = set()
    frame_count = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frame_count += 1
        results = model.predict(frame, conf=confidence / 100, verbose=False)
        annotated = results[0].plot()
        writer.write(annotated)
        for result in results:
            for box in result.boxes:
                all_labels.add(model.names[int(box.cls[0])])
    cap.release()
    writer.release()
    summary = f"Processed {frame_count} frames. Objects: {', '.join(sorted(all_labels)) if all_labels else 'none'}"
    return out_path, summary


css = """
body { font-family: 'Inter', sans-serif; }
#title { text-align: center; padding: 1.5rem 0 0.5rem; }
#title h1 { font-size: 2rem; font-weight: 800; color: #1a1a2e; margin: 0; }
#title p { color: #555; margin: 6px 0 0; font-size: 1rem; }
.metric-box { background: #f0f4ff; border-radius: 12px; padding: 14px 20px; text-align: center; }
.metric-box .num { font-size: 1.7rem; font-weight: 700; color: #3b4cca; }
.metric-box .lbl { font-size: 0.78rem; color: #888; margin-top: 2px; }
footer { display: none !important; }
"""

with gr.Blocks(css=css, title="YOLOv8 Live Object Detection") as demo:

    gr.HTML("""
    <div id="title">
        <h1>YOLOv8 Live Object Detection</h1>
        <p>Real-time detection using your webcam — powered by YOLOv8 Medium</p>
    </div>
    """)

    gr.HTML("""
    <div style="display:flex;gap:12px;justify-content:center;margin:1rem 0 1.5rem;flex-wrap:wrap;">
        <div class="metric-box"><div class="num">80+</div><div class="lbl">Object Classes</div></div>
        <div class="metric-box"><div class="num">~90%</div><div class="lbl">Accuracy</div></div>
        <div class="metric-box"><div class="num">YOLOv8m</div><div class="lbl">Model</div></div>
        <div class="metric-box"><div class="num">Live</div><div class="lbl">Webcam</div></div>
    </div>
    """)

    with gr.Tabs():

        with gr.Tab("Live Webcam"):
            gr.Markdown("### Point your MacBook camera at any object for instant detection!")
            gr.Markdown("Tips: Good lighting = better accuracy. Hold object steady.")
            with gr.Row():
                with gr.Column():
                    webcam_input = gr.Image(
                        sources=["webcam"],
                        streaming=True,
                        type="pil",
                        label="Live Webcam Feed",
                        
                    )
                    webcam_conf = gr.Slider(
                        minimum=10, maximum=90, value=35, step=5,
                        label="Confidence Threshold"
                    )
                with gr.Column():
                    webcam_output = gr.Image(type="pil", label="Detection Result")
                    webcam_text = gr.Textbox(
                        label="Object Names and Accuracy",
                        lines=12,
                        placeholder="Results will appear here..."
                    )
            webcam_input.stream(
                fn=detect_webcam,
                inputs=[webcam_input, webcam_conf],
                outputs=[webcam_output, webcam_text]
            )

        with gr.Tab("Image Detection"):
            with gr.Row():
                with gr.Column():
                    img_input = gr.Image(type="pil", label="Upload Image")
                    img_conf = gr.Slider(10, 90, value=40, step=5, label="Confidence Threshold")
                    img_btn = gr.Button("Detect Objects", variant="primary")
                with gr.Column():
                    img_output = gr.Image(type="pil", label="Detection Result")
                    img_text = gr.Textbox(label="Detected Objects", lines=10)
            img_btn.click(fn=detect_image, inputs=[img_input, img_conf], outputs=[img_output, img_text])

        with gr.Tab("Video Detection"):
            with gr.Row():
                with gr.Column():
                    vid_input = gr.Video(label="Upload Video")
                    vid_conf = gr.Slider(10, 90, value=40, step=5, label="Confidence Threshold")
                    vid_btn = gr.Button("Detect in Video", variant="primary")
                with gr.Column():
                    vid_output = gr.Video(label="Detection Result")
                    vid_text = gr.Textbox(label="Summary", lines=4)
            vid_btn.click(fn=detect_video, inputs=[vid_input, vid_conf], outputs=[vid_output, vid_text])

        with gr.Tab("About"):
            gr.Markdown("""
## About This Project
Real-time Object Detection built using YOLOv8 Medium by Ultralytics.

### Model Info
| Property | Value |
|----------|-------|
| Model | YOLOv8 Medium |
| mAP50 | 79% |
| Classes | 80 COCO classes |

### Tips for Best Accuracy
- Use good lighting
- Hold object steady in frame
- Lower confidence if not detecting

Built as Internship Project — CNN YOLO Object Detection System.
            """)


if __name__ == "__main__":
    demo.launch()
