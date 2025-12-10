from flask import Flask, render_template, Response, request
import cv2
import numpy as np
from ultralytics import YOLO

app = Flask(__name__)

# Load YOLO model
model = YOLO("yolov8n.pt")

# -------------------------
# GLOBAL CAMERA
# -------------------------
global_cap = cv2.VideoCapture(0)
global_cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
global_cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# -------------------------
# FILTER FUNCTIONS
# -------------------------

def improved_sketchify(image):
    img = cv2.resize(image, (640, 480))

    img_color = cv2.bilateralFilter(img, 9, 75, 75)

    gray = cv2.cvtColor(img_color, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5,5), 0)

    edges = cv2.adaptiveThreshold(blur, 255,
                                  cv2.ADAPTIVE_THRESH_MEAN_C,
                                  cv2.THRESH_BINARY, 9, 9)

    edges_colored = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
    sketch = cv2.bitwise_and(img_color, edges_colored)

    lab = cv2.cvtColor(sketch, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.equalizeHist(l)
    sketch = cv2.cvtColor(cv2.merge((l,a,b)), cv2.COLOR_LAB2BGR)

    return sketch


def split_filter(image):
    h, w, _ = image.shape
    left = image[:, :w // 2]
    right = image[:, w // 2:]

    gray = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)
    gray = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    return np.concatenate((left, gray), axis=1)


def draw_neon_box(frame, x1, y1, x2, y2):
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,255), 15, cv2.LINE_AA)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,255), 10, cv2.LINE_AA)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (255,255,255), 2, cv2.LINE_AA)


# -------------------------
# VIDEO STREAMING GENERATORS
# -------------------------

def generate_frames(filter_mode):
    while True:
        success, frame = global_cap.read()
        if not success:
            continue

        frame = cv2.resize(frame, (640, 480))

        # Apply filters
        if filter_mode == "sketch":
            frame = improved_sketchify(frame)
        elif filter_mode == "split":
            frame = split_filter(frame)

        # YOLO detection (FAST version)
        for r in model.predict(frame, stream=True):
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cls = int(box.cls[0])
                label = model.names[cls]

                draw_neon_box(frame, x1, y1, x2, y2)
                cv2.putText(frame, label, (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                            (255,255,255), 2)

        _, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()

        yield (b"--frame\r\n"
               b"Content-Type: image/jpeg\r\n\r\n" +
               frame_bytes + b"\r\n")


def generate_sketch():
    while True:
        success, frame = global_cap.read()
        if not success:
            continue

        frame = cv2.resize(frame, (640, 480))
        sketch = improved_sketchify(frame)

        _, buffer = cv2.imencode('.jpg', sketch)

        yield (b"--frame\r\n"
               b"Content-Type: image/jpeg\r\n\r\n" +
               buffer.tobytes() + b"\r\n")

# -------------------------
# ROUTES
# -------------------------

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/about")
def about():
    return render_template("about.html")

@app.route("/contact")
def contact():
    return render_template("contact.html")
@app.route("/detect")
def detect():
    return render_template("detect.html")

@app.route("/video_feed")
def video_feed():
    filter_mode = request.args.get("filter", "normal")
    return Response(generate_frames(filter_mode),
                    mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/sketch_feed")
def sketch_feed():
    return Response(generate_sketch(),
                    mimetype="multipart/x-mixed-replace; boundary=frame")

# -------------------------
# RUN
# -------------------------
if __name__ == "__main__":
    app.run(debug=True, port=5080)
