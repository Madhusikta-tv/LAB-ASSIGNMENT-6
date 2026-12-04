"""face_detection.py - Viola-Jones (Haar cascade) detection + Colab-friendly webcam capture."""
import base64, time
import numpy as np
import cv2
from utils import preprocess_face

CASCADE = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

try:
    from google.colab.output import eval_js
    from google.colab.patches import cv2_imshow
    from IPython.display import display, Javascript
    IN_COLAB = True
except ImportError:
    IN_COLAB = False

_JS = """
async function capture(n, intervalMs) {
  const div = document.createElement('div');
  const label = document.createElement('div');
  const video = document.createElement('video');
  video.style.width = '320px'; video.style.display = 'block';
  div.appendChild(label); div.appendChild(video); document.body.appendChild(div);
  const stream = await navigator.mediaDevices.getUserMedia({video: true});
  video.srcObject = stream; await video.play();
  google.colab.output.setIframeHeight(document.documentElement.scrollHeight, true);
  for (let s = 2; s > 0; s--) { label.innerText = 'Get ready... ' + s; await new Promise(r => setTimeout(r, 1000)); }
  const canvas = document.createElement('canvas');
  canvas.width = video.videoWidth; canvas.height = video.videoHeight;
  const out = [];
  for (let i = 0; i < n; i++) {
    label.innerText = 'Capturing ' + (i + 1) + '/' + n + ' - move your head slightly';
    canvas.getContext('2d').drawImage(video, 0, 0);
    out.push(canvas.toDataURL('image/jpeg', 0.92));
    await new Promise(r => setTimeout(r, intervalMs));
  }
  stream.getVideoTracks()[0].stop(); div.remove();
  return out;
}
"""

def capture_frames(n=1, interval=0.6):
    """Capture n BGR frames from the webcam. Colab: browser webcam; local: cv2.VideoCapture."""
    if IN_COLAB:
        display(Javascript(_JS))
        data = eval_js(f"capture({n}, {int(interval * 1000)})")
        frames = []
        for d in data:
            buf = np.frombuffer(base64.b64decode(d.split(",")[1]), np.uint8)
            frames.append(cv2.imdecode(buf, cv2.IMREAD_COLOR))
        return frames
    cap = cv2.VideoCapture(0); frames = []
    for _ in range(n):
        ok, f = cap.read()
        if ok: frames.append(f)
        time.sleep(interval)
    cap.release()
    return frames

def detect_faces(frame):
    """Return list of (x, y, w, h) face boxes found in a BGR frame."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    boxes = CASCADE.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(60, 60))
    return [tuple(int(v) for v in b) for b in boxes]

def crop_face(frame, box):
    """Crop a face box, convert to grayscale, resize to 112x92, normalise -> (112,92,1)."""
    x, y, w, h = box
    gray = cv2.cvtColor(frame[y:y + h, x:x + w], cv2.COLOR_BGR2GRAY)
    return preprocess_face(gray)

def detect_and_crop(frame):
    """Largest face only. Returns (face_array or None, box or None, number_of_faces)."""
    boxes = detect_faces(frame)
    if not boxes:
        return None, None, 0
    box = max(boxes, key=lambda b: b[2] * b[3])
    return crop_face(frame, box), box, len(boxes)

def draw_box(frame, box, text="", color=(0, 255, 0)):
    x, y, w, h = box
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
    if text:
        cv2.putText(frame, text, (x, max(y - 8, 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    return frame

def show(frame):
    if IN_COLAB: cv2_imshow(frame)
    else: cv2.imshow("frame", frame); cv2.waitKey(1)

def demo_detection():
    """Task 6 demo: capture one frame, draw bounding boxes, show cropped face."""
    frame = capture_frames(1)[0]
    boxes = detect_faces(frame)
    for b in boxes: draw_box(frame, b, "face")
    show(frame)
    print(f"{len(boxes)} face(s) detected" if boxes else "No face detected")
    face, _, _ = detect_and_crop(frame)
    if face is not None: show((face.squeeze() * 255).astype("uint8"))
