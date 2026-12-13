"""SmartSort v0: live webcam classifier (laptop demo, camera only)."""
import cv2
import numpy as np

try:
    from ai_edge_litert.interpreter import Interpreter
except ImportError:
    import tensorflow as tf
    Interpreter = tf.lite.Interpreter

from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent      # the SmartSort project folder
MODEL = str(ROOT / 'model' / 'smartsort_v0_quant.tflite')
LABELS = str(ROOT / 'model' / 'labels.txt')
THRESHOLD = 0.6          # below this confidence, the item goes to Other
CAMERA = 0               # 0 = built-in camera; try 1 for a USB webcam

BIN_NAMES = {1: 'Metal', 2: 'Plastic', 3: 'Paper & cardboard', 4: 'Organic',
             5: 'Special care', 6: 'Glass', 7: 'Textile', 8: 'Other'}

# Load the model
labels = open(LABELS).read().splitlines()
interp = Interpreter(model_path=MODEL)
interp.allocate_tensors()
inp = interp.get_input_details()[0]
out = interp.get_output_details()[0]


def classify(frame_bgr):
    """Return (probabilities, square crop) for one camera frame."""
    h, w = frame_bgr.shape[:2]
    s = min(h, w)
    y0, x0 = (h - s) // 2, (w - s) // 2
    crop = frame_bgr[y0:y0 + s, x0:x0 + s]                  # centre square
    img = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)             # OpenCV uses BGR, the model was trained on RGB
    img = cv2.resize(img, (224, 224)).astype(np.float32)    # pixels stay 0–255; the model rescales itself
    interp.set_tensor(inp['index'], img[None])
    interp.invoke()
    return interp.get_tensor(out['index'])[0], (x0, y0, s)


cap = cv2.VideoCapture(CAMERA, cv2.CAP_DSHOW)
if not cap.isOpened():
    raise SystemExit(f'Camera {CAMERA} not found. Try CAMERA = 1.')

failures = 0
while True:
    ok, frame = cap.read()
    if not ok:
        failures += 1
        if failures > 30:            # about a second of no pictures: give up
            print('Camera stopped sending frames.')
            break
        continue
    failures = 0
    probs, (x0, y0, s) = classify(frame)
    top = int(probs.argmax())
    conf = float(probs[top])
    bin_no = top + 1 if conf >= THRESHOLD else 8            # folder 1_Metal is index 0, so bin = index + 1

    # Draw the area the model looks at, and the result
    cv2.rectangle(frame, (x0, y0), (x0 + s, y0 + s), (255, 255, 255), 2)
    colour = (0, 200, 0) if conf >= THRESHOLD else (0, 165, 255)
    cv2.putText(frame, f'Bin {bin_no}: {BIN_NAMES[bin_no]}', (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, colour, 2)
    cv2.putText(frame, f'{labels[top]}  {conf:.0%}', (20, 75),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, colour, 2)
    for i, k in enumerate(probs.argsort()[::-1][1:3]):      # 2nd and 3rd guesses
        cv2.putText(frame, f'{labels[k]}  {probs[k]:.0%}', (20, 105 + 25 * i),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

    cv2.imshow('SmartSort v0 (press q to quit)', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()