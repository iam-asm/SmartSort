"""Pi check: capture from the USB webcam, classify, time the model.
Run this ON THE RASPBERRY PI, not on the laptop."""
import time
from pathlib import Path

import cv2
import numpy as np
from ai_edge_litert.interpreter import Interpreter

ROOT = Path(__file__).resolve().parent.parent
labels = (ROOT / 'model' / 'labels.txt').read_text().splitlines()
interp = Interpreter(model_path=str(ROOT / 'model' / 'smartsort_v0_quant.tflite'), num_threads=4)
interp.allocate_tensors()
inp = interp.get_input_details()[0]
out = interp.get_output_details()[0]

# 1. Take one photo from the webcam
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
for _ in range(10):          # skip the first frames while exposure settles
    cap.read()
ok, frame = cap.read()
cap.release()
if not ok:
    raise SystemExit('No picture from the webcam. Is it plugged into the Pi?')
from datetime import datetime
CAPTURES = ROOT / 'captures'
CAPTURES.mkdir(exist_ok=True)                                     # creates the folder if it's missing
photo = CAPTURES / f'pi_{datetime.now():%Y%m%d_%H%M%S}.jpg'       # e.g. pi_20261214_051500.jpg
cv2.imwrite(str(photo), frame)

# 2. Prepare it the same way as in training: centre square, RGB, 224x224
h, w = frame.shape[:2]
s = min(h, w)
crop = frame[(h - s) // 2:(h + s) // 2, (w - s) // 2:(w + s) // 2]
img = cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB), (224, 224)).astype(np.float32)[None]

# 3. Run the model 20 times and time it
times = []
for _ in range(20):
    t = time.perf_counter()
    interp.set_tensor(inp['index'], img)
    interp.invoke()
    times.append(time.perf_counter() - t)
probs = interp.get_tensor(out['index'])[0]

print(f'Photo size: {w}x{h}')
print(f'Prediction: {labels[int(probs.argmax())]}  {probs.max():.0%}')
print(f'Inference time: {np.median(times) * 1000:.0f} ms per image (target: under 500 ms)')
print(f'Photo saved as {photo.relative_to(ROOT)}')