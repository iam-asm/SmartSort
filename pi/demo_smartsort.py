"""SmartSort v0 demo: webcam + NodeMCU sensor stand-ins + decision rules + live dashboard.

Keys:  SPACE = sort the current item   M = switch CAMERA-only / FUSED   Q = quit
"""
import csv
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import serial
import serial.tools.list_ports

try:
    from ai_edge_litert.interpreter import Interpreter
except ImportError:
    import tensorflow as tf
    Interpreter = tf.lite.Interpreter

# ---------- settings ----------
ROOT = Path(__file__).resolve().parent.parent
MODEL = str(ROOT / 'model' / 'smartsort_v0_quant.tflite')
LABELS = str(ROOT / 'model' / 'labels.txt')
LOG = ROOT / 'docs' / 'demo_log.csv'

CAMERA = 0        # try 1 if your USB webcam isn't picked
PORT = None       # None = find the NodeMCU automatically, or e.g. 'COM5'
THRESHOLD = 0.6   # below this, the item goes to bin 8 Other
LEVEL_BIN = 8     # the bin that has the HC-SR04
FULL_AT = 80      # fill % that counts as FULL

BIN_NAMES = {1: 'Metal', 2: 'Plastic', 3: 'Paper', 4: 'Organic',
             5: 'Special care', 6: 'Glass', 7: 'Textile', 8: 'Other'}

# Rough weight range in grams for each class (index 0 = bin 1).
# Placeholders until the real load cell is calibrated.
WEIGHT_RANGE = {0: (5, 400), 1: (5, 150), 2: (2, 200), 3: (10, 600),
                4: (10, 250), 5: (100, 1000), 6: (30, 1000), 7: (0, 1000)}

# ---------- model ----------
labels = open(LABELS).read().splitlines()
interp = Interpreter(model_path=MODEL)
interp.allocate_tensors()
inp = interp.get_input_details()[0]
out = interp.get_output_details()[0]


def classify(frame):
    h, w = frame.shape[:2]
    s = min(h, w)
    y0, x0 = (h - s) // 2, (w - s) // 2
    img = cv2.cvtColor(frame[y0:y0 + s, x0:x0 + s], cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (224, 224)).astype(np.float32)
    interp.set_tensor(inp['index'], img[None])
    interp.invoke()
    return interp.get_tensor(out['index'])[0], (x0, y0, s)


# ---------- NodeMCU (runs in the background) ----------
sensors = {}


def find_port():
    for p in serial.tools.list_ports.comports():
        if any(k in (p.description or '') for k in ('CH340', 'CP210', 'USB-SERIAL', 'USB Serial')):
            return p.device
    return None


def read_sensors(port):
    try:
        with serial.Serial(port, 115200, timeout=1) as s:
            while True:
                line = s.readline().decode(errors='ignore').strip()
                if '=' not in line:
                    continue
                try:
                    sensors.update({k: float(v) for k, v in (p.split('=') for p in line.split(','))})
                    sensors['t'] = time.time()
                except ValueError:
                    pass
    except serial.SerialException as e:
        print('NodeMCU problem:', e)


def sensors_live():
    return time.time() - sensors.get('t', 0) < 2


# ---------- decision rules ----------
def decide(probs, mode):
    """Return (bin, confidence, reason)."""
    top = int(probs.argmax())
    if mode == 'CAMERA' or not sensors_live():
        conf = float(probs[top])
        if conf < THRESHOLD:
            return 8, conf, f'camera unsure ({labels[top]} {conf:.0%})'
        return top + 1, conf, f'camera: {labels[top]}'

    metal = sensors.get('metal', 0) >= 0.5
    weight = sensors.get('weight', -1)

    # Rule 1: inductive sensor fired
    if metal:
        if top == 4:   # camera sees special care (battery)
            return 5, float(probs[4]), 'inductive + camera: special care'
        return 1, 1.0, 'inductive sensor fired'

    # Rule 2: combine camera with sensors
    p = probs.copy()
    p[0] *= 0.1                          # inductive did NOT fire, so metal is unlikely
    if weight >= 0:
        for i, (lo, hi) in WEIGHT_RANGE.items():
            if not lo <= weight <= hi:
                p[i] *= 0.3              # weight doesn't fit this class
    p /= p.sum()
    top = int(p.argmax())
    conf = float(p[top])

    # Rule 3: still unsure -> Other
    if conf < THRESHOLD:
        return 8, conf, f'fused unsure ({labels[top]} {conf:.0%})'
    return top + 1, conf, f'fused: {labels[top]}'


# ---------- drawing ----------
def put(img, text, y, scale=0.55, colour=(230, 230, 230), thick=1, x=15):
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, colour, thick, cv2.LINE_AA)


def draw_panel(mode, cam_top, cam_conf, bin_no, conf, reason, counts, flash):
    panel = np.full((480, 340, 3), 30, np.uint8)
    put(panel, 'SmartSort v0', 30, 0.8, (255, 255, 255), 2)
    put(panel, f'Mode: {mode}  (M to switch)', 55)
    put(panel, f'Camera: {labels[cam_top]} {cam_conf:.0%}', 85)
    if sensors_live():
        put(panel, f"Metal sensor: {'ON' if sensors.get('metal', 0) >= 0.5 else 'off'}", 110)
        put(panel, f"Weight: {sensors.get('weight', 0):.0f} g (pot)", 130)
    else:
        put(panel, 'NodeMCU not connected', 110, colour=(0, 165, 255))
    colour = (0, 200, 0) if bin_no != 8 or conf >= THRESHOLD else (0, 165, 255)
    put(panel, f'BIN {bin_no}', 175, 1.2, colour, 3)
    put(panel, BIN_NAMES[bin_no], 205, 0.75, colour, 2)
    put(panel, reason[:40], 230, 0.45, (180, 180, 180))

    for b in range(1, 9):
        y = 262 + (b - 1) * 24
        line = f'{b} {BIN_NAMES[b]:<13}{counts[b]:>3}'
        put(panel, line, y, 0.5)
        if b == LEVEL_BIN:
            fill = sensors.get('fill', -1) if sensors_live() else -1
            if fill < 0:
                put(panel, 'no sensor', y, 0.45, (150, 150, 150), x=235)
            elif fill >= FULL_AT:
                put(panel, f'FULL {fill:.0f}%', y, 0.5, (0, 0, 255), 2, x=235)
            else:
                put(panel, f'{fill:.0f}% full', y, 0.5, x=235)
    if flash:
        put(panel, flash, 455, 0.55, (0, 255, 255), 2)
    else:
        put(panel, 'SPACE sort   M mode   Q quit', 470, 0.45, (150, 150, 150))
    return panel


def log_item(row):
    new = not LOG.exists()
    LOG.parent.mkdir(exist_ok=True)
    with open(LOG, 'a', newline='') as f:
        w = csv.writer(f)
        if new:
            w.writerow(['time', 'mode', 'camera_class', 'camera_conf', 'metal', 'weight_g',
                        'bin', 'bin_name', 'confidence', 'reason'])
        w.writerow(row)


# ---------- main ----------
port = PORT or find_port()
if port:
    print('NodeMCU on', port)
    threading.Thread(target=read_sensors, args=(port,), daemon=True).start()
else:
    print('No NodeMCU found: running camera-only')

cap = cv2.VideoCapture(CAMERA, cv2.CAP_DSHOW)
if not cap.isOpened():
    raise SystemExit(f'Camera {CAMERA} not found. Try CAMERA = 1.')

mode = 'FUSED'
recent = deque(maxlen=5)        # average the last 5 frames to stop flicker
counts = {b: 0 for b in range(1, 9)}
flash, flash_until, failures = '', 0, 0

while True:
    ok, frame = cap.read()
    if not ok:
        failures += 1
        if failures > 30:
            print('Camera stopped sending frames.')
            break
        continue
    failures = 0
    frame = cv2.resize(frame, (640, 480))

    probs, (x0, y0, s) = classify(frame)
    recent.append(probs)
    probs = np.mean(recent, axis=0)
    cam_top = int(probs.argmax())
    bin_no, conf, reason = decide(probs, mode)

    cv2.rectangle(frame, (x0, y0), (x0 + s, y0 + s), (255, 255, 255), 2)
    if time.time() > flash_until:
        flash = ''
    cv2.imshow('SmartSort v0', np.hstack([frame, draw_panel(mode, cam_top, float(probs[cam_top]),
                                                              bin_no, conf, reason, counts, flash)]))

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    if key == ord('m'):
        mode = 'CAMERA' if mode == 'FUSED' else 'FUSED'
    if key == ord(' '):
        counts[bin_no] += 1
        log_item([datetime.now().isoformat(timespec='seconds'), mode, labels[cam_top],
                  f'{probs[cam_top]:.3f}', int(sensors.get('metal', -1)),
                  int(sensors.get('weight', -1)), bin_no, BIN_NAMES[bin_no], f'{conf:.3f}', reason])
        flash, flash_until = f'Sorted to bin {bin_no}: {BIN_NAMES[bin_no]}', time.time() + 1.5

cap.release()
cv2.destroyAllWindows()
