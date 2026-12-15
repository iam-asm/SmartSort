"""Collect labelled photos on the Pi for the SmartSort dataset.
Run ON THE PI:  python pi/collect_photos.py
Choose a bin number, press Enter for each photo, 'c' to change class, 'q' to quit."""
from datetime import datetime
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / 'captures' / 'dataset'
labels = (ROOT / 'model' / 'labels.txt').read_text().splitlines()   # same names as the model
CLASSES = {str(i + 1): name for i, name in enumerate(labels)}       # '1' -> '1_Metal', ...


def choose_class():
    print()
    for key, name in CLASSES.items():
        count = len(list((DATASET / name).glob('*.jpg')))
        print(f'  {key}  {name:15s} {count} photos')
    while True:
        key = input('Which bin are you photographing (1-8)? ').strip()
        if key in CLASSES:
            return CLASSES[key]
        print('  Type a number from 1 to 8.')


cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
if not cap.isOpened():
    raise SystemExit('Webcam not found. Is it plugged into the Pi?')

cls = choose_class()
while True:
    cmd = input(f'[{cls}]  Enter = photo, c = change class, q = quit: ').strip().lower()
    if cmd == 'q':
        break
    if cmd == 'c':
        cls = choose_class()
        continue

    for _ in range(5):          # throw away old frames so the photo shows the item as it is now
        cap.grab()
    ok, frame = cap.read()
    if not ok:
        print('  No picture from the webcam, try again.')
        continue

    folder = DATASET / cls
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f'{datetime.now():%Y%m%d_%H%M%S_%f}.jpg'
    cv2.imwrite(str(path), frame)
    print(f'  Saved {path.name}  ({len(list(folder.glob("*.jpg")))} photos in {cls})')

cap.release()
print('Done. Run pushpics to send the photos to GitHub.')