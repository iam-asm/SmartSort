from collections import deque
from statistics import median
from time import sleep
from gpiozero import DistanceSensor

HAND_CM = 1.5      # this much closer than the platform = a hand
sensor = DistanceSensor(echo=24, trigger=23, max_distance=1, queue_len=5)


def read_cm():
    sleep(0.1)
    return sensor.distance * 100


print('Keep the platform empty and your hands away...')
sleep(2)
base = median(read_cm() for _ in range(20))
print(f'Empty platform = {base:.1f} cm. Now place an item.')

hand = False
clear = deque(maxlen=10)       # the last 10 checks, about 1 second
try:
    while True:
        cm = read_cm()
        if not hand and cm < base - HAND_CM:
            hand = True
            clear.clear()
            print(f'Hand seen ({cm:.1f} cm)')
        elif hand:
            clear.append(abs(cm - base) < 1)
            if len(clear) == 10 and all(clear):
                hand = False
                print('Hand gone -> TAKE PHOTO NOW\n')
except KeyboardInterrupt:
    print('\nStopped.')
finally:
    sensor.close()