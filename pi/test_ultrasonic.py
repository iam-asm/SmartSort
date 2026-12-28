from time import sleep
from gpiozero import DistanceSensor

MAX_CM = 100
sensor = DistanceSensor(echo=24, trigger=23, max_distance=MAX_CM / 100, queue_len=5)

print('Move your hand in front of the sensor. Ctrl+C to stop.')
try:
    while True:
        cm = sensor.distance * 100
        print('nothing in range' if cm >= MAX_CM - 1 else f'{cm:5.1f} cm')
        sleep(0.5)
except KeyboardInterrupt:
    print('\nStopped.')
finally:
    sensor.close()