from statistics import median
from time import sleep
import serial
from serial.tools import list_ports


def read_level():
    """Middle value of 20 readings from the Uno."""
    uno.reset_input_buffer()
    uno.readline()                         # skip a half-finished line
    values = []
    for _ in range(100):
        line = uno.readline().decode(errors='ignore').strip()
        if line.isdigit():
            values.append(int(line))
        if len(values) == 20:
            return median(values)
    raise SystemExit('No numbers from the Uno. Is the sketch uploaded?')


ports = [p.device for p in list_ports.comports() if 'USB' in p.device or 'ACM' in p.device]
if not ports:
    raise SystemExit('Uno not found. Is its USB cable plugged into the Pi?')
uno = serial.Serial(ports[0], 115200, timeout=1)
sleep(2)                                   # the Uno restarts when we connect

input('Nothing on the two metal strips, then press Enter: ')
empty = read_level()
print(f'  EMPTY raw {empty:.0f}\n')
if empty < 100:
    raise SystemExit('Empty value is too low. Check the orange wire, and that the strips are dry.')
while True:
    name = input('Item touching both strips, type its name, press Enter (q = quit): ').strip()
    if name.lower() == 'q':
        break
    sleep(1)
    raw = read_level()
    level = max(0, min(100, (empty - raw) / empty * 100))
    print(f'  RESULT  {name:15s} raw {raw:4.0f}   level {level:3.0f}%\n')
uno.close()