from time import sleep
import lgpio

TRIG, ECHO = 23, 24
edges = []


def on_edge(chip, gpio, level, ns):
    if level in (0, 1):
        edges.append((level, ns / 1000))       # time in microseconds


def measure():
    """Return (distance in cm or None, every pulse length in microseconds)."""
    edges.clear()
    lgpio.gpio_write(h, TRIG, 1)
    sleep(0.00001)
    lgpio.gpio_write(h, TRIG, 0)
    sleep(0.08)                                # wait for the echo to finish
    pulses, rise = [], None
    for level, us in list(edges):
        if level == 1:
            rise = us
        elif rise is not None:
            pulses.append(us - rise)
            rise = None
    real = [p for p in pulses if 110 < p < 25000]     # about 2 cm to 4 m
    cm = max(real) * 0.0343 / 2 if real else None
    return cm, pulses


h = lgpio.gpiochip_open(0)
lgpio.gpio_claim_output(h, TRIG, 0)
lgpio.gpio_claim_alert(h, ECHO, lgpio.BOTH_EDGES)
cb = lgpio.callback(h, ECHO, lgpio.BOTH_EDGES, on_edge)
sleep(0.5)
print('Ctrl+C to stop.')
try:
    while True:
        cm, pulses = measure()
        text = f'{cm:6.1f} cm' if cm else '  no echo'
        print(text, '  pulses:', [round(p) for p in pulses], ' edges:', len(edges))
        sleep(0.4)
except KeyboardInterrupt:
    print('\nStopped.')
finally:
    cb.cancel()
    lgpio.gpiochip_close(h)