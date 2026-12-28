from time import sleep
import lgpio

TRIG, ECHO = 23, 24
NEAR_CM = 20            # closer than this = something is on the platform
edges = []


def on_edge(chip, gpio, level, ns):
    if level in (0, 1):
        edges.append((level, ns / 1000))


def measure():
    """Distance in cm, or None if nothing echoed back."""
    edges.clear()
    lgpio.gpio_write(h, TRIG, 1)
    sleep(0.00001)
    lgpio.gpio_write(h, TRIG, 0)
    sleep(0.1)
    rise, real = None, []
    for level, us in list(edges):
        if level == 1:
            rise = us
        elif rise is not None:
            if 110 < us - rise < 25000:
                real.append(us - rise)
            rise = None
    return max(real) * 0.0343 / 2 if real else None


def check(name):
    near = []
    for _ in range(20):
        cm = measure()
        if cm and cm < NEAR_CM:
            near.append(cm)
    where = f'{min(near):.1f} to {max(near):.1f} cm' if near else '-'
    print(f'  RESULT  {name:15s} seen {len(near):2d} of 20 times   {where}\n')


h = lgpio.gpiochip_open(0)
lgpio.gpio_claim_output(h, TRIG, 0)
lgpio.gpio_claim_alert(h, ECHO, lgpio.BOTH_EDGES)
cb = lgpio.callback(h, ECHO, lgpio.BOTH_EDGES, on_edge)
sleep(0.5)
try:
    input('Empty the platform, hands away, then press Enter: ')
    check('EMPTY')
    while True:
        name = input('Put an object on, type its name, press Enter (q = quit): ').strip()
        if name.lower() == 'q':
            break
        print('  Hands away...')
        sleep(2)
        check(name or 'object')
except KeyboardInterrupt:
    print()
finally:
    cb.cancel()
    lgpio.gpiochip_close(h)