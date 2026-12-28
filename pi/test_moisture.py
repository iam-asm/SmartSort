from time import sleep
import lgpio

MOISTURE = 25           # DO pin of the moisture board: 0 = wet, 1 = dry


def check(name):
    wet = 0
    for _ in range(20):
        wet += lgpio.gpio_read(h, MOISTURE) == 0
        sleep(0.05)
    answer = 'WET' if wet >= 15 else 'DRY' if wet <= 5 else 'NOT SURE'
    print(f'  RESULT  {name:15s} {answer:8s} wet {wet:2d} of 20 times\n')


h = lgpio.gpiochip_open(0)
lgpio.gpio_claim_input(h, MOISTURE, lgpio.SET_PULL_UP)
try:
    input('Nothing on the two metal strips, then press Enter: ')
    check('EMPTY')
    while True:
        name = input('Put an item across both strips, type its name, press Enter (q = quit): ').strip()
        if name.lower() == 'q':
            break
        sleep(1)
        check(name or 'item')
except KeyboardInterrupt:
    print()
finally:
    lgpio.gpiochip_close(h)