"""Standalone native compute showcase: Mandelbrot renderer + Sieve of Eratosthenes.

Notice that helper functions (`mandelbrot_escape`, `count_primes`) have NO type annotations—
Compylation infers all parameter, local, list, and return types directly from Python 3.12 bytecode.

Try comparing CPython vs native AOT execution:
    python3 examples/01_mandelbrot.py
    python3 -m compylation run -O3 examples/01_mandelbrot.py
"""

MAX_ITER = 200


def mandelbrot_escape(cr, ci, max_iter):
    zr = 0.0
    zi = 0.0
    i = 0
    while i < max_iter:
        zr2 = zr * zr
        zi2 = zi * zi
        if zr2 + zi2 > 4.0:
            return i
        zi = 2.0 * zr * zi + ci
        zr = zr2 - zi2 + cr
        i += 1
    return max_iter


def count_primes(limit):
    is_prime = [True] * (limit + 1)
    is_prime[0] = False
    is_prime[1] = False
    p = 2
    while p * p <= limit:
        if is_prime[p]:
            multiple = p * p
            while multiple <= limit:
                is_prime[multiple] = False
                multiple += p
        p += 1

    primes = [x for x in range(limit + 1) if is_prime[x]]
    return len(primes)


def main() -> int:
    palette = " .:-=+*#%@"
    plen = len(palette)
    width = 64
    height = 22
    checksum = 0

    for y in range(height):
        ci = -1.1 + (2.2 * y) / (height - 1)
        row = ""
        for x in range(width):
            cr = -2.0 + (3.0 * x) / (width - 1)
            esc = mandelbrot_escape(cr, ci, MAX_ITER)
            checksum += esc
            idx = ((esc * (plen - 1)) // MAX_ITER) if esc < MAX_ITER else (plen - 1)
            row = row + palette[idx]
        print(row)

    prime_cnt = count_primes(50000)
    print(f"Mandelbrot checksum = {checksum} | Primes <= 50000 = {prime_cnt}")
    return 0


if __name__ == "__main__":
    main()
