"""Bidirectional Python <-> C direct AOT linking example.

Build & run:
    python3 -m compylation run examples/02_c_signal_interop/signal_app.py examples/02_c_signal_interop/dsp_kernels.c
"""

from compylation.ffi import export_c, extern_c


# Link directly against libm's C `sin` and `cos` symbols!
@extern_c("sin")
def c_sin(x: float) -> float: ...


@extern_c("cos")
def c_cos(x: float) -> float: ...


# Link directly against custom C kernels in `dsp_kernels.c`
# `list[float]` unwraps zero-copy to `double*` across the C ABI boundary!
@extern_c
def c_moving_average(src: list[float], dst: list[float], n: int, window: int) -> None: ...


@extern_c
def c_transform_with_py_callback(buf: list[float], n: int) -> float: ...


@export_c
def py_soft_clip(x: float) -> float:
    """Compiled Python function exported with C ABI so `dsp_kernels.c` calls it directly."""
    if x > 0.8:
        return 0.8 + (x - 0.8) * 0.25
    if x < -0.8:
        return -0.8 + (x + 0.8) * 0.25
    return x


def main() -> int:
    n = 16
    signal = [0.0] * n
    smoothed = [0.0] * n

    for i in range(n):
        t = i * 0.4
        signal[i] = c_sin(t) + 0.35 * c_cos(3.0 * t)

    c_moving_average(signal, smoothed, n, 3)
    energy = c_transform_with_py_callback(smoothed, n)

    print(f"Samples processed: {n}")
    print(f"First 4 raw     : {signal[0]:.3f}, {signal[1]:.3f}, {signal[2]:.3f}, {signal[3]:.3f}")
    print(f"First 4 filtered: {smoothed[0]:.3f}, {smoothed[1]:.3f}, {smoothed[2]:.3f}, {smoothed[3]:.3f}")
    print(f"Post-clip energy: {energy:.4f}")
    return 0
