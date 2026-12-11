#include <stdint.h>

/* Implemented in Python (`signal_app.py`) and exported via `@export_c`! */
extern double py_soft_clip(double x);

void c_moving_average(const double *src, double *dst, int64_t n, int64_t window) {
    for (int64_t i = 0; i < n; i++) {
        double sum = 0.0;
        int64_t count = 0;
        for (int64_t w = 0; w < window; w++) {
            int64_t idx = i - w;
            if (idx >= 0) {
                sum += src[idx];
                count++;
            }
        }
        dst[i] = count > 0 ? (sum / (double)count) : 0.0;
    }
}

double c_transform_with_py_callback(double *buf, int64_t n) {
    double energy = 0.0;
    for (int64_t i = 0; i < n; i++) {
        double clipped = py_soft_clip(buf[i]);
        buf[i] = clipped;
        energy += clipped * clipped;
    }
    return energy;
}
