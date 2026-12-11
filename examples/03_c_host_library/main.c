#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>

/* Functions transpiled from Python 3.12 bytecode (`algo.py`) to native LLVM IR */
extern int64_t py_gcd(int64_t a, int64_t b);
extern int64_t py_collatz_steps(int64_t n);
extern const char *py_banner(const char *tag, int64_t score);

int main(void) {
    int64_t g = py_gcd(1071, 462);
    int64_t c = py_collatz_steps(27);
    const char *msg = py_banner("AOT-Linked", g + c);

    printf("C host calling compiled Python functions:\n");
    printf("  py_gcd(1071, 462)     = %" PRId64 "\n", g);
    printf("  py_collatz_steps(27)  = %" PRId64 "\n", c);
    printf("  %s\n", msg);
    return 0;
}
