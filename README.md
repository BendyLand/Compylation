# Compylation

**C**ompiled **O**utput for **M**ulti-language **P**ython-**L**inked **A**head-of-Time **I**ntegration and **O**ptimization **N**exus

Compylation is an ahead-of-time (AOT) **Python 3.12 bytecode to LLVM 18 IR transpiler** and native compiler driver. It operates strictly on CPython bytecode (`types.CodeType` / `.pyc` files—zero `ast` parsing), lifts stack-machine opcodes into a typed Static Single Assignment (SSA) intermediate representation, performs whole-program type inference, and links directly with C files via `clang` into ~23 KB standalone native binaries with **no `libpython` dependency**.

---

## Quickstart

Requirements: **Python 3.12** and **Clang/LLVM 18** (`clang`, `opt`). Zero third-party Python packages are required.

```bash
# 1. Compile and run a standalone Python compute benchmark natively (-O3)
python3 -m compylation run -O3 examples/01_mandelbrot.py

# 2. Link Python directly with custom C kernels (bidirectional Python <-> C calls!)
python3 -m compylation build \
  examples/02_c_signal_interop/signal_app.py \
  examples/02_c_signal_interop/dsp_kernels.c \
  -O2 -o signal_app
./signal_app

# 3. Compile Python functions as a native library (--no-main) hosted by a C main()
python3 -m compylation run --no-main \
  examples/03_c_host_library/algo.py \
  examples/03_c_host_library/main.c

# 4. Inspect every stage: CPython bytecode -> SSA CIR -> Unoptimized & Optimized LLVM IR
python3 -m compylation inspect examples/01_mandelbrot.py --stage cir
python3 -m compylation emit-ir examples/01_mandelbrot.py --opt -O2
```

Compylation can also compile raw `.pyc` files directly even when the original `.py` source does not exist:

```bash
python3 -m py_compile examples/01_mandelbrot.py
python3 -m compylation build examples/__pycache__/01_mandelbrot.cpython-312.pyc -O3 -o mandelbrot
```

---

## Direct C Interop (`@extern_c` & `@export_c`)

Compylation makes Python and C share a native System V C ABI without wrappers or marshaling copies:

- **`@extern_c` / `@extern_c("c_symbol")`**: Declares an external C function (from a `.c` file passed on the CLI or system libraries like `libm`).
  - `int` $\leftrightarrow$ `int64_t` (`i64`)
  - `float` $\leftrightarrow$ `double` (`double`)
  - `bool` $\leftrightarrow$ `bool` (`i1`)
  - `str` $\leftrightarrow$ `const char *` (`ptr`)
  - `list[int]` / `list[float]` / `list[str]` $\leftrightarrow$ **zero-copy** `int64_t *` / `double *` / `const char **` (`CompList.data` contiguous buffer!)
- **`@export_c` / `@export_c("c_symbol")`**: Exports a compiled Python function under an unmangled C symbol so linked `.c` files can call it directly via `extern`.

```python
from compylation.ffi import extern_c, export_c

@extern_c("cos")
def c_cos(x: float) -> float: ...

@extern_c
def c_moving_average(src: list[float], dst: list[float], n: int, window: int) -> None: ...

@export_c
def py_soft_clip(x: float) -> float:
    return 0.8 if x > 0.8 else (-0.8 if x < -0.8 else x)
```

---

## Supported Python 3.12 Bytecode Features (v0)

- **Whole-Program Type Inference**: Type annotations are optional on internal functions—parameter, local variable, list element, and return types are inferred interprocedurally across call sites.
- **Python-Faithful Arithmetic & Promotion**: `int` (`i64`), `float` (`double`), `bool` (`i1`), automatic numeric tower promotion (`bool -> int -> float`), true division (`/`), floor division (`//` rounding toward $-\infty$ for negatives), Python modulo (`%` matching divisor sign), exponentiation (`**`), bitwise ops (`<<`, `>>`, `&`, `|`, `^`, `~`).
- **Control Flow & Operand-Stack SSA Phis**: `if`/`elif`/`else`, `while`, `for ... in range(start, stop, step)` (positive & negative steps), `for x in my_list:`, `break`, `continue`, ternary `a if c else b`, short-circuit value expressions (`a or b`, `a and b`), chained comparisons (`0 <= x < y <= 20`), recursion.
- **Lists & PEP 709 Inlined List Comprehensions**: `[x * x for x in range(n) if cond]`, `[0.0] * n`, `xs + ys`, `xs[i]`, negative indexing `xs[-1]`, `xs[i] = v`, `xs.append(v)`, `xs.pop()`, `x in xs`, `len(xs)`.
- **Strings & f-Strings**: String literals, `f"val={x:.2f} count={n:04d}"` (`FORMAT_VALUE` + `BUILD_STRING`), `+`, `*`, indexing `s[i]`, `sub in s`, lexicographical comparisons, `int(s)`, `float(s)`, `str(x)`, `ord(c)`, `chr(i)`, `print(...)`.

---

## Repository Structure

| Path | Description |
| :--- | :--- |
| `compylation/loader.py` | Loads `.py`/`.pyc` into `CodeType`; symbolically evaluates module-level bytecode |
| `compylation/cfg.py` | Splits CPython 3.12 bytecode into basic blocks & computes RPO control-flow graph |
| `compylation/lifter.py` | Abstract stack simulator lifting stack opcodes + block-merge `Phi`s into SSA CIR |
| `compylation/ir.py` | Compylation SSA Intermediate Representation (CIR) definitions & pretty-printer |
| `compylation/types.py` | Type lattice (`int`, `float`, `bool`, `str`, `list[T]`, `c_ptr`) & unification |
| `compylation/infer.py` | Interprocedural + intraprocedural fixed-point type inference over CIR |
| `compylation/codegen_llvm.py` | Textual LLVM 18 opaque-pointer IR code generator + C ABI wrappers |
| `compylation/runtime/` | Standalone `comp_rt.h` / `comp_rt.c` runtime (links only `libc` and `libm`) |
| `compylation/driver.py` | Pipeline orchestration, `opt` pass runner, and `clang` native linker |
| `compylation/cli.py` | CLI entry point (`build`, `run`, `emit-ir`, `inspect`) |
| `examples/` | Standalone Mandelbrot/Sieve, bidirectional Python/C DSP, and C-hosted Python lib |
| `tests/` | Differential parity tests against CPython 3.12 and `.pyc` / C-interop tests |

See [ARCHITECTURE.md](ARCHITECTURE.md) for a deep dive into the transpilation mechanics and the roadmap toward full native Python compilation.

---

## Running Tests

```bash
python3 -m unittest discover -v -s tests
```
