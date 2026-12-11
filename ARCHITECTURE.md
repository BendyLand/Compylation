# Compylation Architecture & Roadmap to Full Native Python

## 1. Why Transpile Python *Bytecode* Instead of AST?

Most experimental Python compilers parse Python source into an `ast.Module`. Starting from **CPython bytecode (`types.CodeType` / `.pyc`)** instead offers several structural advantages:

1. **Desugaring for Free**: By the time CPython 3.12 emits bytecode, syntactic sugar—chained comparisons (`0 <= x < n`), short-circuiting value expressions (`x = a or b`), PEP 709 inlined list comprehensions (`[x*x for x in range(n) if p(x)]`), f-strings (`FORMAT_VALUE` + `BUILD_STRING`), tuple swaps, and decorator application—has already been lowered into orthogonal control flow and stack operations (`COPY`, `SWAP`, `POP_JUMP_IF_*`).
2. **Source-Free `.pyc` Compilation**: Compylation can read a 16-byte PEP 552 `.pyc` header, unmarshal the `CodeType`, and compile directly to a native executable even without `.py` source files.
3. **Uniform Target for Optimization**: A stack-machine-to-SSA lifter is compact and compositional—every new bytecode instruction lowered benefits all higher-level Python syntax constructs that compile down to it.

---

## 2. Compilation Pipeline Overview

```mermaid
flowchart LR
    A[".py or .pyc"] --> B["Module Bytecode Loader\n(compylation/loader.py)"]
    B --> C["Bytecode CFG Builder\n(compylation/cfg.py)"]
    C --> D["Stack-to-SSA Lifter\n(compylation/lifter.py)"]
    D --> E["Whole-Program Type Inference\n(compylation/infer.py)"]
    E --> F["LLVM 18 IR Codegen\n(compylation/codegen_llvm.py)"]
    F --> G["Clang Driver + Linker\n(compylation/driver.py)"]
    H["comp_rt.c + User .c Files"] --> G
    G --> I["Standalone Native Binary\n(~23 KB, no libpython)"]
```

### Stage 1: Symbolic Module Bytecode Loader (`loader.py`)
Rather than falling back to Python's `ast` module for top-level declarations, `loader.py` symbolically executes the module's top-level bytecode stream:
- Captures global constants (`LOAD_CONST` $\rightarrow$ `STORE_NAME`).
- Reconstructs type annotations (`BUILD_TUPLE` + `MAKE_FUNCTION 0x04`), including generic container subscripts (`LOAD_NAME list; LOAD_NAME float; BINARY_SUBSCR` $\rightarrow$ `list[float]`).
- Evaluates FFI decorators (`@extern_c`, `@extern_c("sym")`, `@export_c`) using Python 3.12's `PUSH_NULL` / method-style `CALL` protocol.

### Stage 2: Reachable CFG Construction (`cfg.py`)
Splits each function's `dis.get_instructions(code)` stream at jump targets and terminators (`POP_JUMP_IF_*`, `FOR_ITER`, `JUMP_BACKWARD`, `RETURN_*`), wires predecessor/successor edges, and computes **Reverse Post-Order (RPO)**. Unreachable blocks (such as Python 3.12 `ExceptionTable`-only cleanup blocks when no exceptions are raised) are pruned automatically.

### Stage 3: Operand-Stack-to-SSA Lifting (`lifter.py`)
CPython is a stack machine; LLVM is a typed SSA register machine. `FunctionLifter` bridges the two via abstract stack interpretation over the RPO CFG:
- **Python 3.12 Call & Stack Protocol**: Faithfully models `LOAD_GLOBAL (arg & 1)` (`NULL + global`), `LOAD_ATTR (arg & 1)` (`method + self`), `FOR_ITER` / `END_FOR` (`+1` jump effect / `-2` pop), and PEP 709 `LOAD_FAST_AND_CLEAR` + `LIST_APPEND`.
- **Automatic Block-Merge SSA `Phi` Insertion**: Whenever control-flow edges converge with a non-empty operand stack (e.g., `a or b`, `a if cond else b`, `0 <= x < y`), `lifter.py` inserts explicit CIR `Phi` nodes for live stack slots and simplifies trivial self-referential loop-header Phis (`phi(x, self) -> x`).
- **Zero-Heap Loop Iterators**: `range(...)` + `GET_ITER` lowers to `RangeIterInit`, and `for x in lst:` lowers to `ListIterInit`. Both allocate fixed stack structs (`%RangeIter = { i64, i64, i64 }`, `%ListIter = { ptr, i64 }`) in the LLVM prologue block, which LLVM's `SROA` and `mem2reg` passes promote completely into CPU registers.

### Stage 4: Whole-Program Fixed-Point Type Inference (`infer.py`)
Runs an iterative dataflow fixed-point over `CIRModule`:
- **Numeric Tower Lattice**: `unknown < bool < int < float`, plus `str`, `c_ptr`, and parametric `list[T]`.
- **Interprocedural Propagation**: Unannotated functions (`def fib(n):`) infer parameter and return types from call sites across the module call graph.
- **Backward Container Unification**: Empty list allocations (`xs = []`, initially `list[unknown]`) unify backward when mutated (`xs.append(3.14)` or passed to `@extern_c def f(a: list[float])`), retroactively typing the allocation as `list[float]`.

### Stage 5: LLVM 18 Opaque-Pointer IR Codegen & C ABI (`codegen_llvm.py` + `comp_rt.c`)
- **Prologue Separation**: Emits a dedicated `fn_prologue` block for `alloca`s before jumping to `bb.entry`, guaranteeing LLVM dominance rules even if bytecode offset `0` is a loop header.
- **Python Arithmetic Fidelity**: Floor division (`//`) and modulo (`%`) preserve Python's $-\infty$ rounding and divisor-sign semantics rather than C's truncating `sdiv`/`srem`.
- **Zero-Copy C ABI**: `CompList` stores contiguous 8-byte slots (`uint64_t *data`). Across `@extern_c` boundaries, `list[float]` unwraps directly via `comp_list_data(lst)` into a raw `double *` (and `list[int]` into `int64_t *`), allowing standard C code to read, SIMD-vectorize, and mutate Python lists in place without `#include "comp_rt.h"` or buffer copies.

---

## 3. Roadmap to Full Native Python Compilation

Transpiling stack bytecode to typed SSA is the hardest structural foundation. Growing Compylation from v0 into a full-featured native Python compiler breaks cleanly into four subsequent phases:

### Phase 2: Polymorphic Monomorphization, Tuples, Dicts & Memory Management
1. **Call-Site Monomorphization**: Currently each function compiles to a single concrete signature. Cloning a `CIRFunction` per distinct argument-type tuple `(int, int)` vs `(float, float)` (just like Julia, Numba, and C++ templates) immediately unlocks generic unannotated Python functions without boxing.
2. **Heterogeneous Tuples & `@dataclass` / Classes**:
   - Fixed-length tuples `(int, str, float)` map directly to anonymous LLVM structs `{ i64, ptr, double }` passed in registers.
   - Python classes (starting with `@dataclass` and `__slots__`, then general `__init__` attribute discovery) lower to named LLVM struct types `%cls.Point = type { double, double }` with single-inheritance prefix subtyping and vtable pointers for virtual method dispatch.
3. **Native Open-Addressed `dict[K, V]` and `set[T]`**: Add a SwissTable/Robin-Hood hash table to `comp_rt.c` specialized on 64-bit scalar/pointer keys (`BUILD_MAP`, `MAP_ADD`).
4. **Deterministic Ownership / Reference Counting**: Add a `uint64_t refcount` header to heap-allocated `CompList`, `CompDict`, and dynamic strings, inserting LLVM RC increment/decrement intrinsics (with Perceus/borrow elision for loop-local borrows) or an opt-in Boehm `libgc` allocator flag (`--gc=boehm`).

### Phase 3: Closures, First-Class Functions & Generators
1. **Closures (`MAKE_FUNCTION 0x08`, `LOAD_DEREF`, `STORE_DEREF`)**: Lower first-class callables as fat pointers `{ ptr @fn_code, ptr %env_struct }`, lifting captured cell variables (`co_cellvars` / `co_freevars`) into heap-allocated environment structs.
2. **Generators & Coroutines (`RETURN_GENERATOR`, `YIELD_VALUE`, `RESUME`)**: Notice that Python 3.12 bytecode *already* marks every suspension point with `RESUME`! Functions containing `YIELD_VALUE` can be lowered either via **LLVM Coroutine Intrinsics** (`@llvm.coro.id`, `@llvm.coro.suspend`, `@llvm.coro.resume`) or a CIR state-machine transform that spills live locals into a generator frame struct.

### Phase 4: Zero-Cost Exceptions (`ExceptionTable` $\rightarrow$ LLVM Unwinding)
Python 3.12 replaced `SETUP_FINALLY` stack opcodes with a sidecar **`code.co_exceptiontable`** mapping bytecode offset ranges `(start, end) -> handler_offset`.
- Compylation can parse `code.co_exceptiontable` directly in `cfg.py`, adding exceptional edges to handler blocks.
- Calls inside protected ranges lower to LLVM `invoke ... to label %normal unwind label %landingpad` (using Itanium C++ ABI unwinding) or a lightweight two-register `{ Value, ErrorTag }` return convention that avoids `libunwind` overhead completely.

### Phase 5: Multi-Module Whole-Program Bundling & Hybrid Dynamic Fallback
1. **`.pyc` Import Graph Resolution**: Follow `IMPORT_NAME` / `IMPORT_FROM` across local modules and bundle all lifted LLVM modules via Clang ThinLTO (`-flto=thin`) for cross-module inlining across Python and C files alike.
2. **Tagged Dynamic `Any` & Optional `libpython` Bridge**:
   - For genuinely dynamic containers (`list[Any]`), represent values as a 16-byte tagged union `%Any = type { i64, i64 }` (tag + unboxed payload) or NaN-boxed `uint64_t`.
   - Optionally (`--with-libpython`), allow unresolved imports (e.g., `numpy`, `json`, `os`) to fall back to `PyObject*` C-API calls at boundary edges while keeping all inferred internal functions 100% unboxed native LLVM IR.
