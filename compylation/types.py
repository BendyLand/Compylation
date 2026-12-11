"""Type system and lattice rules for Compylation's standalone native mode."""

from __future__ import annotations

from dataclasses import dataclass


class CompType:
    """Base class for all Compylation static/inferred types."""

    name: str = "unknown"

    def llvm_type(self) -> str:
        raise NotImplementedError(f"Type {self} has no concrete LLVM type")

    def c_abi_llvm_type(self) -> str:
        """LLVM type used across @extern_c boundaries."""
        return self.llvm_type()

    def is_concrete(self) -> bool:
        return True

    def __repr__(self) -> str:
        return self.name


@dataclass(frozen=True, repr=False)
class UnknownType(CompType):
    name: str = "unknown"

    def is_concrete(self) -> bool:
        return False


@dataclass(frozen=True, repr=False)
class VoidType(CompType):
    name: str = "void"

    def llvm_type(self) -> str:
        return "void"


@dataclass(frozen=True, repr=False)
class BoolType(CompType):
    name: str = "bool"

    def llvm_type(self) -> str:
        return "i1"


@dataclass(frozen=True, repr=False)
class IntType(CompType):
    name: str = "int"

    def llvm_type(self) -> str:
        return "i64"


@dataclass(frozen=True, repr=False)
class FloatType(CompType):
    name: str = "float"

    def llvm_type(self) -> str:
        return "double"


@dataclass(frozen=True, repr=False)
class StrType(CompType):
    name: str = "str"

    def llvm_type(self) -> str:
        return "ptr"


@dataclass(frozen=True, repr=False)
class CPtrType(CompType):
    """Opaque or typed C pointer (`void*`, `double*`, struct pointers)."""

    name: str = "c_ptr"

    def llvm_type(self) -> str:
        return "ptr"


@dataclass(frozen=True, repr=False)
class ListType(CompType):
    elem: CompType

    @property
    def name(self) -> str:  # type: ignore[override]
        return f"list[{self.elem}]"

    def llvm_type(self) -> str:
        return "ptr"

    def is_concrete(self) -> bool:
        return self.elem.is_concrete()

    def __repr__(self) -> str:
        return f"list[{self.elem!r}]"


@dataclass(frozen=True, repr=False)
class RangeIterType(CompType):
    name: str = "range_iter"

    def llvm_type(self) -> str:
        return "ptr"


@dataclass(frozen=True, repr=False)
class ListIterType(CompType):
    elem: CompType

    @property
    def name(self) -> str:  # type: ignore[override]
        return f"list_iter[{self.elem}]"

    def llvm_type(self) -> str:
        return "ptr"

    def is_concrete(self) -> bool:
        return self.elem.is_concrete()

    def __repr__(self) -> str:
        return f"list_iter[{self.elem!r}]"


UNKNOWN = UnknownType()
VOID = VoidType()
BOOL = BoolType()
INT = IntType()
FLOAT = FloatType()
STR = StrType()
CPTR = CPtrType()
RANGE_ITER = RangeIterType()


def unify_types(a: CompType, b: CompType) -> CompType:
    """Join two types in the Compylation type lattice.

    Lattice rules:
    - UNKNOWN joins with T -> T
    - VOID joins with T (non-void) -> T (e.g., optional initialization `x = None; x = s`)
    - BOOL + INT -> INT; (BOOL | INT) + FLOAT -> FLOAT (Python numeric tower)
    - list[A] + list[B] -> list[unify(A, B)]
    """
    if a == b:
        return a
    if isinstance(a, UnknownType):
        return b
    if isinstance(b, UnknownType):
        return a
    if isinstance(a, VoidType):
        return b
    if isinstance(b, VoidType):
        return a

    # Numeric tower promotion: bool < int < float
    numeric_rank = {BoolType: 1, IntType: 2, FloatType: 3}
    if type(a) in numeric_rank and type(b) in numeric_rank:
        hi = max(numeric_rank[type(a)], numeric_rank[type(b)])
        return {1: BOOL, 2: INT, 3: FLOAT}[hi]

    if isinstance(a, ListType) and isinstance(b, ListType):
        return ListType(unify_types(a.elem, b.elem))

    if isinstance(a, ListIterType) and isinstance(b, ListIterType):
        return ListIterType(unify_types(a.elem, b.elem))

    if isinstance(a, CPtrType) and isinstance(b, (StrType, ListType)):
        return CPTR
    if isinstance(b, CPtrType) and isinstance(a, (StrType, ListType)):
        return CPTR

    raise TypeError(f"Incompatible types in native compilation: {a!r} vs {b!r}")


def parse_type_expr(expr: object) -> CompType:
    """Convert a symbolic annotation captured from module bytecode into a CompType."""
    if expr is None or expr == "None" or expr == "NoneType":
        return VOID
    if isinstance(expr, CompType):
        return expr
    if isinstance(expr, str):
        s = expr.strip()
        if s == "int":
            return INT
        if s == "float":
            return FLOAT
        if s == "bool":
            return BOOL
        if s == "str":
            return STR
        if s in ("None", "void"):
            return VOID
        if s in ("c_ptr", "ptr", "void_p"):
            return CPTR
        if s == "list":
            return ListType(UNKNOWN)
        if s.startswith("list[") and s.endswith("]"):
            inner = s[5:-1].strip()
            return ListType(parse_type_expr(inner))
        if s.startswith("c_ptr[") and s.endswith("]"):
            return CPTR
    raise TypeError(f"Unsupported type annotation: {expr!r}")
