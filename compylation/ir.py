"""Compylation SSA Intermediate Representation (CIR).

Lifted from CPython stack bytecode before type inference and LLVM IR codegen.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from .types import UNKNOWN, CompType


@dataclass
class Value:
    """An SSA value produced by a CIR instruction or Phi node."""

    name: str
    ty: CompType = UNKNOWN

    def __repr__(self) -> str:
        return f"%{self.name}:{self.ty}"


class Instr:
    """Base class for all CIR instructions."""

    def format(self) -> str:
        return repr(self)


@dataclass
class Phi(Instr):
    result: Value
    # List of (predecessor_block_label, incoming_value)
    incoming: list[tuple[str, Value]] = field(default_factory=list)

    def format(self) -> str:
        inc = ", ".join(f"[{lbl}: %{v.name}]" for lbl, v in self.incoming)
        return f"%{self.result.name}:{self.result.ty} = phi {inc}"


@dataclass
class Const(Instr):
    result: Value
    value: int | float | bool | str | None

    def format(self) -> str:
        return f"%{self.result.name}:{self.result.ty} = const {self.value!r}"


@dataclass
class LoadLocal(Instr):
    result: Value
    slot: str

    def format(self) -> str:
        return f"%{self.result.name}:{self.result.ty} = load_local ${self.slot}"


@dataclass
class StoreLocal(Instr):
    slot: str
    value: Value

    def format(self) -> str:
        return f"store_local ${self.slot}, %{self.value.name}:{self.value.ty}"


@dataclass
class BinOp(Instr):
    result: Value
    op: str  # '+', '-', '*', '/', '//', '%', '**', '<<', '>>', '&', '|', '^'
    lhs: Value
    rhs: Value

    def format(self) -> str:
        return (
            f"%{self.result.name}:{self.result.ty} = binop {self.op!r} "
            f"%{self.lhs.name}:{self.lhs.ty}, %{self.rhs.name}:{self.rhs.ty}"
        )


@dataclass
class UnaryOp(Instr):
    result: Value
    op: str  # '-', '+', 'not', '~'
    operand: Value

    def format(self) -> str:
        return f"%{self.result.name}:{self.result.ty} = unary {self.op!r} %{self.operand.name}:{self.operand.ty}"


@dataclass
class Compare(Instr):
    result: Value
    op: str  # '<', '<=', '==', '!=', '>', '>=', 'is', 'is not', 'in', 'not in'
    lhs: Value
    rhs: Value

    def format(self) -> str:
        return (
            f"%{self.result.name}:{self.result.ty} = cmp {self.op!r} "
            f"%{self.lhs.name}:{self.lhs.ty}, %{self.rhs.name}:{self.rhs.ty}"
        )


@dataclass
class Call(Instr):
    result: Value
    callee: str
    args: list[Value]

    def format(self) -> str:
        args_s = ", ".join(f"%{a.name}:{a.ty}" for a in self.args)
        return f"%{self.result.name}:{self.result.ty} = call @{self.callee}({args_s})"


@dataclass
class BuiltinCall(Instr):
    result: Value
    name: str  # 'print', 'len', 'int', 'float', 'bool', 'str', 'abs', 'min', 'max', 'ord', 'chr', 'c_ptr'
    args: list[Value]

    def format(self) -> str:
        args_s = ", ".join(f"%{a.name}:{a.ty}" for a in self.args)
        return f"%{self.result.name}:{self.result.ty} = builtin.{self.name}({args_s})"


@dataclass
class ListNew(Instr):
    result: Value
    items: list[Value]

    def format(self) -> str:
        items_s = ", ".join(f"%{x.name}:{x.ty}" for x in self.items)
        return f"%{self.result.name}:{self.result.ty} = list_new [{items_s}]"


@dataclass
class ListGet(Instr):
    result: Value
    lst: Value
    index: Value

    def format(self) -> str:
        return f"%{self.result.name}:{self.result.ty} = list_get %{self.lst.name}, %{self.index.name}"


@dataclass
class ListSet(Instr):
    lst: Value
    index: Value
    value: Value

    def format(self) -> str:
        return f"list_set %{self.lst.name}[%{self.index.name}] = %{self.value.name}:{self.value.ty}"


@dataclass
class ListAppend(Instr):
    lst: Value
    value: Value

    def format(self) -> str:
        return f"list_append %{self.lst.name}, %{self.value.name}:{self.value.ty}"


@dataclass
class ListPop(Instr):
    result: Value
    lst: Value

    def format(self) -> str:
        return f"%{self.result.name}:{self.result.ty} = list_pop %{self.lst.name}"


@dataclass
class FormatValue(Instr):
    result: Value
    value: Value
    fmt_spec: Optional[Value] = None

    def format(self) -> str:
        spec = f", fmt=%{self.fmt_spec.name}" if self.fmt_spec else ""
        return f"%{self.result.name}:{self.result.ty} = format_val %{self.value.name}:{self.value.ty}{spec}"


@dataclass
class BuildString(Instr):
    result: Value
    parts: list[Value]

    def format(self) -> str:
        parts_s = ", ".join(f"%{p.name}" for p in self.parts)
        return f"%{self.result.name}:{self.result.ty} = build_string [{parts_s}]"


@dataclass
class RangeIterInit(Instr):
    result: Value
    start: Value
    stop: Value
    step: Value

    def format(self) -> str:
        return (
            f"%{self.result.name}:{self.result.ty} = range_iter_init "
            f"%{self.start.name}, %{self.stop.name}, %{self.step.name}"
        )


@dataclass
class ListIterInit(Instr):
    result: Value
    lst: Value

    def format(self) -> str:
        return f"%{self.result.name}:{self.result.ty} = list_iter_init %{self.lst.name}:{self.lst.ty}"


@dataclass
class ForIterBranch(Instr):
    """Advances an iterator: if an item is available, binds `result` and jumps to `body_target`,
    otherwise jumps to `exhausted_target`."""

    result: Value
    iterator: Value
    body_target: str
    exhausted_target: str

    def format(self) -> str:
        return (
            f"%{self.result.name}:{self.result.ty} = for_iter %{self.iterator.name} "
            f"-> body:{self.body_target}, done:{self.exhausted_target}"
        )


@dataclass
class Jump(Instr):
    target: str

    def format(self) -> str:
        return f"jump {self.target}"


@dataclass
class Branch(Instr):
    cond: Value
    true_target: str
    false_target: str
    check_none: bool = False  # True for POP_JUMP_IF_NONE / NOT_NONE

    def format(self) -> str:
        mode = " (is_none)" if self.check_none else ""
        return f"br %{self.cond.name}:{self.cond.ty}{mode} ? {self.true_target} : {self.false_target}"


@dataclass
class Return(Instr):
    value: Optional[Value]

    def format(self) -> str:
        if self.value is None:
            return "ret void"
        return f"ret %{self.value.name}:{self.value.ty}"


@dataclass
class CIRBlock:
    label: str
    phis: list[Phi] = field(default_factory=list)
    instrs: list[Instr] = field(default_factory=list)
    preds: list[str] = field(default_factory=list)
    succs: list[str] = field(default_factory=list)


@dataclass
class ExternFunction:
    """A C function declared via @extern_c."""

    py_name: str
    c_name: str
    param_names: list[str]
    param_types: list[CompType]
    return_type: CompType


@dataclass
class CIRFunction:
    name: str
    export_c_name: Optional[str]
    param_names: list[str]
    param_types: dict[str, CompType]
    local_types: dict[str, CompType]
    return_type: CompType
    blocks: list[CIRBlock] = field(default_factory=list)

    def format(self) -> str:
        params_s = ", ".join(f"{p}: {self.param_types.get(p, UNKNOWN)}" for p in self.param_names)
        exp = f" [export_c={self.export_c_name!r}]" if self.export_c_name else ""
        lines = [f"fn @{self.name}({params_s}) -> {self.return_type}{exp} {{"]
        if self.local_types:
            locs = ", ".join(f"${k}: {v}" for k, v in self.local_types.items())
            lines.append(f"  ; locals: {locs}")
        for b in self.blocks:
            preds = f" ; preds={b.preds}" if b.preds else ""
            lines.append(f"  {b.label}:{preds}")
            for phi in b.phis:
                lines.append(f"    {phi.format()}")
            for ins in b.instrs:
                lines.append(f"    {ins.format()}")
        lines.append("}")
        return "\n".join(lines)


@dataclass
class CIRModule:
    name: str
    constants: dict[str, int | float | bool | str] = field(default_factory=dict)
    externs: dict[str, ExternFunction] = field(default_factory=dict)
    functions: dict[str, CIRFunction] = field(default_factory=dict)
    entry_function: Optional[str] = None

    def format(self) -> str:
        parts: list[str] = [f"; === CIR Module: {self.name} ==="]
        for k, v in self.constants.items():
            parts.append(f"const @{k} = {v!r}")
        for ext in self.externs.values():
            ps = ", ".join(f"{n}: {t}" for n, t in zip(ext.param_names, ext.param_types))
            parts.append(f"extern_c @{ext.py_name} (symbol {ext.c_name!r})({ps}) -> {ext.return_type}")
        if self.constants or self.externs:
            parts.append("")
        for fn in self.functions.values():
            parts.append(fn.format())
            parts.append("")
        return "\n".join(parts)
