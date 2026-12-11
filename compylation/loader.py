"""Bytecode module loader for `.py` and `.pyc` inputs.

Operates strictly on CPython `types.CodeType` bytecode objects (zero `ast` usage).
Symbolically evaluates module-level declaration bytecode (`MAKE_FUNCTION`,
type annotation tuples, `@extern_c`, `@export_c`, and module constants).
"""

from __future__ import annotations

import dis
import io
import marshal
import types
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from .types import UNKNOWN, CompType, parse_type_expr


@dataclass
class SymNull:
    pass


@dataclass
class SymTypeExpr:
    expr: str


@dataclass
class SymDecorator:
    kind: str  # 'extern_c' or 'export_c'
    c_name: Optional[str] = None


@dataclass
class SymModuleRef:
    name: str


@dataclass
class FunctionSpec:
    name: str
    code: types.CodeType
    param_names: list[str]
    annotations: dict[str, CompType] = field(default_factory=dict)
    is_extern_c: bool = False
    extern_c_name: Optional[str] = None
    export_c_name: Optional[str] = None


@dataclass
class LoadedBytecodeModule:
    name: str
    source_path: Path
    module_code: types.CodeType
    constants: dict[str, int | float | bool | str] = field(default_factory=dict)
    functions: dict[str, FunctionSpec] = field(default_factory=dict)


NULL_SENTINEL = SymNull()


def load_code_object(path: str | Path) -> types.CodeType:
    """Load a top-level CPython CodeType from either a `.pyc` or `.py` file."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Input file not found: {p}")

    if p.suffix == ".pyc":
        raw = p.read_bytes()
        if len(raw) < 16:
            raise ValueError(f"Invalid .pyc file (too short): {p}")
        # PEP 552: Python 3.7+ .pyc files have a 16-byte header followed by marshalled CodeType
        code_obj = marshal.loads(raw[16:])
        if not isinstance(code_obj, types.CodeType):
            raise ValueError(f"Expected marshalled code object in {p}, got {type(code_obj)}")
        return code_obj

    source = p.read_text(encoding="utf-8")
    return compile(source, str(p), "exec")


def disassemble_module(code: types.CodeType) -> str:
    """Return full human-readable CPython bytecode disassembly."""
    buf = io.StringIO()
    dis.dis(code, file=buf)
    return buf.getvalue()


def load_bytecode_module(path: str | Path) -> LoadedBytecodeModule:
    """Symbolically execute module-level CPython 3.12 bytecode to discover
    constants, function code objects, type annotations, and C FFI decorators."""
    p = Path(path)
    code = load_code_object(p)
    mod = LoadedBytecodeModule(name=p.stem, source_path=p, module_code=code)

    stack: list[Any] = []
    env: dict[str, Any] = {
        "int": SymTypeExpr("int"),
        "float": SymTypeExpr("float"),
        "bool": SymTypeExpr("bool"),
        "str": SymTypeExpr("str"),
        "list": SymTypeExpr("list"),
        "None": SymTypeExpr("None"),
        "c_ptr": SymTypeExpr("c_ptr"),
        "extern_c": SymDecorator("extern_c"),
        "export_c": SymDecorator("export_c"),
    }

    instructions = list(dis.get_instructions(code))
    idx_by_offset = {ins.offset: i for i, ins in enumerate(instructions)}
    pc = 0

    while pc < len(instructions):
        ins = instructions[pc]
        op = ins.opname

        if op in ("RESUME", "NOP"):
            pc += 1
            continue

        if op == "PUSH_NULL":
            stack.append(NULL_SENTINEL)
        elif op == "POP_TOP":
            if stack:
                stack.pop()
        elif op == "LOAD_CONST":
            val = ins.argval
            if val is None:
                stack.append(None)
            else:
                stack.append(val)
        elif op in ("LOAD_NAME", "LOAD_GLOBAL"):
            if op == "LOAD_GLOBAL" and (ins.arg or 0) & 1:
                stack.append(NULL_SENTINEL)
            name = ins.argval
            if name == "__name__":
                # Skip runtime `if __name__ == "__main__":` entry invocation during compilation
                stack.append("__compylation_aot__")
            elif name in env:
                stack.append(env[name])
            else:
                stack.append(SymTypeExpr(str(name)))
        elif op == "IMPORT_NAME":
            # Pops (level, fromlist), pushes symbolic module ref
            if len(stack) >= 2:
                stack.pop()
                stack.pop()
            stack.append(SymModuleRef(str(ins.argval)))
        elif op == "IMPORT_FROM":
            attr = str(ins.argval)
            if attr in env:
                stack.append(env[attr])
            else:
                stack.append(SymTypeExpr(attr))
        elif op == "BINARY_SUBSCR":
            sub = stack.pop()
            base = stack.pop()
            base_s = base.expr if isinstance(base, SymTypeExpr) else str(base)
            sub_s = sub.expr if isinstance(sub, SymTypeExpr) else str(sub)
            stack.append(SymTypeExpr(f"{base_s}[{sub_s}]"))
        elif op == "UNARY_NEGATIVE":
            v = stack.pop()
            if isinstance(v, (int, float)):
                stack.append(-v)
            else:
                stack.append(v)
        elif op == "BINARY_OP":
            rhs = stack.pop()
            lhs = stack.pop()
            sym = ins.argrepr.replace("=", "")
            if isinstance(lhs, (int, float)) and isinstance(rhs, (int, float)):
                if sym == "+":
                    stack.append(lhs + rhs)
                elif sym == "-":
                    stack.append(lhs - rhs)
                elif sym == "*":
                    stack.append(lhs * rhs)
                elif sym == "//" and rhs != 0:
                    stack.append(lhs // rhs)
                elif sym == "<<" and isinstance(lhs, int) and isinstance(rhs, int):
                    stack.append(lhs << rhs)
                else:
                    stack.append(0)
            else:
                stack.append(None)
        elif op == "BUILD_TUPLE":
            count = ins.arg or 0
            items = stack[-count:] if count > 0 else []
            if count > 0:
                del stack[-count:]
            stack.append(tuple(items))
        elif op == "MAKE_FUNCTION":
            flags = ins.arg or 0
            fn_code = stack.pop()
            if not isinstance(fn_code, types.CodeType):
                raise ValueError(f"Expected CodeType for MAKE_FUNCTION, got {fn_code!r}")

            ann_dict: dict[str, CompType] = {}
            if flags & 0x08:  # closure
                stack.pop()
            if flags & 0x04:  # annotations tuple: ('x', int, 'return', int)
                raw_ann = stack.pop()
                if isinstance(raw_ann, tuple):
                    for i in range(0, len(raw_ann), 2):
                        k = str(raw_ann[i])
                        v = raw_ann[i + 1]
                        v_expr = v.expr if isinstance(v, SymTypeExpr) else v
                        ann_dict[k] = parse_type_expr(v_expr)
            if flags & 0x02:  # kwdefaults
                stack.pop()
            if flags & 0x01:  # defaults
                stack.pop()

            param_names = list(fn_code.co_varnames[: fn_code.co_argcount])
            spec = FunctionSpec(
                name=fn_code.co_name,
                code=fn_code,
                param_names=param_names,
                annotations=ann_dict,
            )
            stack.append(spec)
        elif op == "CALL":
            argc = ins.arg or 0
            pos_args = stack[-argc:] if argc > 0 else []
            if argc > 0:
                del stack[-argc:]
            slot1 = stack.pop()
            slot0 = stack.pop()
            if isinstance(slot0, SymNull):
                callee = slot1
                call_args = pos_args
            else:
                callee = slot0
                call_args = [slot1] + pos_args

            res = _apply_module_call(callee, call_args)
            stack.append(res)
        elif op == "STORE_NAME":
            name = str(ins.argval)
            val = stack.pop()
            env[name] = val
            if isinstance(val, FunctionSpec):
                # Ignore local stub definitions of extern_c / export_c decorators if user defined stubs
                if name in ("extern_c", "export_c"):
                    env[name] = SymDecorator(name)
                else:
                    val.name = name
                    mod.functions[name] = val
            elif isinstance(val, (int, float, bool, str)):
                mod.constants[name] = val
        elif op == "COMPARE_OP":
            rhs = stack.pop()
            lhs = stack.pop()
            if ins.argval == "==":
                stack.append(lhs == rhs)
            elif ins.argval == "!=":
                stack.append(lhs != rhs)
            else:
                stack.append(False)
        elif op in ("POP_JUMP_IF_FALSE", "POP_JUMP_IF_TRUE"):
            cond = bool(stack.pop())
            should_jump = (not cond) if op == "POP_JUMP_IF_FALSE" else cond
            if should_jump and isinstance(ins.argval, int) and ins.argval in idx_by_offset:
                pc = idx_by_offset[ins.argval]
                continue
        elif op in ("JUMP_FORWARD", "JUMP_BACKWARD"):
            if isinstance(ins.argval, int) and ins.argval in idx_by_offset:
                pc = idx_by_offset[ins.argval]
                continue
        elif op in ("RETURN_VALUE", "RETURN_CONST"):
            break

        pc += 1

    return mod


def _apply_module_call(callee: Any, args: list[Any]) -> Any:
    """Evaluate decorator calls at module top-level."""
    if isinstance(callee, SymDecorator):
        # Either `@extern_c` applied directly to FunctionSpec, or `@extern_c("c_name")` returning a configured decorator
        if len(args) == 1 and isinstance(args[0], FunctionSpec):
            fn = args[0]
            if callee.kind == "extern_c":
                fn.is_extern_c = True
                fn.extern_c_name = callee.c_name or fn.name
            elif callee.kind == "export_c":
                fn.export_c_name = callee.c_name or fn.name
            return fn
        if len(args) == 1 and isinstance(args[0], str):
            return SymDecorator(kind=callee.kind, c_name=args[0])
    return None
