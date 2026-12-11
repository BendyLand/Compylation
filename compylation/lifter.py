"""Stack-to-SSA Lifter for CPython 3.12 bytecode.

Simulates Python 3.12's operand stack across the BytecodeCFG, inserting SSA Phi
nodes where non-empty operand stacks merge across basic blocks (short-circuit
boolean expressions, ternary expressions, chained comparisons) and lowering
stack instructions into typed-ready Compylation SSA IR (CIR).
"""

from __future__ import annotations

import dis
from dataclasses import dataclass
from typing import Optional

from .cfg import CONDITIONAL_JUMPS, UNCONDITIONAL_JUMPS, BytecodeCFG, build_cfg
from .ir import (
    BinOp,
    Branch,
    BuildString,
    BuiltinCall,
    CIRBlock,
    CIRFunction,
    CIRModule,
    Call,
    Compare,
    Const,
    ExternFunction,
    ForIterBranch,
    FormatValue,
    Jump,
    ListAppend,
    ListGet,
    ListIterInit,
    ListNew,
    ListPop,
    ListSet,
    LoadLocal,
    Phi,
    RangeIterInit,
    Return,
    StoreLocal,
    UnaryOp,
    Value,
)
from .loader import FunctionSpec, LoadedBytecodeModule
from .types import BOOL, FLOAT, INT, RANGE_ITER, STR, UNKNOWN, VOID, CompType


BUILTINS = {
    "print",
    "len",
    "int",
    "float",
    "bool",
    "str",
    "abs",
    "min",
    "max",
    "ord",
    "chr",
    "c_ptr",
}


# --- Symbolic Operand Stack Items ---


class StackItem:
    pass


@dataclass
class StackSSA(StackItem):
    value: Value


@dataclass
class StackNull(StackItem):
    pass


@dataclass
class StackCallable(StackItem):
    name: str


@dataclass
class StackMethod(StackItem):
    method: str


@dataclass
class StackRange(StackItem):
    start: Value
    stop: Value
    step: Value


@dataclass
class StackTuple(StackItem):
    items: list[StackItem]


def lift_module(loaded: LoadedBytecodeModule) -> CIRModule:
    """Lift an entire LoadedBytecodeModule into a CIRModule."""
    cir_mod = CIRModule(name=loaded.name, constants=dict(loaded.constants))

    for name, spec in loaded.functions.items():
        if spec.is_extern_c:
            param_types = [spec.annotations.get(p, UNKNOWN) for p in spec.param_names]
            ret_ty = spec.annotations.get("return", VOID)
            for p, pt in zip(spec.param_names, param_types):
                if not pt.is_concrete():
                    raise TypeError(
                        f"@extern_c function '{name}' requires concrete type annotation for parameter '{p}'"
                    )
            cir_mod.externs[name] = ExternFunction(
                py_name=name,
                c_name=spec.extern_c_name or name,
                param_names=list(spec.param_names),
                param_types=param_types,
                return_type=ret_ty,
            )

    for name, spec in loaded.functions.items():
        if not spec.is_extern_c:
            cir_mod.functions[name] = lift_function(spec, cir_mod)

    if "main" in cir_mod.functions:
        cir_mod.entry_function = "main"

    return cir_mod


class FunctionLifter:
    def __init__(self, spec: FunctionSpec, module: CIRModule) -> None:
        self.spec = spec
        self.module = module
        self.cfg: BytecodeCFG = build_cfg(spec.code)
        self._val_counter = 0

        # Map offset -> block label for jump target resolution
        self.offset_to_label = {blk.start_offset: lbl for lbl, blk in self.cfg.blocks.items()}

        self.cir_blocks: dict[str, CIRBlock] = {
            lbl: CIRBlock(
                label=lbl,
                preds=list(self.cfg.blocks[lbl].preds),
                succs=list(self.cfg.blocks[lbl].succs),
            )
            for lbl in self.cfg.order
        }
        # Outgoing operand stack snapshot per CFG edge (src_label, dst_label)
        self.edge_stacks: dict[tuple[str, str], list[StackItem]] = {}
        # Record block-entry phi metadata: block_label -> list of (stack_slot_index, Phi)
        self.block_phis: dict[str, list[tuple[int, Phi]]] = {}

    def new_val(self, prefix: str = "v", ty: CompType = UNKNOWN) -> Value:
        v = Value(name=f"{prefix}{self._val_counter}", ty=ty)
        self._val_counter += 1
        return v

    def emit_const(
        self, block: CIRBlock, val: int | float | bool | str | None
    ) -> Value:
        if isinstance(val, bool):
            ty: CompType = BOOL
        elif isinstance(val, int):
            ty = INT
        elif isinstance(val, float):
            ty = FLOAT
        elif isinstance(val, str):
            ty = STR
        else:
            ty = VOID
        res = self.new_val("c", ty)
        block.instrs.append(Const(result=res, value=val))
        return res

    def lift(self) -> CIRFunction:
        for lbl in self.cfg.order:
            self._lift_block(lbl)

        # Populate Phi incoming edges and simplify trivial single-value Phis
        replacement: dict[str, Value] = {}
        for lbl, phi_entries in self.block_phis.items():
            preds = self.cfg.blocks[lbl].preds
            kept_phis: list[Phi] = []
            for slot_idx, phi in phi_entries:
                for p in preds:
                    edge_st = self.edge_stacks.get((p, lbl))
                    if edge_st is None or slot_idx >= len(edge_st):
                        raise RuntimeError(
                            f"Stack depth mismatch on edge {p} -> {lbl} at slot {slot_idx}"
                        )
                    item = edge_st[slot_idx]
                    if not isinstance(item, StackSSA):
                        raise RuntimeError(
                            f"Cannot merge non-SSA stack item {item!r} on edge {p} -> {lbl}"
                        )
                    inc_val = replacement.get(item.value.name, item.value)
                    phi.incoming.append((p, inc_val))

                non_self = [v for _, v in phi.incoming if v.name != phi.result.name]
                unique_vals = {v.name for v in non_self}
                if len(unique_vals) == 1:
                    replacement[phi.result.name] = non_self[0]
                else:
                    kept_phis.append(phi)
            self.cir_blocks[lbl].phis = kept_phis

        if replacement:
            self._apply_replacements(replacement)

        param_types = {
            p: self.spec.annotations.get(p, UNKNOWN) for p in self.spec.param_names
        }
        local_types = {
            vname: param_types.get(vname, UNKNOWN) for vname in self.spec.code.co_varnames
        }
        ret_type = self.spec.annotations.get("return", UNKNOWN)

        return CIRFunction(
            name=self.spec.name,
            export_c_name=self.spec.export_c_name,
            param_names=list(self.spec.param_names),
            param_types=param_types,
            local_types=local_types,
            return_type=ret_type,
            blocks=[self.cir_blocks[lbl] for lbl in self.cfg.order],
        )

    def _build_entry_stack(self, lbl: str) -> list[StackItem]:
        bblk = self.cfg.blocks[lbl]
        if not bblk.preds:
            return []

        # Find at least one already-lifted predecessor (guaranteed by RPO for connected CFGs)
        ready_preds = [p for p in bblk.preds if (p, lbl) in self.edge_stacks]
        if not ready_preds:
            raise RuntimeError(f"No lifted predecessor ready for block {lbl} in RPO")

        template = self.edge_stacks[(ready_preds[0], lbl)]
        if len(bblk.preds) == 1:
            return list(template)

        # Multiple predecessors: insert SSA Phi nodes for any live StackSSA operand slots
        entry_stack: list[StackItem] = []
        phis_for_block: list[tuple[int, Phi]] = []
        for idx, item in enumerate(template):
            if isinstance(item, StackSSA):
                phi_val = self.new_val("sphi", item.value.ty)
                phi = Phi(result=phi_val, incoming=[])
                phis_for_block.append((idx, phi))
                entry_stack.append(StackSSA(phi_val))
            else:
                entry_stack.append(item)
        self.block_phis[lbl] = phis_for_block
        return entry_stack

    def _lift_block(self, lbl: str) -> None:
        bblk = self.cfg.blocks[lbl]
        cblk = self.cir_blocks[lbl]
        stack = self._build_entry_stack(lbl)
        terminated = False

        for ins in bblk.instructions:
            op = ins.opname

            if op in ("RESUME", "NOP"):
                continue

            elif op == "PUSH_NULL":
                stack.append(StackNull())

            elif op == "POP_TOP":
                stack.pop()

            elif op == "END_FOR":
                # Python 3.12 END_FOR pops both the exhausted sentinel and the iterator
                stack.pop()
                stack.pop()

            elif op == "COPY":
                k = int(ins.arg)
                stack.append(stack[-k])

            elif op == "SWAP":
                k = int(ins.arg)
                stack[-1], stack[-k] = stack[-k], stack[-1]

            elif op == "LOAD_CONST":
                cval = ins.argval
                if isinstance(cval, tuple):
                    t_items = [StackSSA(self.emit_const(cblk, x)) for x in cval]
                    stack.append(StackTuple(t_items))
                else:
                    stack.append(StackSSA(self.emit_const(cblk, cval)))

            elif op in ("LOAD_FAST", "LOAD_FAST_CHECK", "LOAD_FAST_AND_CLEAR"):
                slot = str(ins.argval)
                res = self.new_val(slot)
                cblk.instrs.append(LoadLocal(result=res, slot=slot))
                stack.append(StackSSA(res))

            elif op == "STORE_FAST":
                slot = str(ins.argval)
                val = self._pop_ssa(stack, op)
                cblk.instrs.append(StoreLocal(slot=slot, value=val))

            elif op == "LOAD_GLOBAL":
                push_null = bool((ins.arg or 0) & 1)
                if push_null:
                    stack.append(StackNull())
                gname = str(ins.argval)
                if gname in self.module.constants:
                    stack.append(StackSSA(self.emit_const(cblk, self.module.constants[gname])))
                elif gname == "range" or gname in BUILTINS or gname in self.module.externs or gname in self.spec.code.co_names:
                    stack.append(StackCallable(gname))
                else:
                    raise NotImplementedError(f"Unknown global '{gname}' in {self.spec.name}")

            elif op == "LOAD_ATTR":
                is_method = bool((ins.arg or 0) & 1)
                attr = str(ins.argval)
                receiver = self._pop_ssa(stack, op)
                if is_method:
                    stack.append(StackMethod(attr))
                    stack.append(StackSSA(receiver))
                else:
                    if attr == "data":
                        res = self.new_val("ptr")
                        cblk.instrs.append(BuiltinCall(result=res, name="c_ptr", args=[receiver]))
                        stack.append(StackSSA(res))
                    else:
                        raise NotImplementedError(f"Unsupported attribute access '.{attr}'")

            elif op == "BINARY_OP":
                rhs = self._pop_ssa(stack, op)
                lhs = self._pop_ssa(stack, op)
                sym = ins.argrepr
                if sym.endswith("=") and sym not in ("==", "!=", "<=", ">="):
                    sym = sym[:-1]
                res = self.new_val("bin")
                cblk.instrs.append(BinOp(result=res, op=sym, lhs=lhs, rhs=rhs))
                stack.append(StackSSA(res))

            elif op == "UNARY_NEGATIVE":
                operand = self._pop_ssa(stack, op)
                res = self.new_val("neg")
                cblk.instrs.append(UnaryOp(result=res, op="-", operand=operand))
                stack.append(StackSSA(res))

            elif op == "UNARY_NOT":
                operand = self._pop_ssa(stack, op)
                res = self.new_val("not", BOOL)
                cblk.instrs.append(UnaryOp(result=res, op="not", operand=operand))
                stack.append(StackSSA(res))

            elif op == "UNARY_INVERT":
                operand = self._pop_ssa(stack, op)
                res = self.new_val("inv", INT)
                cblk.instrs.append(UnaryOp(result=res, op="~", operand=operand))
                stack.append(StackSSA(res))

            elif op == "CALL_INTRINSIC_1":
                operand = self._pop_ssa(stack, op)
                if ins.arg == 5:  # INTRINSIC_UNARY_POSITIVE (+x)
                    res = self.new_val("pos")
                    cblk.instrs.append(UnaryOp(result=res, op="+", operand=operand))
                    stack.append(StackSSA(res))
                else:
                    raise NotImplementedError(f"Unsupported CALL_INTRINSIC_1 arg={ins.arg}")

            elif op == "COMPARE_OP":
                rhs = self._pop_ssa(stack, op)
                lhs = self._pop_ssa(stack, op)
                cmp_sym = str(ins.argval)
                res = self.new_val("cmp", BOOL)
                cblk.instrs.append(Compare(result=res, op=cmp_sym, lhs=lhs, rhs=rhs))
                stack.append(StackSSA(res))

            elif op == "IS_OP":
                rhs = self._pop_ssa(stack, op)
                lhs = self._pop_ssa(stack, op)
                cmp_sym = "is not" if ins.arg else "is"
                res = self.new_val("is", BOOL)
                cblk.instrs.append(Compare(result=res, op=cmp_sym, lhs=lhs, rhs=rhs))
                stack.append(StackSSA(res))

            elif op == "CONTAINS_OP":
                container = self._pop_ssa(stack, op)
                needle = self._pop_ssa(stack, op)
                cmp_sym = "not in" if ins.arg else "in"
                res = self.new_val("in", BOOL)
                cblk.instrs.append(Compare(result=res, op=cmp_sym, lhs=needle, rhs=container))
                stack.append(StackSSA(res))

            elif op == "BUILD_TUPLE":
                count = ins.arg or 0
                items = stack[-count:] if count > 0 else []
                if count > 0:
                    del stack[-count:]
                stack.append(StackTuple(items))

            elif op == "UNPACK_SEQUENCE":
                count = ins.arg or 0
                seq = stack.pop()
                if isinstance(seq, StackTuple):
                    if len(seq.items) != count:
                        raise ValueError(f"Tuple unpack mismatch: expected {count}, got {len(seq.items)}")
                    for item in reversed(seq.items):
                        stack.append(item)
                elif isinstance(seq, StackSSA):
                    for idx in reversed(range(count)):
                        idx_v = self.emit_const(cblk, idx)
                        elem_v = self.new_val("unpack")
                        cblk.instrs.append(ListGet(result=elem_v, lst=seq.value, index=idx_v))
                        stack.append(StackSSA(elem_v))
                else:
                    raise NotImplementedError(f"Cannot unpack {seq!r}")

            elif op == "BUILD_LIST":
                count = ins.arg or 0
                raw_items = [self._pop_ssa(stack, op) for _ in range(count)]
                raw_items.reverse()
                res = self.new_val("list")
                cblk.instrs.append(ListNew(result=res, items=raw_items))
                stack.append(StackSSA(res))

            elif op == "LIST_EXTEND":
                k = int(ins.arg or 1)
                ext = stack.pop()
                target_item = stack[-k]
                if not isinstance(target_item, StackSSA):
                    raise RuntimeError(f"Expected list SSA value for LIST_EXTEND, got {target_item!r}")
                if isinstance(ext, StackTuple):
                    for t_it in ext.items:
                        if not isinstance(t_it, StackSSA):
                            raise RuntimeError(f"Non-SSA item in LIST_EXTEND tuple: {t_it!r}")
                        cblk.instrs.append(ListAppend(lst=target_item.value, value=t_it.value))
                else:
                    raise NotImplementedError(f"LIST_EXTEND from {ext!r} not yet supported")

            elif op == "LIST_APPEND":
                k = int(ins.arg or 1)
                val = self._pop_ssa(stack, op)
                target_item = stack[-k]
                if not isinstance(target_item, StackSSA):
                    raise RuntimeError(f"Expected list SSA value for LIST_APPEND, got {target_item!r}")
                cblk.instrs.append(ListAppend(lst=target_item.value, value=val))

            elif op == "BINARY_SUBSCR":
                idx_val = self._pop_ssa(stack, op)
                container = self._pop_ssa(stack, op)
                res = self.new_val("item")
                cblk.instrs.append(ListGet(result=res, lst=container, index=idx_val))
                stack.append(StackSSA(res))

            elif op == "STORE_SUBSCR":
                idx_val = self._pop_ssa(stack, op)
                container = self._pop_ssa(stack, op)
                val = self._pop_ssa(stack, op)
                cblk.instrs.append(ListSet(lst=container, index=idx_val, value=val))

            elif op == "FORMAT_VALUE":
                flags = ins.arg or 0
                has_fmt = bool(flags & 0x04)
                fmt_val = self._pop_ssa(stack, op) if has_fmt else None
                val = self._pop_ssa(stack, op)
                res = self.new_val("fmt", STR)
                cblk.instrs.append(FormatValue(result=res, value=val, fmt_spec=fmt_val))
                stack.append(StackSSA(res))

            elif op == "BUILD_STRING":
                count = ins.arg or 0
                parts = [self._pop_ssa(stack, op) for _ in range(count)]
                parts.reverse()
                res = self.new_val("fstr", STR)
                cblk.instrs.append(BuildString(result=res, parts=parts))
                stack.append(StackSSA(res))

            elif op == "CALL":
                self._lift_call(cblk, stack, ins.arg or 0)

            elif op == "GET_ITER":
                iterable = stack.pop()
                if isinstance(iterable, StackRange):
                    it_val = self.new_val("riter", RANGE_ITER)
                    cblk.instrs.append(
                        RangeIterInit(
                            result=it_val,
                            start=iterable.start,
                            stop=iterable.stop,
                            step=iterable.step,
                        )
                    )
                    stack.append(StackSSA(it_val))
                elif isinstance(iterable, StackSSA):
                    it_val = self.new_val("liter")
                    cblk.instrs.append(ListIterInit(result=it_val, lst=iterable.value))
                    stack.append(StackSSA(it_val))
                else:
                    raise NotImplementedError(f"GET_ITER unsupported on {iterable!r}")

            elif op == "FOR_ITER":
                iter_val = self._pop_ssa(stack, op)
                exhausted_lbl = self.offset_to_label[int(ins.argval)]
                # Body target is the fallthrough successor
                fallthrough_candidates = [s for s in bblk.succs if s != exhausted_lbl]
                body_lbl = fallthrough_candidates[0] if fallthrough_candidates else exhausted_lbl

                item_val = self.new_val("for_item")
                cblk.instrs.append(
                    ForIterBranch(
                        result=item_val,
                        iterator=iter_val,
                        body_target=body_lbl,
                        exhausted_target=exhausted_lbl,
                    )
                )
                # Body edge keeps iterator + newly yielded item
                self.edge_stacks[(lbl, body_lbl)] = list(stack) + [
                    StackSSA(iter_val),
                    StackSSA(item_val),
                ]
                # Exhausted edge jumps to END_FOR, which pops 2 items (iterator + sentinel)
                self.edge_stacks[(lbl, exhausted_lbl)] = list(stack) + [
                    StackSSA(iter_val),
                    StackNull(),
                ]
                terminated = True

            elif op in ("POP_JUMP_IF_FALSE", "POP_JUMP_IF_TRUE", "POP_JUMP_IF_NONE", "POP_JUMP_IF_NOT_NONE"):
                cond_val = self._pop_ssa(stack, op)
                jump_lbl = self.offset_to_label[int(ins.argval)]
                fall_candidates = [s for s in bblk.succs if s != jump_lbl]
                fall_lbl = fall_candidates[0] if fall_candidates else jump_lbl

                if op == "POP_JUMP_IF_TRUE":
                    true_lbl, false_lbl, check_none = jump_lbl, fall_lbl, False
                elif op == "POP_JUMP_IF_FALSE":
                    true_lbl, false_lbl, check_none = fall_lbl, jump_lbl, False
                elif op == "POP_JUMP_IF_NONE":
                    true_lbl, false_lbl, check_none = jump_lbl, fall_lbl, True
                else:  # POP_JUMP_IF_NOT_NONE
                    true_lbl, false_lbl, check_none = fall_lbl, jump_lbl, True

                cblk.instrs.append(
                    Branch(
                        cond=cond_val,
                        true_target=true_lbl,
                        false_target=false_lbl,
                        check_none=check_none,
                    )
                )
                self.edge_stacks[(lbl, true_lbl)] = list(stack)
                self.edge_stacks[(lbl, false_lbl)] = list(stack)
                terminated = True

            elif op in UNCONDITIONAL_JUMPS:
                target_lbl = self.offset_to_label[int(ins.argval)]
                cblk.instrs.append(Jump(target=target_lbl))
                self.edge_stacks[(lbl, target_lbl)] = list(stack)
                terminated = True

            elif op == "RETURN_VALUE":
                ret_val = self._pop_ssa(stack, op)
                cblk.instrs.append(Return(value=ret_val))
                terminated = True

            elif op == "RETURN_CONST":
                cval = ins.argval
                if cval is None:
                    cblk.instrs.append(Return(value=None))
                else:
                    v = self.emit_const(cblk, cval)
                    cblk.instrs.append(Return(value=v))
                terminated = True

            else:
                raise NotImplementedError(
                    f"Unsupported Python 3.12 opcode '{op}' (offset {ins.offset}) in '{self.spec.name}'"
                )

        if not terminated and bblk.succs:
            fall_lbl = bblk.succs[0]
            cblk.instrs.append(Jump(target=fall_lbl))
            self.edge_stacks[(lbl, fall_lbl)] = list(stack)

    def _lift_call(self, cblk: CIRBlock, stack: list[StackItem], argc: int) -> None:
        pos_args = [self._pop_ssa(stack, "CALL") for _ in range(argc)]
        pos_args.reverse()
        slot1 = stack.pop()
        slot0 = stack.pop()

        if isinstance(slot0, StackMethod):
            if not isinstance(slot1, StackSSA):
                raise RuntimeError(f"Expected receiver SSA value for method '{slot0.method}'")
            receiver = slot1.value
            if slot0.method == "append":
                if len(pos_args) != 1:
                    raise TypeError("list.append() takes exactly one argument")
                cblk.instrs.append(ListAppend(lst=receiver, value=pos_args[0]))
                stack.append(StackSSA(self.emit_const(cblk, None)))
                return
            if slot0.method == "pop":
                if len(pos_args) != 0:
                    raise TypeError("list.pop() currently supports 0 arguments")
                res = self.new_val("pop")
                cblk.instrs.append(ListPop(result=res, lst=receiver))
                stack.append(StackSSA(res))
                return
            raise NotImplementedError(f"Unsupported method call '.{slot0.method}()'")

        if isinstance(slot0, StackNull):
            callee_item = slot1
            call_args = pos_args
        else:
            callee_item = slot0
            if not isinstance(slot1, StackSSA):
                raise RuntimeError(f"Expected SSA first argument in CALL, got {slot1!r}")
            call_args = [slot1.value] + pos_args

        if not isinstance(callee_item, StackCallable):
            raise NotImplementedError(f"Indirect/dynamic call to {callee_item!r} not supported yet")

        fname = callee_item.name
        if fname == "range":
            if len(call_args) == 1:
                start = self.emit_const(cblk, 0)
                stop = call_args[0]
                step = self.emit_const(cblk, 1)
            elif len(call_args) == 2:
                start, stop = call_args
                step = self.emit_const(cblk, 1)
            elif len(call_args) == 3:
                start, stop, step = call_args
            else:
                raise TypeError(f"range() expects 1..3 arguments, got {len(call_args)}")
            stack.append(StackRange(start=start, stop=stop, step=step))
            return

        if fname in BUILTINS:
            res = self.new_val(fname)
            cblk.instrs.append(BuiltinCall(result=res, name=fname, args=call_args))
            stack.append(StackSSA(res))
            return

        res = self.new_val("call")
        cblk.instrs.append(Call(result=res, callee=fname, args=call_args))
        stack.append(StackSSA(res))

    @staticmethod
    def _pop_ssa(stack: list[StackItem], op: str) -> Value:
        if not stack:
            raise RuntimeError(f"Operand stack underflow at {op}")
        item = stack.pop()
        if not isinstance(item, StackSSA):
            raise RuntimeError(f"Expected SSA value on stack for {op}, got {item!r}")
        return item.value

    def _apply_replacements(self, repl: dict[str, Value]) -> None:
        def resolve(v: Value) -> Value:
            while v.name in repl:
                v = repl[v.name]
            return v

        for cblk in self.cir_blocks.values():
            for phi in cblk.phis:
                phi.incoming = [(lbl, resolve(v)) for lbl, v in phi.incoming]
            for ins in cblk.instrs:
                if isinstance(ins, StoreLocal):
                    ins.value = resolve(ins.value)
                elif isinstance(ins, BinOp):
                    ins.lhs = resolve(ins.lhs)
                    ins.rhs = resolve(ins.rhs)
                elif isinstance(ins, UnaryOp):
                    ins.operand = resolve(ins.operand)
                elif isinstance(ins, Compare):
                    ins.lhs = resolve(ins.lhs)
                    ins.rhs = resolve(ins.rhs)
                elif isinstance(ins, Call):
                    ins.args = [resolve(a) for a in ins.args]
                elif isinstance(ins, BuiltinCall):
                    ins.args = [resolve(a) for a in ins.args]
                elif isinstance(ins, ListNew):
                    ins.items = [resolve(x) for x in ins.items]
                elif isinstance(ins, ListGet):
                    ins.lst = resolve(ins.lst)
                    ins.index = resolve(ins.index)
                elif isinstance(ins, ListSet):
                    ins.lst = resolve(ins.lst)
                    ins.index = resolve(ins.index)
                    ins.value = resolve(ins.value)
                elif isinstance(ins, ListAppend):
                    ins.lst = resolve(ins.lst)
                    ins.value = resolve(ins.value)
                elif isinstance(ins, ListPop):
                    ins.lst = resolve(ins.lst)
                elif isinstance(ins, FormatValue):
                    ins.value = resolve(ins.value)
                    if ins.fmt_spec is not None:
                        ins.fmt_spec = resolve(ins.fmt_spec)
                elif isinstance(ins, BuildString):
                    ins.parts = [resolve(p) for p in ins.parts]
                elif isinstance(ins, RangeIterInit):
                    ins.start = resolve(ins.start)
                    ins.stop = resolve(ins.stop)
                    ins.step = resolve(ins.step)
                elif isinstance(ins, ListIterInit):
                    ins.lst = resolve(ins.lst)
                elif isinstance(ins, ForIterBranch):
                    ins.iterator = resolve(ins.iterator)
                elif isinstance(ins, Branch):
                    ins.cond = resolve(ins.cond)
                elif isinstance(ins, Return) and ins.value is not None:
                    ins.value = resolve(ins.value)


def lift_function(spec: FunctionSpec, module: CIRModule) -> CIRFunction:
    return FunctionLifter(spec, module).lift()
