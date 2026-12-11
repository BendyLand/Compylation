"""Whole-program fixed-point type inference over Compylation SSA IR (CIR)."""

from __future__ import annotations

from .ir import (
    BinOp,
    Branch,
    BuildString,
    BuiltinCall,
    CIRFunction,
    CIRModule,
    Call,
    Compare,
    Const,
    ForIterBranch,
    FormatValue,
    Instr,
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
)
from .types import (
    BOOL,
    CPTR,
    FLOAT,
    INT,
    RANGE_ITER,
    STR,
    UNKNOWN,
    VOID,
    CompType,
    ListIterType,
    ListType,
    unify_types,
)


def infer_module_types(module: CIRModule, max_iters: int = 64) -> CIRModule:
    """Run interprocedural and intraprocedural fixed-point type inference."""
    # Seed local types from parameter annotations
    for fn in module.functions.values():
        for p in fn.param_names:
            pt = fn.param_types.get(p, UNKNOWN)
            if pt != UNKNOWN:
                fn.local_types[p] = unify_types(fn.local_types.get(p, UNKNOWN), pt)

    for _ in range(max_iters):
        changed = False
        for fn in module.functions.values():
            if _infer_function_step(fn, module):
                changed = True
        if not changed:
            break

    # Final validation & default resolution for void/unused slots
    for fn in module.functions.values():
        if fn.return_type == UNKNOWN:
            fn.return_type = VOID
        for p in fn.param_names:
            if not fn.param_types.get(p, UNKNOWN).is_concrete():
                raise TypeError(
                    f"Could not infer concrete type for parameter '{p}' of function '{fn.name}'. "
                    f"Add a type annotation or call '{fn.name}' with concrete arguments."
                )
        for slot, ty in list(fn.local_types.items()):
            if ty == UNKNOWN:
                # Unused or comprehension-saved temporary slot that was never written before clear
                fn.local_types[slot] = INT

    return module


def _update_type(current: CompType, candidate: CompType) -> tuple[CompType, bool]:
    if candidate == UNKNOWN:
        return current, False
    merged = unify_types(current, candidate)
    return merged, (merged != current)


def _infer_function_step(fn: CIRFunction, module: CIRModule) -> bool:
    changed = False

    # Keep local slot types synced with parameter types
    for p in fn.param_names:
        pt = fn.param_types.get(p, UNKNOWN)
        if pt != UNKNOWN:
            new_lt, c = _update_type(fn.local_types.get(p, UNKNOWN), pt)
            fn.local_types[p] = new_lt
            changed = changed or c

    # Track which SSA values came directly from LoadLocal so container element mutations
    # (`xs = []; xs.append(1)`) propagate back to the local slot and original ListNew.
    val_to_slot: dict[str, str] = {}

    for blk in fn.blocks:
        for phi in blk.phis:
            phi_ty = phi.result.ty
            for _, inc_v in phi.incoming:
                phi_ty, c = _update_type(phi_ty, inc_v.ty)
                changed = changed or c
            phi.result.ty = phi_ty

        for ins in blk.instrs:
            changed = _infer_instr(ins, fn, module, val_to_slot) or changed

    return changed


def _infer_instr(
    ins: Instr,
    fn: CIRFunction,
    module: CIRModule,
    val_to_slot: dict[str, str],
) -> bool:
    changed = False

    if isinstance(ins, Const):
        return False

    elif isinstance(ins, LoadLocal):
        val_to_slot[ins.result.name] = ins.slot
        slot_ty = fn.local_types.get(ins.slot, UNKNOWN)
        ins.result.ty, c = _update_type(ins.result.ty, slot_ty)
        return c

    elif isinstance(ins, StoreLocal):
        cur_slot_ty = fn.local_types.get(ins.slot, UNKNOWN)
        new_slot_ty, c1 = _update_type(cur_slot_ty, ins.value.ty)
        fn.local_types[ins.slot] = new_slot_ty
        changed = changed or c1
        # Back-propagate concrete container element type onto an empty ListNew (`xs = []`)
        if isinstance(new_slot_ty, ListType) and new_slot_ty.is_concrete():
            if isinstance(ins.value.ty, ListType) and not ins.value.ty.is_concrete():
                ins.value.ty, c2 = _update_type(ins.value.ty, new_slot_ty)
                changed = changed or c2
        return changed

    elif isinstance(ins, BinOp):
        lt, rt = ins.lhs.ty, ins.rhs.ty
        if lt == UNKNOWN or rt == UNKNOWN:
            return False

        out_ty: CompType = UNKNOWN
        if ins.op == "/":
            out_ty = FLOAT
        elif ins.op == "+" and lt == STR and rt == STR:
            out_ty = STR
        elif ins.op == "*" and ((lt == STR and rt == INT) or (lt == INT and rt == STR)):
            out_ty = STR
        elif ins.op == "+" and isinstance(lt, ListType) and isinstance(rt, ListType):
            out_ty = unify_types(lt, rt)
        elif ins.op == "*" and isinstance(lt, ListType) and rt in (INT, BOOL):
            out_ty = lt
        elif ins.op == "*" and lt in (INT, BOOL) and isinstance(rt, ListType):
            out_ty = rt
        elif ins.op in ("<<", ">>", "&", "|", "^"):
            out_ty = INT
        else:
            # Standard numeric binary operations ('+', '-', '*', '//', '%', '**')
            joined = unify_types(lt, rt)
            out_ty = INT if joined == BOOL else joined

        ins.result.ty, c = _update_type(ins.result.ty, out_ty)
        return c

    elif isinstance(ins, UnaryOp):
        ot = ins.operand.ty
        if ins.op == "not":
            ins.result.ty, c = _update_type(ins.result.ty, BOOL)
            return c
        if ins.op == "~":
            ins.result.ty, c = _update_type(ins.result.ty, INT)
            return c
        if ot == UNKNOWN:
            return False
        out_ty = INT if ot == BOOL else ot
        ins.result.ty, c = _update_type(ins.result.ty, out_ty)
        return c

    elif isinstance(ins, Compare):
        ins.result.ty, c = _update_type(ins.result.ty, BOOL)
        return c

    elif isinstance(ins, ListNew):
        elem_ty: CompType = UNKNOWN
        for item in ins.items:
            if item.ty != UNKNOWN:
                elem_ty = unify_types(elem_ty, item.ty)
        cand = ListType(elem_ty)
        ins.result.ty, c = _update_type(ins.result.ty, cand)
        return c

    elif isinstance(ins, ListGet):
        ct = ins.lst.ty
        if isinstance(ct, ListType) and ct.elem != UNKNOWN:
            ins.result.ty, c = _update_type(ins.result.ty, ct.elem)
            return c
        if ct == STR:
            ins.result.ty, c = _update_type(ins.result.ty, STR)
            return c
        return False

    elif isinstance(ins, (ListAppend, ListSet)):
        val_ty = ins.value.ty
        if val_ty != UNKNOWN:
            new_list_ty, c1 = _update_type(ins.lst.ty, ListType(val_ty))
            ins.lst.ty = new_list_ty
            changed = changed or c1
            slot = val_to_slot.get(ins.lst.name)
            if slot is not None:
                fn.local_types[slot], c2 = _update_type(fn.local_types.get(slot, UNKNOWN), new_list_ty)
                changed = changed or c2
        return changed

    elif isinstance(ins, ListPop):
        if isinstance(ins.lst.ty, ListType) and ins.lst.ty.elem != UNKNOWN:
            ins.result.ty, c = _update_type(ins.result.ty, ins.lst.ty.elem)
            return c
        return False

    elif isinstance(ins, (FormatValue, BuildString)):
        ins.result.ty, c = _update_type(ins.result.ty, STR)
        return c

    elif isinstance(ins, RangeIterInit):
        ins.result.ty, c = _update_type(ins.result.ty, RANGE_ITER)
        return c

    elif isinstance(ins, ListIterInit):
        if isinstance(ins.lst.ty, ListType):
            ins.result.ty, c = _update_type(ins.result.ty, ListIterType(ins.lst.ty.elem))
            return c
        return False

    elif isinstance(ins, ForIterBranch):
        it_ty = ins.iterator.ty
        if it_ty == RANGE_ITER:
            ins.result.ty, c = _update_type(ins.result.ty, INT)
            return c
        if isinstance(it_ty, ListIterType) and it_ty.elem != UNKNOWN:
            ins.result.ty, c = _update_type(ins.result.ty, it_ty.elem)
            return c
        return False

    elif isinstance(ins, BuiltinCall):
        b = ins.name
        out: CompType = UNKNOWN
        if b == "print":
            out = VOID
        elif b in ("len", "int", "ord"):
            out = INT
        elif b == "float":
            out = FLOAT
        elif b == "bool":
            out = BOOL
        elif b in ("str", "chr"):
            out = STR
        elif b == "c_ptr":
            out = CPTR
        elif b == "abs" and ins.args:
            at = ins.args[0].ty
            if at != UNKNOWN:
                out = FLOAT if at == FLOAT else INT
        elif b in ("min", "max") and ins.args:
            acc: CompType = UNKNOWN
            for a in ins.args:
                if a.ty == UNKNOWN:
                    acc = UNKNOWN
                    break
                acc = unify_types(acc, a.ty)
            out = acc
        if out != UNKNOWN:
            ins.result.ty, c = _update_type(ins.result.ty, out)
            return c
        return False

    elif isinstance(ins, Call):
        if ins.callee in module.externs:
            ext = module.externs[ins.callee]
            # Back-propagate concrete list parameter types to empty list args if needed
            for arg_v, ext_pt in zip(ins.args, ext.param_types):
                if isinstance(ext_pt, ListType) and isinstance(arg_v.ty, ListType) and not arg_v.ty.is_concrete():
                    arg_v.ty, c_arg = _update_type(arg_v.ty, ext_pt)
                    changed = changed or c_arg
                    slot = val_to_slot.get(arg_v.name)
                    if slot is not None:
                        fn.local_types[slot], c_s = _update_type(fn.local_types.get(slot, UNKNOWN), ext_pt)
                        changed = changed or c_s
            ins.result.ty, c = _update_type(ins.result.ty, ext.return_type)
            return changed or c

        if ins.callee in module.functions:
            target = module.functions[ins.callee]
            for arg_v, p_name in zip(ins.args, target.param_names):
                if arg_v.ty != UNKNOWN:
                    cur_pt = target.param_types.get(p_name, UNKNOWN)
                    new_pt, c_p = _update_type(cur_pt, arg_v.ty)
                    target.param_types[p_name] = new_pt
                    changed = changed or c_p
            if target.return_type != UNKNOWN:
                ins.result.ty, c_r = _update_type(ins.result.ty, target.return_type)
                changed = changed or c_r
            return changed

        raise NameError(f"Call to undefined function '{ins.callee}' in '{fn.name}'")

    elif isinstance(ins, Return):
        ret_cand = VOID if ins.value is None else ins.value.ty
        if ret_cand != UNKNOWN:
            fn.return_type, c = _update_type(fn.return_type, ret_cand)
            return c
        return False

    elif isinstance(ins, Branch):
        return False

    return False
