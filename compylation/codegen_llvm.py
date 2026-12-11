"""LLVM 18 Textual IR Code Generator for Compylation.

Lowers typed CIRModule into standalone LLVM 18 opaque-pointer IR (`.ll`)
ready for optimization (`opt` / `clang -O2`) and direct native linking with C files.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field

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
from .types import (
    BOOL,
    CPTR,
    FLOAT,
    INT,
    RANGE_ITER,
    STR,
    VOID,
    CompType,
    ListIterType,
    ListType,
    unify_types,
)


def float_to_llvm_hex(val: float) -> str:
    """Encode a Python float as an exact IEEE-754 64-bit hex literal for LLVM IR."""
    bits = struct.pack(">d", float(val)).hex().upper()
    return f"0x{bits}"


def escape_llvm_c_string(s: str) -> tuple[str, int]:
    """Encode a UTF-8 string + NUL terminator for an LLVM `[N x i8] c"..."` constant."""
    raw = s.encode("utf-8") + b"\x00"
    parts: list[str] = []
    for b in raw:
        if 32 <= b < 127 and b not in (34, 92):  # printable ASCII except '"' and '\'
            parts.append(chr(b))
        else:
            parts.append(f"\\{b:02X}")
    return "".join(parts), len(raw)


def llvm_zero_value(ty: CompType) -> str:
    lty = ty.llvm_type()
    if lty == "i64":
        return "0"
    if lty == "double":
        return "0.0"
    if lty == "i1":
        return "false"
    if lty == "ptr":
        return "null"
    raise ValueError(f"No zero initializer for LLVM type {lty}")


@dataclass
class ModuleCodegenContext:
    module: CIRModule
    emit_c_main: bool = True
    string_pool: dict[str, tuple[str, int]] = field(default_factory=dict)

    def intern_string(self, s: str) -> str:
        """Return global symbol name (`@.str.N`) for a string literal."""
        if s in self.string_pool:
            return self.string_pool[s][0]
        idx = len(self.string_pool)
        sym = f"@.str.{idx}"
        _, byte_len = escape_llvm_c_string(s)
        self.string_pool[s] = (sym, byte_len)
        return sym


class LLVMCodeGenerator:
    def __init__(self, module: CIRModule, emit_c_main: bool = True) -> None:
        self.ctx = ModuleCodegenContext(module=module, emit_c_main=emit_c_main)

    def generate(self) -> str:
        mod = self.ctx.module
        fn_sections: list[str] = []

        for fn in mod.functions.values():
            fn_sections.append(FunctionCodegen(self.ctx, fn).emit())

        lines: list[str] = [
            f"; ModuleID = '{mod.name}'",
            f'source_filename = "{mod.name}.py"',
            "",
            "%RangeIter = type { i64, i64, i64 }",
            "%ListIter = type { ptr, i64 }",
            "",
            "; --- Compylation Minimal C Runtime Declarations ---",
            "declare ptr @comp_list_new(i64)",
            "declare i64 @comp_list_len(ptr)",
            "declare ptr @comp_list_data(ptr)",
            "declare void @comp_list_append_i64(ptr, i64)",
            "declare void @comp_list_append_f64(ptr, double)",
            "declare void @comp_list_append_ptr(ptr, ptr)",
            "declare i64 @comp_list_get_i64(ptr, i64)",
            "declare double @comp_list_get_f64(ptr, i64)",
            "declare ptr @comp_list_get_ptr(ptr, i64)",
            "declare void @comp_list_set_i64(ptr, i64, i64)",
            "declare void @comp_list_set_f64(ptr, i64, double)",
            "declare void @comp_list_set_ptr(ptr, i64, ptr)",
            "declare i64 @comp_list_pop_i64(ptr)",
            "declare double @comp_list_pop_f64(ptr)",
            "declare ptr @comp_list_pop_ptr(ptr)",
            "declare ptr @comp_list_concat(ptr, ptr)",
            "declare ptr @comp_list_repeat(ptr, i64)",
            "declare zeroext i1 @comp_list_contains_i64(ptr, i64)",
            "declare zeroext i1 @comp_list_contains_f64(ptr, double)",
            "declare zeroext i1 @comp_list_contains_str(ptr, ptr)",
            "",
            "declare i64 @comp_str_len(ptr)",
            "declare ptr @comp_str_concat(ptr, ptr)",
            "declare ptr @comp_str_repeat(ptr, i64)",
            "declare ptr @comp_str_get(ptr, i64)",
            "declare zeroext i1 @comp_str_eq(ptr, ptr)",
            "declare i64 @comp_str_cmp(ptr, ptr)",
            "declare zeroext i1 @comp_str_contains(ptr, ptr)",
            "declare ptr @comp_fmt_i64(i64, ptr)",
            "declare ptr @comp_fmt_f64(double, ptr)",
            "declare ptr @comp_fmt_bool(i1 zeroext)",
            "declare ptr @comp_fmt_str(ptr, ptr)",
            "declare i64 @comp_str_to_i64(ptr)",
            "declare double @comp_str_to_f64(ptr)",
            "declare i64 @comp_ord(ptr)",
            "declare ptr @comp_chr(i64)",
            "",
            "declare i64 @comp_floordiv_i64(i64, i64)",
            "declare i64 @comp_mod_i64(i64, i64)",
            "declare i64 @comp_pow_i64(i64, i64)",
            "declare double @comp_floordiv_f64(double, double)",
            "declare double @comp_mod_f64(double, double)",
            "declare double @llvm.pow.f64(double, double)",
            "declare double @llvm.fabs.f64(double)",
            "",
            "declare void @comp_print_i64(i64)",
            "declare void @comp_print_f64(double)",
            "declare void @comp_print_bool(i1 zeroext)",
            "declare void @comp_print_str(ptr)",
            "declare void @comp_print_list_i64(ptr)",
            "declare void @comp_print_list_f64(ptr)",
            "declare void @comp_print_list_bool(ptr)",
            "declare void @comp_print_list_str(ptr)",
            "declare void @comp_print_space()",
            "declare void @comp_print_newline()",
            "",
        ]

        if mod.externs:
            lines.append("; --- @extern_c Linked C Function Declarations ---")
            for ext in mod.externs.values():
                lines.append(self._emit_extern_decl(ext))
            lines.append("")

        if self.ctx.string_pool:
            lines.append("; --- Interned String Constants ---")
            for raw_str, (sym, byte_len) in self.ctx.string_pool.items():
                escaped, _ = escape_llvm_c_string(raw_str)
                lines.append(
                    f'{sym} = private unnamed_addr constant [{byte_len} x i8] c"{escaped}", align 1'
                )
            lines.append("")

        lines.extend(fn_sections)

        # Emit C ABI `@export_c` wrappers for exported Python functions
        for fn in mod.functions.values():
            if fn.export_c_name:
                lines.append(self._emit_export_c_wrapper(fn))

        # Emit C `main` entry point if requested and `main` exists
        if self.ctx.emit_c_main and mod.entry_function and mod.entry_function in mod.functions:
            entry_fn = mod.functions[mod.entry_function]
            lines.append(self._emit_c_main(entry_fn))

        return "\n".join(lines) + "\n"

    def _emit_extern_decl(self, ext: ExternFunction) -> str:
        ret_llvm = ext.return_type.c_abi_llvm_type()
        if ext.return_type == BOOL:
            ret_llvm = "zeroext i1"
        params_llvm: list[str] = []
        for pt in ext.param_types:
            if pt == BOOL:
                params_llvm.append("i1 zeroext")
            else:
                params_llvm.append(pt.c_abi_llvm_type())
        return f"declare {ret_llvm} @{ext.c_name}({', '.join(params_llvm)})"

    def _emit_export_c_wrapper(self, fn: CIRFunction) -> str:
        c_sym = fn.export_c_name
        assert c_sym is not None
        ret_ty = fn.return_type.llvm_type()
        param_defs: list[str] = []
        call_args: list[str] = []
        for p in fn.param_names:
            pt = fn.param_types[p].llvm_type()
            param_defs.append(f"{pt} %arg.{p}")
            call_args.append(f"{pt} %arg.{p}")

        body: list[str] = [
            f"; @export_c wrapper exposing Python '{fn.name}' as C symbol '{c_sym}'",
            f"define {ret_ty} @{c_sym}({', '.join(param_defs)}) {{",
            "entry:",
        ]
        if ret_ty == "void":
            body.append(f"  call void @__py_{fn.name}({', '.join(call_args)})")
            body.append("  ret void")
        else:
            body.append(f"  %r = call {ret_ty} @__py_{fn.name}({', '.join(call_args)})")
            body.append(f"  ret {ret_ty} %r")
        body.append("}\n")
        return "\n".join(body)

    def _emit_c_main(self, entry_fn: CIRFunction) -> str:
        lines = [
            "; Native C ABI entry point",
            "define i32 @main(i32 %argc, ptr %argv) {",
            "entry:",
        ]
        if entry_fn.return_type == INT:
            lines.append(f"  %rc64 = call i64 @__py_{entry_fn.name}()")
            lines.append("  %rc32 = trunc i64 %rc64 to i32")
            lines.append("  ret i32 %rc32")
        elif entry_fn.return_type == BOOL:
            lines.append(f"  %rc1 = call i1 @__py_{entry_fn.name}()")
            lines.append("  %rc32 = zext i1 %rc1 to i32")
            lines.append("  ret i32 %rc32")
        else:
            ret_llvm = entry_fn.return_type.llvm_type()
            if ret_llvm == "void":
                lines.append(f"  call void @__py_{entry_fn.name}()")
            else:
                lines.append(f"  %_unused = call {ret_llvm} @__py_{entry_fn.name}()")
            lines.append("  ret i32 0")
        lines.append("}\n")
        return "\n".join(lines)


class FunctionCodegen:
    def __init__(self, ctx: ModuleCodegenContext, fn: CIRFunction) -> None:
        self.ctx = ctx
        self.fn = fn
        self._tmp_counter = 0
        self.val_reg: dict[str, str] = {}
        # Maps (src_cir_lbl, dst_cir_lbl) -> actual LLVM block label jumping to dst
        self.edge_llvm_pred: dict[tuple[str, str], str] = {}
        # Maps (src_cir_lbl, dst_cir_lbl, val_name) -> coerced LLVM register for Phi incoming
        self.phi_edge_reg: dict[tuple[str, str, str], str] = {}

    def tmp(self, prefix: str = "t") -> str:
        name = f"%{prefix}.{self._tmp_counter}"
        self._tmp_counter += 1
        return name

    def llvm_lbl(self, cir_lbl: str) -> str:
        return f"bb.{cir_lbl}"

    def emit(self) -> str:
        fn = self.fn
        ret_llvm = fn.return_type.llvm_type()
        params_sig = ", ".join(
            f"{fn.param_types[p].llvm_type()} %arg.{p}" for p in fn.param_names
        )

        # Pre-index destination block Phis so outgoing edges can coerce types before jumping
        phis_by_dst: dict[str, list[Phi]] = {b.label: b.phis for b in fn.blocks if b.phis}

        # Pre-assign registers for all Phi results so instructions referencing them
        # (including across loop backedges) know their register names immediately
        for blk in fn.blocks:
            for phi in blk.phis:
                self.val_reg[phi.result.name] = f"%phi.{phi.result.name}"

        prologue: list[str] = [
            f"define {ret_llvm} @__py_{fn.name}({params_sig}) {{",
            "fn_prologue:",
        ]

        # Allocate stack slots for all Python local variables (`mem2reg` promotes these to SSA)
        for slot, ty in fn.local_types.items():
            if ty == VOID:
                continue
            lty = ty.llvm_type()
            prologue.append(f"  %loc.{slot} = alloca {lty}")
            if slot in fn.param_names:
                param_ty = fn.param_types[slot]
                if param_ty == ty:
                    prologue.append(f"  store {lty} %arg.{slot}, ptr %loc.{slot}")
                else:
                    # Parameter widened locally (e.g. param `int`, local reassigned `float`)
                    conv_lines: list[str] = []
                    widened = self._coerce_reg(f"%arg.{slot}", param_ty, ty, conv_lines)
                    prologue.extend(conv_lines)
                    prologue.append(f"  store {lty} {widened}, ptr %loc.{slot}")
            else:
                prologue.append(f"  store {lty} {llvm_zero_value(ty)}, ptr %loc.{slot}")

        # Pre-allocate stack iterator structs in prologue so loop headers never grow the stack
        for blk in fn.blocks:
            for ins in blk.instrs:
                if isinstance(ins, RangeIterInit):
                    reg = f"%riter.{ins.result.name}"
                    prologue.append(f"  {reg} = alloca %RangeIter")
                    self.val_reg[ins.result.name] = reg
                elif isinstance(ins, ListIterInit):
                    reg = f"%liter.{ins.result.name}"
                    prologue.append(f"  {reg} = alloca %ListIter")
                    self.val_reg[ins.result.name] = reg

        first_lbl = self.llvm_lbl(fn.blocks[0].label)
        prologue.append(f"  br label %{first_lbl}")

        # First pass: emit body instructions & terminators for every CIR block
        block_headers: dict[str, str] = {}
        block_bodies: dict[str, list[str]] = {}
        extra_blocks: dict[str, list[str]] = {}

        for blk in fn.blocks:
            block_headers[blk.label] = f"{self.llvm_lbl(blk.label)}:"
            body_lines: list[str] = []
            extra_lines: list[str] = []
            self._emit_block_instrs(blk, body_lines, extra_lines, phis_by_dst)
            block_bodies[blk.label] = body_lines
            extra_blocks[blk.label] = extra_lines

        # Second pass: assemble final function with resolved Phi predecessor labels & coerced regs
        out: list[str] = list(prologue)
        for blk in fn.blocks:
            out.append(block_headers[blk.label])
            for phi in blk.phis:
                pty = phi.result.ty.llvm_type()
                preg = self.val_reg[phi.result.name]
                inc_parts: list[str] = []
                for pred_cir_lbl, inc_val in phi.incoming:
                    actual_llvm_pred = self.edge_llvm_pred[(pred_cir_lbl, blk.label)]
                    ireg = self.phi_edge_reg.get(
                        (pred_cir_lbl, blk.label, inc_val.name),
                        self.val_reg[inc_val.name],
                    )
                    inc_parts.append(f"[ {ireg}, %{actual_llvm_pred} ]")
                out.append(f"  {preg} = phi {pty} {', '.join(inc_parts)}")
            out.extend(block_bodies[blk.label])
            out.extend(extra_blocks[blk.label])

        out.append("}\n")
        return "\n".join(out)

    def _prepare_phi_edge(
        self,
        src_cir_lbl: str,
        dst_cir_lbl: str,
        actual_llvm_pred: str,
        phis_by_dst: dict[str, list[Phi]],
        lines: list[str],
    ) -> None:
        self.edge_llvm_pred[(src_cir_lbl, dst_cir_lbl)] = actual_llvm_pred
        for phi in phis_by_dst.get(dst_cir_lbl, []):
            for pred_lbl, inc_v in phi.incoming:
                if pred_lbl == src_cir_lbl:
                    raw_reg = self.val_reg[inc_v.name]
                    coerced = self._coerce_reg(raw_reg, inc_v.ty, phi.result.ty, lines)
                    self.phi_edge_reg[(src_cir_lbl, dst_cir_lbl, inc_v.name)] = coerced

    def _coerce_reg(
        self, reg: str, src_ty: CompType, dst_ty: CompType, lines: list[str]
    ) -> str:
        if src_ty == dst_ty:
            return reg
        if src_ty == BOOL and dst_ty == INT:
            r = self.tmp("b2i")
            lines.append(f"  {r} = zext i1 {reg} to i64")
            return r
        if src_ty == BOOL and dst_ty == FLOAT:
            r = self.tmp("b2f")
            lines.append(f"  {r} = uitofp i1 {reg} to double")
            return r
        if src_ty == INT and dst_ty == FLOAT:
            r = self.tmp("i2f")
            lines.append(f"  {r} = sitofp i64 {reg} to double")
            return r
        if src_ty == VOID and dst_ty.llvm_type() == "ptr":
            return "null"
        return reg

    def _truthy_reg(self, val: Value, lines: list[str]) -> str:
        reg = self.val_reg[val.name]
        ty = val.ty
        if ty == BOOL:
            return reg
        if ty == INT:
            r = self.tmp("nz")
            lines.append(f"  {r} = icmp ne i64 {reg}, 0")
            return r
        if ty == FLOAT:
            r = self.tmp("fnz")
            lines.append(f"  {r} = fcmp une double {reg}, 0.0")
            return r
        if ty == STR:
            slen = self.tmp("slen")
            r = self.tmp("snz")
            lines.append(f"  {slen} = call i64 @comp_str_len(ptr {reg})")
            lines.append(f"  {r} = icmp ne i64 {slen}, 0")
            return r
        if isinstance(ty, ListType):
            llen = self.tmp("llen")
            r = self.tmp("lnz")
            lines.append(f"  {llen} = call i64 @comp_list_len(ptr {reg})")
            lines.append(f"  {r} = icmp ne i64 {llen}, 0")
            return r
        if ty == CPTR:
            r = self.tmp("pnz")
            lines.append(f"  {r} = icmp ne ptr {reg}, null")
            return r
        if ty == VOID:
            return "false"
        raise TypeError(f"Cannot test truthiness of type {ty}")

    def _emit_block_instrs(
        self,
        blk: CIRBlock,
        lines: list[str],
        extra_blocks: list[str],
        phis_by_dst: dict[str, list[Phi]],
    ) -> None:
        cur_llvm_lbl = self.llvm_lbl(blk.label)

        for ins in blk.instrs:
            if isinstance(ins, Const):
                if ins.value is None:
                    self.val_reg[ins.result.name] = "null"
                elif isinstance(ins.value, bool):
                    self.val_reg[ins.result.name] = "true" if ins.value else "false"
                elif isinstance(ins.value, int):
                    self.val_reg[ins.result.name] = str(ins.value)
                elif isinstance(ins.value, float):
                    self.val_reg[ins.result.name] = float_to_llvm_hex(ins.value)
                elif isinstance(ins.value, str):
                    sym = self.ctx.intern_string(ins.value)
                    self.val_reg[ins.result.name] = sym

            elif isinstance(ins, LoadLocal):
                slot_ty = self.fn.local_types[ins.slot]
                if slot_ty == VOID:
                    self.val_reg[ins.result.name] = "null"
                else:
                    r = self.tmp(ins.slot)
                    lines.append(f"  {r} = load {slot_ty.llvm_type()}, ptr %loc.{ins.slot}")
                    self.val_reg[ins.result.name] = r

            elif isinstance(ins, StoreLocal):
                slot_ty = self.fn.local_types[ins.slot]
                if slot_ty != VOID:
                    vreg = self._coerce_reg(
                        self.val_reg[ins.value.name], ins.value.ty, slot_ty, lines
                    )
                    lines.append(f"  store {slot_ty.llvm_type()} {vreg}, ptr %loc.{ins.slot}")

            elif isinstance(ins, BinOp):
                self.val_reg[ins.result.name] = self._emit_binop(ins, lines)

            elif isinstance(ins, UnaryOp):
                self.val_reg[ins.result.name] = self._emit_unary(ins, lines)

            elif isinstance(ins, Compare):
                self.val_reg[ins.result.name] = self._emit_compare(ins, lines)

            elif isinstance(ins, ListNew):
                cap = max(len(ins.items), 4)
                lreg = self.tmp("list")
                lines.append(f"  {lreg} = call ptr @comp_list_new(i64 {cap})")
                assert isinstance(ins.result.ty, ListType)
                elem_ty = ins.result.ty.elem
                for item in ins.items:
                    self._emit_list_append(lreg, elem_ty, item, lines)
                self.val_reg[ins.result.name] = lreg

            elif isinstance(ins, ListAppend):
                lreg = self.val_reg[ins.lst.name]
                assert isinstance(ins.lst.ty, ListType)
                self._emit_list_append(lreg, ins.lst.ty.elem, ins.value, lines)

            elif isinstance(ins, ListGet):
                creg = self.val_reg[ins.lst.name]
                ireg = self._coerce_reg(self.val_reg[ins.index.name], ins.index.ty, INT, lines)
                if ins.lst.ty == STR:
                    r = self.tmp("ch")
                    lines.append(f"  {r} = call ptr @comp_str_get(ptr {creg}, i64 {ireg})")
                    self.val_reg[ins.result.name] = r
                elif isinstance(ins.lst.ty, ListType):
                    self.val_reg[ins.result.name] = self._emit_list_get(
                        creg, ins.lst.ty.elem, ireg, lines
                    )
                else:
                    raise TypeError(f"Unsupported subscript container type: {ins.lst.ty}")

            elif isinstance(ins, ListSet):
                lreg = self.val_reg[ins.lst.name]
                ireg = self._coerce_reg(self.val_reg[ins.index.name], ins.index.ty, INT, lines)
                assert isinstance(ins.lst.ty, ListType)
                elem_ty = ins.lst.ty.elem
                vreg = self._coerce_reg(self.val_reg[ins.value.name], ins.value.ty, elem_ty, lines)
                if elem_ty == FLOAT:
                    lines.append(f"  call void @comp_list_set_f64(ptr {lreg}, i64 {ireg}, double {vreg})")
                elif elem_ty == BOOL:
                    ext = self.tmp("bext")
                    lines.append(f"  {ext} = zext i1 {vreg} to i64")
                    lines.append(f"  call void @comp_list_set_i64(ptr {lreg}, i64 {ireg}, i64 {ext})")
                elif elem_ty == INT:
                    lines.append(f"  call void @comp_list_set_i64(ptr {lreg}, i64 {ireg}, i64 {vreg})")
                else:
                    lines.append(f"  call void @comp_list_set_ptr(ptr {lreg}, i64 {ireg}, ptr {vreg})")

            elif isinstance(ins, ListPop):
                lreg = self.val_reg[ins.lst.name]
                assert isinstance(ins.lst.ty, ListType)
                elem_ty = ins.lst.ty.elem
                r = self.tmp("pop")
                if elem_ty == FLOAT:
                    lines.append(f"  {r} = call double @comp_list_pop_f64(ptr {lreg})")
                elif elem_ty == BOOL:
                    raw = self.tmp("popraw")
                    lines.append(f"  {raw} = call i64 @comp_list_pop_i64(ptr {lreg})")
                    lines.append(f"  {r} = icmp ne i64 {raw}, 0")
                elif elem_ty == INT:
                    lines.append(f"  {r} = call i64 @comp_list_pop_i64(ptr {lreg})")
                else:
                    lines.append(f"  {r} = call ptr @comp_list_pop_ptr(ptr {lreg})")
                self.val_reg[ins.result.name] = r

            elif isinstance(ins, FormatValue):
                self.val_reg[ins.result.name] = self._emit_format_val(
                    ins.value, ins.fmt_spec, lines
                )

            elif isinstance(ins, BuildString):
                if not ins.parts:
                    self.val_reg[ins.result.name] = self.ctx.intern_string("")
                else:
                    acc = self.val_reg[ins.parts[0].name]
                    for part in ins.parts[1:]:
                        nxt = self.tmp("cat")
                        lines.append(
                            f"  {nxt} = call ptr @comp_str_concat(ptr {acc}, ptr {self.val_reg[part.name]})"
                        )
                        acc = nxt
                    self.val_reg[ins.result.name] = acc

            elif isinstance(ins, BuiltinCall):
                self.val_reg[ins.result.name] = self._emit_builtin(ins, lines)

            elif isinstance(ins, Call):
                self.val_reg[ins.result.name] = self._emit_call(ins, lines)

            elif isinstance(ins, RangeIterInit):
                it_ptr = self.val_reg[ins.result.name]
                s_reg = self._coerce_reg(self.val_reg[ins.start.name], ins.start.ty, INT, lines)
                e_reg = self._coerce_reg(self.val_reg[ins.stop.name], ins.stop.ty, INT, lines)
                st_reg = self._coerce_reg(self.val_reg[ins.step.name], ins.step.ty, INT, lines)
                p0 = self.tmp("gep")
                p1 = self.tmp("gep")
                p2 = self.tmp("gep")
                lines.append(f"  {p0} = getelementptr inbounds %RangeIter, ptr {it_ptr}, i32 0, i32 0")
                lines.append(f"  {p1} = getelementptr inbounds %RangeIter, ptr {it_ptr}, i32 0, i32 1")
                lines.append(f"  {p2} = getelementptr inbounds %RangeIter, ptr {it_ptr}, i32 0, i32 2")
                lines.append(f"  store i64 {s_reg}, ptr {p0}")
                lines.append(f"  store i64 {e_reg}, ptr {p1}")
                lines.append(f"  store i64 {st_reg}, ptr {p2}")

            elif isinstance(ins, ListIterInit):
                it_ptr = self.val_reg[ins.result.name]
                lreg = self.val_reg[ins.lst.name]
                p0 = self.tmp("gep")
                p1 = self.tmp("gep")
                lines.append(f"  {p0} = getelementptr inbounds %ListIter, ptr {it_ptr}, i32 0, i32 0")
                lines.append(f"  {p1} = getelementptr inbounds %ListIter, ptr {it_ptr}, i32 0, i32 1")
                lines.append(f"  store ptr {lreg}, ptr {p0}")
                lines.append(f"  store i64 0, ptr {p1}")

            elif isinstance(ins, ForIterBranch):
                self._emit_for_iter(
                    blk.label,
                    cur_llvm_lbl,
                    ins,
                    lines,
                    extra_blocks,
                    phis_by_dst,
                )

            elif isinstance(ins, Jump):
                self._prepare_phi_edge(
                    blk.label, ins.target, cur_llvm_lbl, phis_by_dst, lines
                )
                lines.append(f"  br label %{self.llvm_lbl(ins.target)}")

            elif isinstance(ins, Branch):
                if ins.check_none:
                    if ins.cond.ty == VOID:
                        creg = "true"
                    elif ins.cond.ty.llvm_type() == "ptr":
                        creg = self.tmp("isnone")
                        lines.append(f"  {creg} = icmp eq ptr {self.val_reg[ins.cond.name]}, null")
                    else:
                        creg = "false"
                else:
                    creg = self._truthy_reg(ins.cond, lines)

                self._prepare_phi_edge(
                    blk.label, ins.true_target, cur_llvm_lbl, phis_by_dst, lines
                )
                if ins.false_target != ins.true_target:
                    self._prepare_phi_edge(
                        blk.label, ins.false_target, cur_llvm_lbl, phis_by_dst, lines
                    )
                lines.append(
                    f"  br i1 {creg}, label %{self.llvm_lbl(ins.true_target)}, label %{self.llvm_lbl(ins.false_target)}"
                )

            elif isinstance(ins, Return):
                if self.fn.return_type == VOID or ins.value is None:
                    lines.append("  ret void")
                else:
                    rreg = self._coerce_reg(
                        self.val_reg[ins.value.name],
                        ins.value.ty,
                        self.fn.return_type,
                        lines,
                    )
                    lines.append(f"  ret {self.fn.return_type.llvm_type()} {rreg}")

    def _emit_for_iter(
        self,
        cir_lbl: str,
        cur_llvm_lbl: str,
        ins: ForIterBranch,
        lines: list[str],
        extra_blocks: list[str],
        phis_by_dst: dict[str, list[Phi]],
    ) -> None:
        it_ptr = self.val_reg[ins.iterator.name]
        if ins.iterator.ty == RANGE_ITER:
            p_cur = self.tmp("gep")
            p_stop = self.tmp("gep")
            p_step = self.tmp("gep")
            cur = self.tmp("cur")
            stop = self.tmp("stop")
            step = self.tmp("step")
            pos_step = self.tmp("pos")
            cmp_pos = self.tmp("lt")
            cmp_neg = self.tmp("gt")
            has_next = self.tmp("more")
            nxt = self.tmp("nxt")

            lines.append(f"  {p_cur} = getelementptr inbounds %RangeIter, ptr {it_ptr}, i32 0, i32 0")
            lines.append(f"  {p_stop} = getelementptr inbounds %RangeIter, ptr {it_ptr}, i32 0, i32 1")
            lines.append(f"  {p_step} = getelementptr inbounds %RangeIter, ptr {it_ptr}, i32 0, i32 2")
            lines.append(f"  {cur} = load i64, ptr {p_cur}")
            lines.append(f"  {stop} = load i64, ptr {p_stop}")
            lines.append(f"  {step} = load i64, ptr {p_step}")
            lines.append(f"  {pos_step} = icmp sgt i64 {step}, 0")
            lines.append(f"  {cmp_pos} = icmp slt i64 {cur}, {stop}")
            lines.append(f"  {cmp_neg} = icmp sgt i64 {cur}, {stop}")
            lines.append(f"  {has_next} = select i1 {pos_step}, i1 {cmp_pos}, i1 {cmp_neg}")
            lines.append(f"  {nxt} = add i64 {cur}, {step}")
            lines.append(f"  store i64 {nxt}, ptr {p_cur}")

            self.val_reg[ins.result.name] = cur
            self._prepare_phi_edge(cir_lbl, ins.body_target, cur_llvm_lbl, phis_by_dst, lines)
            self._prepare_phi_edge(cir_lbl, ins.exhausted_target, cur_llvm_lbl, phis_by_dst, lines)
            lines.append(
                f"  br i1 {has_next}, label %{self.llvm_lbl(ins.body_target)}, label %{self.llvm_lbl(ins.exhausted_target)}"
            )
            return

        if isinstance(ins.iterator.ty, ListIterType):
            elem_ty = ins.iterator.ty.elem
            p_lst = self.tmp("gep")
            p_idx = self.tmp("gep")
            lptr = self.tmp("lptr")
            idx = self.tmp("idx")
            llen = self.tmp("llen")
            has_next = self.tmp("more")
            fetch_lbl = f"bb.{cir_lbl}.fetch"

            lines.append(f"  {p_lst} = getelementptr inbounds %ListIter, ptr {it_ptr}, i32 0, i32 0")
            lines.append(f"  {p_idx} = getelementptr inbounds %ListIter, ptr {it_ptr}, i32 0, i32 1")
            lines.append(f"  {lptr} = load ptr, ptr {p_lst}")
            lines.append(f"  {idx} = load i64, ptr {p_idx}")
            lines.append(f"  {llen} = call i64 @comp_list_len(ptr {lptr})")
            lines.append(f"  {has_next} = icmp slt i64 {idx}, {llen}")

            self._prepare_phi_edge(cir_lbl, ins.exhausted_target, cur_llvm_lbl, phis_by_dst, lines)
            lines.append(
                f"  br i1 {has_next}, label %{fetch_lbl}, label %{self.llvm_lbl(ins.exhausted_target)}"
            )

            # Trampoline block fetches list[idx] safely only when idx < len
            extra_blocks.append(f"{fetch_lbl}:")
            item_reg = self._emit_list_get(lptr, elem_ty, idx, extra_blocks)
            nxt = self.tmp("nxt")
            extra_blocks.append(f"  {nxt} = add i64 {idx}, 1")
            extra_blocks.append(f"  store i64 {nxt}, ptr {p_idx}")
            self.val_reg[ins.result.name] = item_reg
            self._prepare_phi_edge(cir_lbl, ins.body_target, fetch_lbl, phis_by_dst, extra_blocks)
            extra_blocks.append(f"  br label %{self.llvm_lbl(ins.body_target)}")
            return

        raise TypeError(f"Unsupported iterator type {ins.iterator.ty}")

    def _emit_list_append(
        self, lreg: str, elem_ty: CompType, item: Value, lines: list[str]
    ) -> None:
        vreg = self._coerce_reg(self.val_reg[item.name], item.ty, elem_ty, lines)
        if elem_ty == FLOAT:
            lines.append(f"  call void @comp_list_append_f64(ptr {lreg}, double {vreg})")
        elif elem_ty == BOOL:
            ext = self.tmp("bext")
            lines.append(f"  {ext} = zext i1 {vreg} to i64")
            lines.append(f"  call void @comp_list_append_i64(ptr {lreg}, i64 {ext})")
        elif elem_ty == INT:
            lines.append(f"  call void @comp_list_append_i64(ptr {lreg}, i64 {vreg})")
        else:
            lines.append(f"  call void @comp_list_append_ptr(ptr {lreg}, ptr {vreg})")

    def _emit_list_get(
        self, lreg: str, elem_ty: CompType, ireg: str, lines: list[str]
    ) -> str:
        r = self.tmp("elem")
        if elem_ty == FLOAT:
            lines.append(f"  {r} = call double @comp_list_get_f64(ptr {lreg}, i64 {ireg})")
        elif elem_ty == BOOL:
            raw = self.tmp("braw")
            lines.append(f"  {raw} = call i64 @comp_list_get_i64(ptr {lreg}, i64 {ireg})")
            lines.append(f"  {r} = icmp ne i64 {raw}, 0")
        elif elem_ty == INT:
            lines.append(f"  {r} = call i64 @comp_list_get_i64(ptr {lreg}, i64 {ireg})")
        else:
            lines.append(f"  {r} = call ptr @comp_list_get_ptr(ptr {lreg}, i64 {ireg})")
        return r

    def _emit_binop(self, ins: BinOp, lines: list[str]) -> str:
        lt, rt = ins.lhs.ty, ins.rhs.ty
        lreg = self.val_reg[ins.lhs.name]
        rreg = self.val_reg[ins.rhs.name]
        op = ins.op
        r = self.tmp("bin")

        # String operations
        if op == "+" and lt == STR and rt == STR:
            lines.append(f"  {r} = call ptr @comp_str_concat(ptr {lreg}, ptr {rreg})")
            return r
        if op == "*" and lt == STR:
            cnt = self._coerce_reg(rreg, rt, INT, lines)
            lines.append(f"  {r} = call ptr @comp_str_repeat(ptr {lreg}, i64 {cnt})")
            return r
        if op == "*" and rt == STR:
            cnt = self._coerce_reg(lreg, lt, INT, lines)
            lines.append(f"  {r} = call ptr @comp_str_repeat(ptr {rreg}, i64 {cnt})")
            return r

        # List operations (`xs + ys`, `[0.0] * n`)
        if op == "+" and isinstance(lt, ListType) and isinstance(rt, ListType):
            lines.append(f"  {r} = call ptr @comp_list_concat(ptr {lreg}, ptr {rreg})")
            return r
        if op == "*" and isinstance(lt, ListType):
            cnt = self._coerce_reg(rreg, rt, INT, lines)
            lines.append(f"  {r} = call ptr @comp_list_repeat(ptr {lreg}, i64 {cnt})")
            return r
        if op == "*" and isinstance(rt, ListType):
            cnt = self._coerce_reg(lreg, lt, INT, lines)
            lines.append(f"  {r} = call ptr @comp_list_repeat(ptr {rreg}, i64 {cnt})")
            return r

        # Numeric operations
        if ins.result.ty == FLOAT:
            lf = self._coerce_reg(lreg, lt, FLOAT, lines)
            rf = self._coerce_reg(rreg, rt, FLOAT, lines)
            if op == "+":
                lines.append(f"  {r} = fadd double {lf}, {rf}")
            elif op == "-":
                lines.append(f"  {r} = fsub double {lf}, {rf}")
            elif op == "*":
                lines.append(f"  {r} = fmul double {lf}, {rf}")
            elif op == "/":
                lines.append(f"  {r} = fdiv double {lf}, {rf}")
            elif op == "//":
                lines.append(f"  {r} = call double @comp_floordiv_f64(double {lf}, double {rf})")
            elif op == "%":
                lines.append(f"  {r} = call double @comp_mod_f64(double {lf}, double {rf})")
            elif op == "**":
                lines.append(f"  {r} = call double @llvm.pow.f64(double {lf}, double {rf})")
            else:
                raise NotImplementedError(f"Unsupported float binary op '{op}'")
            return r

        # Integer operations (i64)
        li = self._coerce_reg(lreg, lt, INT, lines)
        ri = self._coerce_reg(rreg, rt, INT, lines)
        int_ops = {
            "+": "add",
            "-": "sub",
            "*": "mul",
            "<<": "shl",
            ">>": "ashr",
            "&": "and",
            "|": "or",
            "^": "xor",
        }
        if op in int_ops:
            lines.append(f"  {r} = {int_ops[op]} i64 {li}, {ri}")
        elif op == "//":
            lines.append(f"  {r} = call i64 @comp_floordiv_i64(i64 {li}, i64 {ri})")
        elif op == "%":
            lines.append(f"  {r} = call i64 @comp_mod_i64(i64 {li}, i64 {ri})")
        elif op == "**":
            lines.append(f"  {r} = call i64 @comp_pow_i64(i64 {li}, i64 {ri})")
        else:
            raise NotImplementedError(f"Unsupported integer binary op '{op}'")
        return r

    def _emit_unary(self, ins: UnaryOp, lines: list[str]) -> str:
        op = ins.op
        ot = ins.operand.ty
        oreg = self.val_reg[ins.operand.name]

        if op == "not":
            tr = self._truthy_reg(ins.operand, lines)
            r = self.tmp("not")
            lines.append(f"  {r} = xor i1 {tr}, true")
            return r
        if op == "~":
            oi = self._coerce_reg(oreg, ot, INT, lines)
            r = self.tmp("inv")
            lines.append(f"  {r} = xor i64 {oi}, -1")
            return r
        if op == "+":
            if ins.result.ty == INT and ot == BOOL:
                return self._coerce_reg(oreg, BOOL, INT, lines)
            return oreg
        if op == "-":
            r = self.tmp("neg")
            if ins.result.ty == FLOAT:
                of = self._coerce_reg(oreg, ot, FLOAT, lines)
                lines.append(f"  {r} = fneg double {of}")
            else:
                oi = self._coerce_reg(oreg, ot, INT, lines)
                lines.append(f"  {r} = sub i64 0, {oi}")
            return r
        raise NotImplementedError(f"Unsupported unary op '{op}'")

    def _emit_compare(self, ins: Compare, lines: list[str]) -> str:
        op = ins.op
        lt, rt = ins.lhs.ty, ins.rhs.ty
        lreg = self.val_reg[ins.lhs.name]
        rreg = self.val_reg[ins.rhs.name]
        r = self.tmp("cmp")

        # Containment (`x in container`, `x not in container`)
        if op in ("in", "not in"):
            if rt == STR:
                lines.append(f"  {r} = call zeroext i1 @comp_str_contains(ptr {rreg}, ptr {lreg})")
            elif isinstance(rt, ListType):
                et = rt.elem
                if et == FLOAT:
                    nl = self._coerce_reg(lreg, lt, FLOAT, lines)
                    lines.append(f"  {r} = call zeroext i1 @comp_list_contains_f64(ptr {rreg}, double {nl})")
                elif et == STR:
                    lines.append(f"  {r} = call zeroext i1 @comp_list_contains_str(ptr {rreg}, ptr {lreg})")
                else:
                    nl = self._coerce_reg(lreg, lt, INT, lines)
                    lines.append(f"  {r} = call zeroext i1 @comp_list_contains_i64(ptr {rreg}, i64 {nl})")
            else:
                raise TypeError(f"Unsupported 'in' target type {rt}")
            if op == "not in":
                inv = self.tmp("nin")
                lines.append(f"  {inv} = xor i1 {r}, true")
                return inv
            return r

        # Identity (`is`, `is not`)
        if op in ("is", "is not"):
            pred = "eq" if op == "is" else "ne"
            if lt == VOID and rt == VOID:
                return "true" if op == "is" else "false"
            if lt == VOID and rt.llvm_type() == "ptr":
                lines.append(f"  {r} = icmp {pred} ptr {rreg}, null")
                return r
            if rt == VOID and lt.llvm_type() == "ptr":
                lines.append(f"  {r} = icmp {pred} ptr {lreg}, null")
                return r
            if lt == VOID or rt == VOID:
                # Non-pointer scalar (`int`, `float`, `bool`) is never `None`
                return "false" if op == "is" else "true"
            if lt.llvm_type() == "ptr" and rt.llvm_type() == "ptr":
                lines.append(f"  {r} = icmp {pred} ptr {lreg}, {rreg}")
                return r

        # String comparisons
        if lt == STR and rt == STR:
            if op == "==":
                lines.append(f"  {r} = call zeroext i1 @comp_str_eq(ptr {lreg}, ptr {rreg})")
                return r
            if op == "!=":
                eq = self.tmp("seq")
                lines.append(f"  {eq} = call zeroext i1 @comp_str_eq(ptr {lreg}, ptr {rreg})")
                lines.append(f"  {r} = xor i1 {eq}, true")
                return r
            diff = self.tmp("scmp")
            lines.append(f"  {diff} = call i64 @comp_str_cmp(ptr {lreg}, ptr {rreg})")
            ic_map = {"<": "slt", "<=": "sle", ">": "sgt", ">=": "sge"}
            lines.append(f"  {r} = icmp {ic_map[op]} i64 {diff}, 0")
            return r

        # Pointer / None equality
        if lt.llvm_type() == "ptr" or rt.llvm_type() == "ptr":
            lp = "null" if lt == VOID else lreg
            rp = "null" if rt == VOID else rreg
            pred = "eq" if op in ("==", "is") else "ne"
            lines.append(f"  {r} = icmp {pred} ptr {lp}, {rp}")
            return r

        # Numeric comparisons
        common = unify_types(lt, rt)
        if common == FLOAT:
            lf = self._coerce_reg(lreg, lt, FLOAT, lines)
            rf = self._coerce_reg(rreg, rt, FLOAT, lines)
            fc_map = {
                "==": "oeq",
                "!=": "une",
                "<": "olt",
                "<=": "ole",
                ">": "ogt",
                ">=": "oge",
                "is": "oeq",
                "is not": "une",
            }
            lines.append(f"  {r} = fcmp {fc_map[op]} double {lf}, {rf}")
            return r

        target_num = INT if common in (INT, BOOL) else common
        li = self._coerce_reg(lreg, lt, INT, lines)
        ri = self._coerce_reg(rreg, rt, INT, lines)
        _ = target_num
        ic_map = {
            "==": "eq",
            "!=": "ne",
            "<": "slt",
            "<=": "sle",
            ">": "sgt",
            ">=": "sge",
            "is": "eq",
            "is not": "ne",
        }
        lines.append(f"  {r} = icmp {ic_map[op]} i64 {li}, {ri}")
        return r

    def _emit_format_val(
        self, val: Value, fmt_spec: Value | None, lines: list[str]
    ) -> str:
        spec_reg = self.val_reg[fmt_spec.name] if fmt_spec is not None else "null"
        vreg = self.val_reg[val.name]
        r = self.tmp("fmt")
        if val.ty == INT:
            lines.append(f"  {r} = call ptr @comp_fmt_i64(i64 {vreg}, ptr {spec_reg})")
        elif val.ty == FLOAT:
            lines.append(f"  {r} = call ptr @comp_fmt_f64(double {vreg}, ptr {spec_reg})")
        elif val.ty == BOOL:
            lines.append(f"  {r} = call ptr @comp_fmt_bool(i1 zeroext {vreg})")
        elif val.ty == STR:
            lines.append(f"  {r} = call ptr @comp_fmt_str(ptr {vreg}, ptr {spec_reg})")
        else:
            return self.ctx.intern_string(f"<{val.ty}>")
        return r

    def _emit_builtin(self, ins: BuiltinCall, lines: list[str]) -> str:
        b = ins.name
        args = ins.args

        if b == "print":
            for i, a in enumerate(args):
                if i > 0:
                    lines.append("  call void @comp_print_space()")
                areg = self.val_reg[a.name]
                if a.ty == INT:
                    lines.append(f"  call void @comp_print_i64(i64 {areg})")
                elif a.ty == FLOAT:
                    lines.append(f"  call void @comp_print_f64(double {areg})")
                elif a.ty == BOOL:
                    lines.append(f"  call void @comp_print_bool(i1 zeroext {areg})")
                elif a.ty == STR:
                    lines.append(f"  call void @comp_print_str(ptr {areg})")
                elif isinstance(a.ty, ListType):
                    if a.ty.elem == FLOAT:
                        lines.append(f"  call void @comp_print_list_f64(ptr {areg})")
                    elif a.ty.elem == BOOL:
                        lines.append(f"  call void @comp_print_list_bool(ptr {areg})")
                    elif a.ty.elem == STR:
                        lines.append(f"  call void @comp_print_list_str(ptr {areg})")
                    else:
                        lines.append(f"  call void @comp_print_list_i64(ptr {areg})")
                elif a.ty == VOID:
                    none_sym = self.ctx.intern_string("None")
                    lines.append(f"  call void @comp_print_str(ptr {none_sym})")
            lines.append("  call void @comp_print_newline()")
            return "null"

        if b == "len":
            a = args[0]
            areg = self.val_reg[a.name]
            r = self.tmp("len")
            if a.ty == STR:
                lines.append(f"  {r} = call i64 @comp_str_len(ptr {areg})")
            elif isinstance(a.ty, ListType):
                lines.append(f"  {r} = call i64 @comp_list_len(ptr {areg})")
            else:
                raise TypeError(f"len() unsupported on {a.ty}")
            return r

        if b == "c_ptr":
            a = args[0]
            areg = self.val_reg[a.name]
            if isinstance(a.ty, ListType):
                r = self.tmp("cptr")
                lines.append(f"  {r} = call ptr @comp_list_data(ptr {areg})")
                return r
            return areg

        if b == "int":
            if not args:
                return "0"
            a = args[0]
            areg = self.val_reg[a.name]
            if a.ty == INT:
                return areg
            if a.ty == BOOL:
                return self._coerce_reg(areg, BOOL, INT, lines)
            if a.ty == FLOAT:
                r = self.tmp("f2i")
                lines.append(f"  {r} = fptosi double {areg} to i64")
                return r
            if a.ty == STR:
                r = self.tmp("s2i")
                lines.append(f"  {r} = call i64 @comp_str_to_i64(ptr {areg})")
                return r

        if b == "float":
            if not args:
                return "0.0"
            a = args[0]
            areg = self.val_reg[a.name]
            if a.ty == FLOAT:
                return areg
            if a.ty in (INT, BOOL):
                return self._coerce_reg(areg, a.ty, FLOAT, lines)
            if a.ty == STR:
                r = self.tmp("s2f")
                lines.append(f"  {r} = call double @comp_str_to_f64(ptr {areg})")
                return r

        if b == "bool":
            if not args:
                return "false"
            return self._truthy_reg(args[0], lines)

        if b == "str":
            if not args:
                return self.ctx.intern_string("")
            return self._emit_format_val(args[0], None, lines)

        if b == "ord":
            r = self.tmp("ord")
            lines.append(f"  {r} = call i64 @comp_ord(ptr {self.val_reg[args[0].name]})")
            return r

        if b == "chr":
            ci = self._coerce_reg(self.val_reg[args[0].name], args[0].ty, INT, lines)
            r = self.tmp("chr")
            lines.append(f"  {r} = call ptr @comp_chr(i64 {ci})")
            return r

        if b == "abs":
            a = args[0]
            areg = self.val_reg[a.name]
            r = self.tmp("abs")
            if ins.result.ty == FLOAT:
                af = self._coerce_reg(areg, a.ty, FLOAT, lines)
                lines.append(f"  {r} = call double @llvm.fabs.f64(double {af})")
                return r
            ai = self._coerce_reg(areg, a.ty, INT, lines)
            neg = self.tmp("neg")
            cond = self.tmp("isneg")
            lines.append(f"  {neg} = sub i64 0, {ai}")
            lines.append(f"  {cond} = icmp slt i64 {ai}, 0")
            lines.append(f"  {r} = select i1 {cond}, i64 {neg}, i64 {ai}")
            return r

        if b in ("min", "max"):
            ty = ins.result.ty
            acc = self._coerce_reg(self.val_reg[args[0].name], args[0].ty, ty, lines)
            for nxt_a in args[1:]:
                nreg = self._coerce_reg(self.val_reg[nxt_a.name], nxt_a.ty, ty, lines)
                cmp_r = self.tmp("mmcmp")
                sel_r = self.tmp("mmsel")
                if ty == FLOAT:
                    pred = "olt" if b == "min" else "ogt"
                    lines.append(f"  {cmp_r} = fcmp {pred} double {nreg}, {acc}")
                    lines.append(f"  {sel_r} = select i1 {cmp_r}, double {nreg}, double {acc}")
                else:
                    pred = "slt" if b == "min" else "sgt"
                    lty = ty.llvm_type()
                    lines.append(f"  {cmp_r} = icmp {pred} {lty} {nreg}, {acc}")
                    lines.append(f"  {sel_r} = select i1 {cmp_r}, {lty} {nreg}, {lty} {acc}")
                acc = sel_r
            return acc

        raise NotImplementedError(f"Unsupported builtin '{b}'")

    def _emit_call(self, ins: Call, lines: list[str]) -> str:
        mod = self.ctx.module
        if ins.callee in mod.externs:
            ext = mod.externs[ins.callee]
            c_args: list[str] = []
            for arg_v, ext_pt in zip(ins.args, ext.param_types):
                areg = self.val_reg[arg_v.name]
                if isinstance(ext_pt, ListType) and isinstance(arg_v.ty, ListType):
                    # Zero-copy C FFI: unwrap CompList* directly to its contiguous element buffer (`int64_t*` / `double*`)
                    dptr = self.tmp("cdata")
                    lines.append(f"  {dptr} = call ptr @comp_list_data(ptr {areg})")
                    c_args.append(f"ptr {dptr}")
                elif ext_pt == CPTR and isinstance(arg_v.ty, ListType):
                    dptr = self.tmp("cdata")
                    lines.append(f"  {dptr} = call ptr @comp_list_data(ptr {areg})")
                    c_args.append(f"ptr {dptr}")
                elif ext_pt == BOOL:
                    breg = self._truthy_reg(arg_v, lines) if arg_v.ty != BOOL else areg
                    c_args.append(f"i1 zeroext {breg}")
                else:
                    coerced = self._coerce_reg(areg, arg_v.ty, ext_pt, lines)
                    c_args.append(f"{ext_pt.c_abi_llvm_type()} {coerced}")

            ret_llvm = ext.return_type.c_abi_llvm_type()
            if ret_llvm == "void":
                lines.append(f"  call void @{ext.c_name}({', '.join(c_args)})")
                return "null"
            r = self.tmp("extcall")
            ret_sig = "zeroext i1" if ext.return_type == BOOL else ret_llvm
            lines.append(f"  {r} = call {ret_sig} @{ext.c_name}({', '.join(c_args)})")
            return r

        target = mod.functions[ins.callee]
        py_args: list[str] = []
        for arg_v, p_name in zip(ins.args, target.param_names):
            pt = target.param_types[p_name]
            coerced = self._coerce_reg(self.val_reg[arg_v.name], arg_v.ty, pt, lines)
            py_args.append(f"{pt.llvm_type()} {coerced}")

        ret_llvm = target.return_type.llvm_type()
        if ret_llvm == "void":
            lines.append(f"  call void @__py_{target.name}({', '.join(py_args)})")
            return "null"
        r = self.tmp("pycall")
        lines.append(f"  {r} = call {ret_llvm} @__py_{target.name}({', '.join(py_args)})")
        return r


def generate_llvm_ir(module: CIRModule, emit_c_main: bool = True) -> str:
    return LLVMCodeGenerator(module=module, emit_c_main=emit_c_main).generate()
