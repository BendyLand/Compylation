"""Bytecode Control-Flow Graph (CFG) builder for CPython 3.12 code objects."""

from __future__ import annotations

import dis
import types
from dataclasses import dataclass, field


UNCONDITIONAL_JUMPS = {
    "JUMP_FORWARD",
    "JUMP_BACKWARD",
    "JUMP_BACKWARD_NO_INTERRUPT",
}

CONDITIONAL_JUMPS = {
    "POP_JUMP_IF_FALSE",
    "POP_JUMP_IF_TRUE",
    "POP_JUMP_IF_NONE",
    "POP_JUMP_IF_NOT_NONE",
    "FOR_ITER",
}

TERMINATORS = UNCONDITIONAL_JUMPS | CONDITIONAL_JUMPS | {
    "RETURN_VALUE",
    "RETURN_CONST",
    "RAISE_VARARGS",
    "RERAISE",
}


@dataclass
class BytecodeBlock:
    label: str
    start_offset: int
    instructions: list[dis.Instruction] = field(default_factory=list)
    preds: list[str] = field(default_factory=list)
    succs: list[str] = field(default_factory=list)


@dataclass
class BytecodeCFG:
    entry_label: str
    blocks: dict[str, BytecodeBlock]
    order: list[str]  # Reverse post-order of reachable blocks


def build_cfg(code: types.CodeType) -> BytecodeCFG:
    """Partition a function's CPython 3.12 bytecode stream into basic blocks
    and compute predecessor/successor edges plus reverse post-order (RPO)."""
    instrs = [ins for ins in dis.get_instructions(code) if ins.opname != "CACHE"]
    if not instrs:
        empty = BytecodeBlock(label="bb0", start_offset=0)
        return BytecodeCFG(entry_label="bb0", blocks={"bb0": empty}, order=["bb0"])

    leaders: set[int] = {instrs[0].offset}
    offset_to_index = {ins.offset: i for i, ins in enumerate(instrs)}

    for i, ins in enumerate(instrs):
        if ins.is_jump_target:
            leaders.add(ins.offset)
        if ins.opname in TERMINATORS:
            if ins.opname in (UNCONDITIONAL_JUMPS | CONDITIONAL_JUMPS) and isinstance(ins.argval, int):
                leaders.add(ins.argval)
            if i + 1 < len(instrs):
                leaders.add(instrs[i + 1].offset)

    sorted_leaders = sorted(leaders)
    offset_to_label = {off: f"bb_{off}" for off in sorted_leaders}
    # Rename entry block to "entry" for readability in CIR and LLVM IR
    offset_to_label[sorted_leaders[0]] = "entry"

    blocks: dict[str, BytecodeBlock] = {}
    current_block: BytecodeBlock | None = None

    for ins in instrs:
        if ins.offset in offset_to_label:
            lbl = offset_to_label[ins.offset]
            current_block = BytecodeBlock(label=lbl, start_offset=ins.offset)
            blocks[lbl] = current_block
        assert current_block is not None
        current_block.instructions.append(ins)

    # Wire CFG edges
    block_list = [blocks[offset_to_label[off]] for off in sorted_leaders]
    for idx, blk in enumerate(block_list):
        last = blk.instructions[-1]
        op = last.opname
        next_label = block_list[idx + 1].label if idx + 1 < len(block_list) else None

        if op in ("RETURN_VALUE", "RETURN_CONST", "RAISE_VARARGS", "RERAISE"):
            pass
        elif op in UNCONDITIONAL_JUMPS:
            target_lbl = offset_to_label[int(last.argval)]
            _add_edge(blocks, blk.label, target_lbl)
        elif op in CONDITIONAL_JUMPS:
            target_lbl = offset_to_label[int(last.argval)]
            if next_label is not None:
                _add_edge(blocks, blk.label, next_label)
            _add_edge(blocks, blk.label, target_lbl)
        else:
            if next_label is not None:
                _add_edge(blocks, blk.label, next_label)

    # Compute reverse post-order (RPO) from entry so reachable blocks are visited cleanly
    visited: set[str] = set()
    postorder: list[str] = []

    def dfs(lbl: str) -> None:
        if lbl in visited:
            return
        visited.add(lbl)
        for s in blocks[lbl].succs:
            dfs(s)
        postorder.append(lbl)

    entry_lbl = offset_to_label[sorted_leaders[0]]
    dfs(entry_lbl)
    rpo = list(reversed(postorder))

    # Prune unreachable blocks (e.g. dead code emitted by CPython after early return)
    reachable = set(rpo)
    reachable_blocks = {lbl: blocks[lbl] for lbl in rpo}
    for blk in reachable_blocks.values():
        blk.preds = [p for p in blk.preds if p in reachable]
        blk.succs = [s for s in blk.succs if s in reachable]

    return BytecodeCFG(entry_label=entry_lbl, blocks=reachable_blocks, order=rpo)


def _add_edge(blocks: dict[str, BytecodeBlock], src: str, dst: str) -> None:
    if dst not in blocks[src].succs:
        blocks[src].succs.append(dst)
    if src not in blocks[dst].preds:
        blocks[dst].preds.append(src)
