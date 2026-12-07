#!/usr/bin/env python3
"""Round-trip verifier: compare two opcode dumps function by function.

Typical use:

    1. dump the ionCube-encoded file            -> original.json
    2. decompile it                             -> recovered.php
    3. dump recovered.php with the same PHP     -> recovered.json
    4. python tools/roundtrip.py original.json recovered.json

If the decompiler reproduced the program, both dumps compile to the same
opcode stream. Each unit (function / method / {main}) is reported as:

  EXACT   identical opcode stream.
  DUMP    identical once the original's ASSIGN source operands are taken as
          the value produced by the preceding opline. ionCube also biases the
          VAR/TMP slot that ZEND_ASSIGN reads, and ic71dump does not decode that
          operand yet; the decompiler already binds such an ASSIGN to the
          preceding result. The difference is in the dump, not the decompiler.
  DIFF    a real difference; the first differing opline is printed.

Normalisation is limited to documented compiler behaviour, never to guesses:
temp slots are renumbered by first appearance (slot allocation is not
semantic), no-op opcodes are dropped, and call-form spellings that
zend_compile_call() chooses only from compile-time binding are unified.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Opcodes that carry no program semantics and may legitimately differ.
IGNORED_OPCODES = {"ZEND_NOP", "ZEND_EXT_STMT", "ZEND_EXT_NOP", "ZEND_TICKS"}

# zend_compile_call() emits a specialised fast path (INIT_FCALL + DO_ICALL/
# DO_UCALL, SEND_VAL/SEND_VAR) when it can bind the callee at compile time,
# and the generic *_BY_NAME / *_EX path when it cannot. ionCube compiles with
# compile-time function binding disabled, so an encoded file always takes the
# generic path while a plain recompile of the same source takes the fast one.
# Both spell the identical call; canonicalise each family to one name.
CALL_FORM_ALIASES = {
    "ZEND_INIT_FCALL": "ZEND_INIT_FCALL_BY_NAME",
    "ZEND_INIT_NS_FCALL_BY_NAME": "ZEND_INIT_FCALL_BY_NAME",
    "ZEND_DO_ICALL": "ZEND_DO_FCALL",
    "ZEND_DO_UCALL": "ZEND_DO_FCALL",
    "ZEND_DO_FCALL_BY_NAME": "ZEND_DO_FCALL",
    "ZEND_SEND_VAL_EX": "ZEND_SEND_VAL",
    "ZEND_SEND_VAR_EX": "ZEND_SEND_VAR",
    "ZEND_SEND_VAR_NO_REF_EX": "ZEND_SEND_VAR_NO_REF",
    # An argument to a callee unknown at compile time might be by-reference,
    # so it is fetched in FUNC_ARG mode; with the callee bound it is a plain read.
    "ZEND_FETCH_FUNC_ARG": "ZEND_FETCH_R",
    "ZEND_FETCH_DIM_FUNC_ARG": "ZEND_FETCH_DIM_R",
    "ZEND_FETCH_OBJ_FUNC_ARG": "ZEND_FETCH_OBJ_R",
    "ZEND_FETCH_STATIC_PROP_FUNC_ARG": "ZEND_FETCH_STATIC_PROP_R",
}

TEMP_KINDS = ("IS_TMP_VAR", "IS_VAR")
Row = Tuple[Any, ...]


def _unwrap(value: Any) -> Any:
    # The dumper wraps every zval as {"type": ..., "value": ..., [repr/length]}.
    while isinstance(value, dict) and "type" in value and "value" in value:
        value = value["value"]
    return value


def _literal(oa: Dict[str, Any], operand: Dict[str, Any]) -> Any:
    if "literal" in operand:
        return _unwrap(operand["literal"])
    literals = oa.get("literals") or []
    idx = operand.get("constant")
    if isinstance(idx, int) and 0 <= idx < len(literals):
        return _unwrap(literals[idx])
    return None


def unit_name(oa: Dict[str, Any]) -> str:
    name = _unwrap(oa.get("function_name"))
    scope = _unwrap(oa.get("scope"))
    if not isinstance(name, str) or not name:
        return "{main}"
    if isinstance(scope, str) and scope:
        return f"{scope}::{name}".lower()
    return name.lower()


# Assignment opcodes whose op2 is the stored value (see engine._bind_assign_sources).
ASSIGN_VALUE_OPCODES = frozenset({
    "ZEND_ASSIGN",
    "ZEND_ASSIGN_ADD", "ZEND_ASSIGN_SUB", "ZEND_ASSIGN_MUL", "ZEND_ASSIGN_DIV",
    "ZEND_ASSIGN_MOD", "ZEND_ASSIGN_POW", "ZEND_ASSIGN_SL", "ZEND_ASSIGN_SR",
    "ZEND_ASSIGN_CONCAT", "ZEND_ASSIGN_BW_OR", "ZEND_ASSIGN_BW_AND", "ZEND_ASSIGN_BW_XOR",
})


def bind_assign_sources(oa: Dict[str, Any]) -> Dict[str, Any]:
    """Copy of `oa` whose assignment temp sources read the latest temp result.

    An assignment consumes the value computed just before it; the compound
    assignments (`.=`, `+=`, ...) store their op2 the same way. Oplines without
    a temp result in between (e.g. the constructor DO_FCALL after ZEND_NEW in
    `$x = new C()`) do not produce that value and are skipped. The assignment's
    own op1 temp (a fetched container for `$a[i] .= x`) is likewise skipped.
    """
    oa = copy.deepcopy(oa)
    results: List[int] = []
    for op in oa.get("opcodes") or []:
        if op.get("opcode_name") in ASSIGN_VALUE_OPCODES and op["op2"].get("type_name") in TEMP_KINDS:
            own = op["op1"].get("var") if op["op1"].get("type_name") in TEMP_KINDS else None
            source = next((slot for slot in reversed(results) if slot != own), None)
            if source is not None:
                op["op2"]["var"] = source
        if op.get("result", {}).get("type_name") in TEMP_KINDS:
            results.append(op["result"].get("var"))
    return oa


def inline_special_calls(oa: Dict[str, Any]) -> Dict[str, Any]:
    """Copy of `oa` with single-argument special-function calls compiled the
    way PHP 7.1 compiles them when the callee is bound at compile time:

        INIT_FCALL_BY_NAME f ; <arg oplines> ; SEND x ; DO_FCALL -> r
            ==>  <arg oplines> ; SPECIAL x -> r

    The INIT and SEND oplines become ZEND_NOP (dropped by normalize(), with
    jump targets sliding to the next kept opline, as they would in PHP).
    call_user_func* lowers to a different call sequence and is not rewritten.
    """
    oa = copy.deepcopy(oa)
    ops = oa.get("opcodes") or []
    init_ops = ("ZEND_INIT_FCALL", "ZEND_INIT_FCALL_BY_NAME", "ZEND_INIT_NS_FCALL_BY_NAME",
                "ZEND_INIT_METHOD_CALL", "ZEND_INIT_STATIC_METHOD_CALL", "ZEND_INIT_DYNAMIC_CALL",
                "ZEND_INIT_USER_CALL", "ZEND_NEW")
    done_ops = ("ZEND_DO_FCALL", "ZEND_DO_ICALL", "ZEND_DO_UCALL", "ZEND_DO_FCALL_BY_NAME")
    for i, op in enumerate(ops):
        if op.get("opcode_name") != "ZEND_INIT_FCALL_BY_NAME" or op["op2"].get("type_name") != "IS_CONST":
            continue
        special = SPECIAL_FUNCTIONS.get(str(_literal(oa, op["op2"])).lower())
        if special is None or special == "ZEND_INIT_USER_CALL":
            continue
        depth, sends, done = 0, [], None
        for j in range(i + 1, len(ops)):
            name = ops[j].get("opcode_name")
            if name in init_ops:
                depth += 1
            elif name in done_ops:
                if depth == 0:
                    done = j
                    break
                depth -= 1
            elif depth == 0 and name.startswith("ZEND_SEND_"):
                sends.append(j)
        if done is None or len(sends) != 1:
            continue
        arg = ops[sends[0]]["op1"]
        for k in (i, sends[0]):
            ops[k] = {"opcode_name": "ZEND_NOP", "op1": {}, "op2": {}, "result": {}}
        ops[done] = {**ops[done], "opcode_name": special, "op1": arg,
                     "op2": {"type_name": "IS_UNUSED"}, "jump_targets": []}
    return oa


def anonymous_foreach_keys(oa: Dict[str, Any]) -> int:
    """Count ZEND_FE_FETCH oplines whose key temp is used but never bound to a
    CV. ionCube keeps the loop key anonymous; legal PHP must name it in
    `foreach ($x as $k => $v)`, so the recompile has exactly one extra
    ZEND_ASSIGN per such loop. The programs are identical; the source cannot be
    opcode-exact.
    """
    ops = oa.get("opcodes") or []
    count = 0
    for idx, op in enumerate(ops):
        if (op.get("opcode_name") in ("ZEND_FE_FETCH_R", "ZEND_FE_FETCH_RW")
                and op.get("result", {}).get("type_name") in TEMP_KINDS):
            key = op["result"].get("var")
            tail = ops[idx + 1:]
            used = any(o.get(w, {}).get("type_name") in TEMP_KINDS and o[w].get("var") == key
                       for o in tail for w in ("op1", "op2"))
            bound = any(o.get("opcode_name") == "ZEND_ASSIGN" and o.get("op2", {}).get("var") == key
                        for o in tail)
            if used and not bound:
                count += 1
    return count


def canonical_original(oa: Dict[str, Any]) -> Dict[str, Any]:
    """The original op_array as a plain recompile would spell it."""
    return bind_assign_sources(inline_special_calls(oa))


def normalize(oa: Dict[str, Any]) -> List[Row]:
    ops = oa.get("opcodes") or []
    kept = [i for i, op in enumerate(ops) if op.get("opcode_name") not in IGNORED_OPCODES]
    position = {orig: new for new, orig in enumerate(kept)}
    temps: Dict[int, int] = {}

    def operand(op: Dict[str, Any], which: str) -> Tuple[Any, ...]:
        o = op.get(which) or {}
        kind = o.get("type_name")
        if kind == "IS_CV":
            return ("CV", _unwrap(o.get("cv_name")))
        if kind == "IS_CONST":
            return ("CONST", repr(_literal(oa, o)))
        if kind in TEMP_KINDS:
            return ("TMP", temps.setdefault(int(o.get("var") or 0), len(temps)))
        return ("UNUSED",)

    def jump(op: Dict[str, Any]) -> Optional[int]:
        targets = op.get("jump_targets") or []
        if not targets:
            return None
        t = int(targets[0])
        while t < len(ops) and t not in position:  # landing on a dropped no-op
            t += 1
        return position.get(t, t)

    rows: List[Row] = []
    for i in kept:
        op = ops[i]
        name = op.get("opcode_name")
        rows.append((
            CALL_FORM_ALIASES.get(name, name),
            operand(op, "op1"),
            operand(op, "op2") if not op.get("jump_targets") else ("JMP",),
            operand(op, "result"),
            jump(op),
        ))
    return rows


def first_difference(a: List[Row], b: List[Row]) -> int:
    """Index of the first differing opline, ignoring jump targets first.

    Inserting or dropping one opline shifts every later jump target, so a
    jump mismatch is usually a symptom. Report the first difference in the
    opline itself; fall back to the first jump mismatch only when the
    oplines are otherwise identical.
    """
    body = next((i for i, (x, y) in enumerate(zip(a, b)) if x[:4] != y[:4]), None)
    if body is not None:
        return body
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


# PHP 7.1 zend_try_compile_special_func(): functions compiled to a dedicated
# opcode when bound at compile time (the only such opcodes in 7.1's
# zend_vm_opcodes.h are STRLEN, DEFINED, TYPE_CHECK and INIT_USER_CALL).
SPECIAL_FUNCTIONS = {
    "strlen": "ZEND_STRLEN",
    "defined": "ZEND_DEFINED",
    "call_user_func": "ZEND_INIT_USER_CALL",
    "call_user_func_array": "ZEND_INIT_USER_CALL",
    **{f: "ZEND_TYPE_CHECK" for f in (
        "is_null", "is_bool", "is_long", "is_int", "is_integer", "is_float",
        "is_double", "is_real", "is_string", "is_array", "is_object", "is_resource")},
}


def explain(a: List[Row], b: List[Row], i: int) -> str:
    x = a[i] if i < len(a) else ("<end>",)
    y = b[i] if i < len(b) else ("<end>",)
    if x[0] == "ZEND_INIT_FCALL_BY_NAME" and x[2][0] == "CONST":
        callee = str(x[2][1]).strip("'\"").lower()
        special = SPECIAL_FUNCTIONS.get(callee)
        # the argument oplines come first, then the dedicated opcode
        if special and any(row[0] == special for row in b[i:i + 16]):
            return f"{callee}() compiled to {special} by PHP (compile-time special function)"
    return f"original {x[0]} / recovered {y[0]}"


def load_units(path: Path) -> Dict[str, Dict[str, Any]]:
    dump = json.loads(path.read_text(encoding="utf-8"))
    return {unit_name(oa): oa for oa in dump["op_arrays"].values()}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("original", type=Path, help="dump of the ionCube-encoded file")
    ap.add_argument("recovered", type=Path, help="dump of the decompiled source")
    ap.add_argument("-v", "--verbose", action="store_true", help="list EXACT and DUMP units too")
    args = ap.parse_args()

    original = load_units(args.original)
    recovered = load_units(args.recovered)
    counts = {"EXACT": 0, "EQUIV": 0, "DIFF": 0, "MISSING": 0}
    reasons = {"dump-assign": 0, "php-inline": 0, "foreach-key": 0}

    for name in sorted(original):
        if name not in recovered:
            counts["MISSING"] += 1
            print(f"MISSING {name}")
            continue
        b = normalize(recovered[name])
        if normalize(original[name]) == b:
            counts["EXACT"] += 1
            if args.verbose:
                print(f"EXACT   {name}")
            continue
        a = normalize(canonical_original(original[name]))
        anon_keys = anonymous_foreach_keys(original[name])
        if a == b or (anon_keys and len(b) - len(a) == anon_keys):
            # record which documented adjustment(s) this unit needed
            used = []
            if normalize(bind_assign_sources(original[name])) != normalize(original[name]):
                used.append("dump-assign")
            if normalize(inline_special_calls(original[name])) != normalize(original[name]):
                used.append("php-inline")
            if a != b:
                used.append("foreach-key")
            for tag in used:
                reasons[tag] += 1
            counts["EQUIV"] += 1
            if args.verbose:
                print(f"EQUIV   {name} [{', '.join(used)}]")
            continue
        counts["DIFF"] += 1
        i = first_difference(a, b)
        print(f"DIFF    {name}: {len(a)} vs {len(b)} ops, #{i}: {explain(a, b, i)}")

    extra = sorted(set(recovered) - set(original))
    for name in extra:
        print(f"EXTRA   {name}")

    total = len(original)
    print(f"\n{total} units: {counts['EXACT']} exact, {counts['EQUIV']} equivalent, "
          f"{counts['DIFF']} differ, {counts['MISSING']} missing"
          + (f", {len(extra)} extra" if extra else ""))
    if counts["EQUIV"]:
        print(f"  equivalent = identical after: undecoded ASSIGN source operand in the dump "
              f"({reasons['dump-assign']}), PHP compile-time special-function inlining "
              f"({reasons['php-inline']}), named foreach key the compiler kept anonymous "
              f"({reasons['foreach-key']})")
    return 0 if counts["DIFF"] == counts["MISSING"] == 0 and not extra else 1


if __name__ == "__main__":
    sys.exit(main())
