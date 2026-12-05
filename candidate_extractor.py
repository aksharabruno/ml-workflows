"""AST candidate enumerator for hyperparameter extraction (RA deliverable 1).

Same principle as the stage pipeline: **deterministic code owns FACTS, the LLM
owns MEANING.** This module is the facts half — it walks a script's AST and
enumerates every value the author bound or passed, resolving each to its EXACT
value (or recording why it couldn't). It never decides whether something *is* a
hyperparameter; that judgement is the LLM's job
(`llm_labeller.label_hyperparameters`), joined back to these candidates by `id`.
Because the value is fixed here by the parser, the model can never hallucinate
or alter a number — the failure mode of "idea 0".

Candidates come from three syntactic sources:
  1. name bindings     `lr = 0.1`, `epochs: int = 10`      (ast.Assign / ast.AnnAssign)
  2. call keyword args  `SGD(..., lr=0.1)`, `fit(epochs=10)` (ast.keyword in any ast.Call)
  3. argparse defaults   `add_argument("--lr", default=0.1)` (the chosen default value)

Each candidate records how its value RESOLVED:
  literal    ast.literal_eval succeeded; `value` is the real Python value
  attribute  e.g. `Config.LR` — number lives elsewhere; source text kept
  reference  another name, e.g. `lr=learning_rate`
  call       a constructed/computed value, e.g. `SGD(...)`, `len(x)`
  other      any other expression

The output dict shape matches exactly what prompts.build_hyperparam_prompt and
llm_labeller.label_hyperparameters consume.

Usage: python candidate_extractor.py <script.py> [--json]
"""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path
from typing import Any, List, Optional

# A candidate is a plain dict (house style — same as chunks/stages elsewhere), with:
#   id           stable int, assigned in (line, name) order; joins LLM labels back
#   name         the bound / passed identifier
#   kind         "assignment" | "keyword" | "argparse"
#   resolution   "literal" | "attribute" | "reference" | "call" | "other"
#   value        resolved Python value when resolution == "literal", else None
#   value_type   type name of `value` for literals, else ""
#   value_repr   source form of the value expression
#   callee       the call / constructor this value feeds, if any
#   lineno       1-based source line
#   source_line  the stripped source text at that line


def _typename(v: Any) -> str:
    return type(v).__name__


def _unparse(node: ast.AST) -> str:
    try:
        return ast.unparse(node)
    except Exception:
        return "<unparseable>"


def _resolve(node: ast.AST):
    """Return (value, value_type, value_repr, resolution) for a value node.

    literal_eval owns the actual value; when it can't (the value is a name,
    attribute, call, or other expression) we record the resolution kind and keep
    the source text so the labeller still has context — but never a made-up value.
    """
    try:
        value = ast.literal_eval(node)
        return value, _typename(value), repr(value), "literal"
    except Exception:
        repr_ = _unparse(node)
        if isinstance(node, ast.Attribute):
            kind = "attribute"
        elif isinstance(node, ast.Name):
            kind = "reference"
        elif isinstance(node, ast.Call):
            kind = "call"
        else:
            kind = "other"
        return None, "", repr_, kind


def _is_add_argument(call: ast.Call) -> bool:
    return isinstance(call.func, ast.Attribute) and call.func.attr == "add_argument"


def _argparse_name(call: ast.Call) -> Optional[str]:
    """Derive a parameter name from an add_argument(...) call: prefer `dest`,
    else the long option flag ('--learning-rate' -> 'learning_rate')."""
    for kw in call.keywords:
        if kw.arg == "dest" and isinstance(kw.value, ast.Constant) \
                and isinstance(kw.value.value, str):
            return kw.value.value
    flags = [a.value for a in call.args
             if isinstance(a, ast.Constant) and isinstance(a.value, str)]
    if not flags:
        return None
    long = next((f for f in flags if f.startswith("--")), flags[0])
    return long.lstrip("-").replace("-", "_")


def extract_candidates(source: str) -> List[dict]:
    """Enumerate every hyperparameter CANDIDATE in `source`, each with its value
    resolved. Returns candidate dicts ordered by (line, name) with a stable
    integer `id` used to join LLM labels back."""
    tree = ast.parse(source)
    lines = source.splitlines()
    raw: List[dict] = []  # staged without id; id assigned after the (line, name) sort

    def src(lineno: int) -> str:
        return lines[lineno - 1].strip() if 1 <= lineno <= len(lines) else ""

    def add(name: str, kind: str, value_node: ast.AST, lineno: int, callee):
        value, vtype, vrepr, res = _resolve(value_node)
        raw.append({
            "id": None,  # filled in after sorting, so ids run in source order
            "name": name, "kind": kind, "resolution": res,
            "value": value, "value_type": vtype, "value_repr": vrepr,
            "callee": callee, "lineno": lineno, "source_line": src(lineno),
        })

    for node in ast.walk(tree):
        # 1. name bindings: single Name target only
        if isinstance(node, ast.Assign):
            if len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                callee = _unparse(node.value.func) if isinstance(node.value, ast.Call) else None
                add(node.targets[0].id, "assignment", node.value, node.lineno, callee)
        elif isinstance(node, ast.AnnAssign):
            if isinstance(node.target, ast.Name) and node.value is not None:
                callee = _unparse(node.value.func) if isinstance(node.value, ast.Call) else None
                add(node.target.id, "assignment", node.value, node.lineno, callee)
        # 2 & 3. calls: argparse default, else every explicit keyword arg
        elif isinstance(node, ast.Call):
            if _is_add_argument(node):
                name = _argparse_name(node)
                default = next((kw for kw in node.keywords if kw.arg == "default"), None)
                if name and default is not None:
                    add(name, "argparse", default.value, node.lineno, _unparse(node.func))
            else:
                callee = _unparse(node.func)
                for kw in node.keywords:
                    if kw.arg is None:          # **kwargs splat carries no name
                        continue
                    add(kw.arg, "keyword", kw.value, node.lineno, callee)

    raw.sort(key=lambda c: (c["lineno"], c["name"]))
    for i, c in enumerate(raw):
        c["id"] = i
    return raw


def extract_from_file(path) -> List[dict]:
    return extract_candidates(Path(path).read_text(encoding="utf-8"))


def _format_table(cands: List[dict]) -> str:
    if not cands:
        return "(no candidates found)"
    header = (f"{'id':>3}  {'name':<22} {'kind':<10} {'resolution':<10} "
              f"{'value / expr':<30} {'line':>4}")
    rows = [header, "-" * len(header)]
    for c in cands:
        shown = repr(c["value"]) if c["resolution"] == "literal" else c["value_repr"]
        shown = (shown[:27] + "...") if len(shown) > 30 else shown
        rows.append(f"{c['id']:>3}  {c['name']:<22} {c['kind']:<10} "
                    f"{c['resolution']:<10} {shown:<30} {c['lineno']:>4}")
    rows.append("-" * len(header))
    rows.append(f"{len(cands)} candidate(s). Values are FACTS from the AST; "
                f"whether each is a hyperparameter is decided by the LLM labeller.")
    return "\n".join(rows)


if __name__ == "__main__":
    args = sys.argv[1:]
    if not args:
        print("Usage: python candidate_extractor.py <script.py> [--json]")
        sys.exit(1)
    candidates = extract_from_file(args[0])
    if "--json" in args:
        print(json.dumps(candidates, indent=2, default=str))
    else:
        print(_format_table(candidates))
