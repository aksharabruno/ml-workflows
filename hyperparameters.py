"""Hyperparameter extraction — the whole task in one component.

See data/HYPERPARAM_EXTRACTION_DESIGN.md. This module owns everything
hyperparameter-related except the raw LLM call (that lives at the LLM boundary,
llm_labeller.label_hyperparameters) and the prompt text (prompts.py):

  * value-reading primitives (_resolve / _unparse) — the AST → literal facts
  * the Resolver — turns each LLM-located entry into an authoritative value
  * model_generation_block — shapes the LLM input from (source, stages)
  * extract() — the orchestration: shape input → identify (LLM) → resolve (AST)

Division of labor (project principle): deterministic code owns FACTS, the LLM
owns MEANING. Here the LLM identifies WHICH model_generation args are training
hyperparameters and locates each; this module reads the real value from the AST
so the model can never hallucinate a number.

Four resolver paths (design §5):
  keyword     `XGBClassifier(n_estimators=100)`        read the keyword's value node
  positional  `Lasso(0.01)`                            inspect.signature maps slot -> name
  reference   `fit(learning_rate=lr)` + `lr = 4`       nearest-preceding def of `lr`
  **unpack    `params={...}; XGBClassifier(**params)`  read params[name] from the dict

Reference resolution is NEAREST-PRECEDING (largest lineno <= use line), so the
two identical `params` dicts in t3_01 resolve to the right one per model. True
scope analysis is a known simplification (design §8).

Facts-only debug CLI: python hyperparameters.py <script.py> <entries.json>
"""

from __future__ import annotations

import ast
import importlib
import inspect
import json
import sys
from pathlib import Path
from typing import List, Optional

from llm_labeller import label_hyperparameters

# Libraries we will import to introspect a signature (design §6) — we import ONLY
# these, never the user's script, never an arbitrary referenced module.
SIGNATURE_ALLOWLIST = {"sklearn", "xgboost", "lightgbm", "catboost"}

_PYTYPE = {bool: "string", int: "int", float: "float", str: "string"}
# bool subclasses int; map it to string because the grammar has no BOOL
# (HYPERPARAMETER_RULES.md §3.1 #2) and booleans are emitted as enum("True",...).


# --------------------------------------------------------------------------- #
# value-reading primitives (AST owns the FACTS; never a made-up value)
# --------------------------------------------------------------------------- #

def _unparse(node: ast.AST) -> str:
    try:
        return ast.unparse(node)
    except Exception:
        return "<unparseable>"


def _resolve(node: ast.AST):
    """Return (value, value_repr, resolution) for a value node.

    literal_eval owns the actual value; when it can't (the value is a name,
    attribute, call, or other expression) we record the resolution kind and keep
    the source text so callers still have context — but never a made-up value.
    """
    try:
        value = ast.literal_eval(node)
        return value, repr(value), "literal"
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
        return None, repr_, kind


def _py_type(value) -> Optional[str]:
    if isinstance(value, bool):
        return "string"
    for t, name in _PYTYPE.items():
        if type(value) is t:
            return name
    return None


# --------------------------------------------------------------------------- #
# the deterministic resolver (FACTS half)
# --------------------------------------------------------------------------- #

class Resolver:
    def __init__(self, source: str):
        self.source = source
        self.tree = ast.parse(source)
        self.import_map = self._build_import_map()      # local name -> module path
        self.defs = self._build_def_index()             # name -> [(lineno, value_node)]
        self.calls = [n for n in ast.walk(self.tree) if isinstance(n, ast.Call)]
        self.dicts = [n for n in ast.walk(self.tree) if isinstance(n, ast.Dict)]

    # ---- indices -----------------------------------------------------------

    def _build_import_map(self) -> dict:
        """local name -> module path, for the allowlist signature lookup.
        `from xgboost import XGBClassifier` -> {XGBClassifier: xgboost}
        `from sklearn.linear_model import Lasso` -> {Lasso: sklearn.linear_model}
        `import xgboost as xgb` -> {xgb: xgboost}
        """
        out: dict = {}
        for node in ast.walk(self.tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                for alias in node.names:
                    out[alias.asname or alias.name] = node.module
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    out[alias.asname or alias.name] = alias.name
        return out

    def _build_def_index(self) -> dict:
        """name -> list of (lineno, value_node) for every `name = <expr>`
        (single Name target), sorted by line. Enables nearest-preceding lookup."""
        out: dict = {}
        for node in ast.walk(self.tree):
            if isinstance(node, ast.Assign):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name):
                        out.setdefault(tgt.id, []).append((node.lineno, node.value))
            elif isinstance(node, ast.AnnAssign):
                if isinstance(node.target, ast.Name) and node.value is not None:
                    out.setdefault(node.target.id, []).append((node.lineno, node.value))
        for k in out:
            out[k].sort(key=lambda t: t[0])
        return out

    # ---- primitives --------------------------------------------------------

    def _nearest_def(self, name: str, use_lineno: int) -> Optional[ast.AST]:
        """Value node of the nearest `name = ...` at or before use_lineno."""
        cands = [(ln, node) for ln, node in self.defs.get(name, []) if ln <= use_lineno]
        if not cands:
            # no preceding def (e.g. assigned after use inside another scope) —
            # fall back to the only/first def if unambiguous
            alld = self.defs.get(name, [])
            return alld[0][1] if len(alld) == 1 else None
        return max(cands, key=lambda t: t[0])[1]

    def _resolve_node(self, node: ast.AST, use_lineno: int, _hops: int = 0):
        """Resolve a value node to (value, type) or (None, None). Chases one
        reference/attribute hop to its nearest-preceding definition."""
        value, _, res = _resolve(node)
        if res == "literal":
            return value, _py_type(value)
        if _hops < 3 and isinstance(node, (ast.Name, ast.Attribute)):
            key = node.id if isinstance(node, ast.Name) else _unparse(node)
            # for an attribute (CONFIG.lr) we can only chase a bare-name def;
            # a class/dict attribute lookup is out of reach for now.
            target = self._nearest_def(key, use_lineno)
            if target is not None:
                return self._resolve_node(target, use_lineno, _hops + 1)
        return None, None

    def _positional_param_names(self, callee_name: str) -> Optional[List[str]]:
        """Ordered positional-allowed param names of a constructor, via
        inspect.signature on the real class — allowlist only."""
        module = self.import_map.get(callee_name)
        if not module:
            return None
        if module.split(".")[0] not in SIGNATURE_ALLOWLIST:
            return None
        try:
            mod = importlib.import_module(module)
            cls = getattr(mod, callee_name, None)
            if cls is None:
                return None
            sig = inspect.signature(cls.__init__)
        except Exception:
            return None
        names = []
        for n, p in sig.parameters.items():
            if n == "self":
                continue
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY,
                          inspect.Parameter.POSITIONAL_OR_KEYWORD):
                names.append(n)
        return names

    def _call_at(self, lineno: int, callee_tail: Optional[str] = None) -> Optional[ast.Call]:
        """A Call node that spans lineno; if callee_tail given, prefer one whose
        callee ends with that name (the model class)."""
        hits = [c for c in self.calls
                if c.lineno <= lineno <= (getattr(c, "end_lineno", c.lineno) or c.lineno)]
        if callee_tail:
            named = [c for c in hits if _unparse(c.func).split(".")[-1] == callee_tail]
            if named:
                return named[0]
        return hits[0] if hits else None

    def _keyword_node(self, lineno: int, name: str) -> Optional[ast.AST]:
        """A keyword `name=<value>` in any call spanning lineno."""
        for c in self.calls:
            end = getattr(c, "end_lineno", c.lineno) or c.lineno
            if c.lineno <= lineno <= end:
                for kw in c.keywords:
                    if kw.arg == name:
                        return kw.value
        return None

    def _dict_value_node(self, name: str, lineno: int) -> Optional[ast.AST]:
        """Value for key `name` in a dict literal spanning lineno (the `**params`
        case: lineno points at the dict)."""
        for d in self.dicts:
            end = getattr(d, "end_lineno", d.lineno) or d.lineno
            if d.lineno <= lineno <= end:
                for k, v in zip(d.keys, d.values):
                    if isinstance(k, ast.Constant) and k.value == name:
                        return v
        return None

    def _unpacked_dict_node(self, name: str, model: str, use_lineno: int) -> Optional[ast.AST]:
        """model(**X) near use_lineno -> resolve X to its nearest-preceding dict,
        return X[name]'s value node."""
        call = self._call_at(use_lineno, model)
        if call is None:
            return None
        for kw in call.keywords:
            if kw.arg is None and isinstance(kw.value, ast.Name):  # **X
                dict_node = self._nearest_def(kw.value.id, call.lineno)
                if isinstance(dict_node, ast.Dict):
                    for k, v in zip(dict_node.keys, dict_node.values):
                        if isinstance(k, ast.Constant) and k.value == name:
                            return v
        return None

    def _positional_dict_node(self, name: str, model: str, use_lineno: int) -> Optional[ast.AST]:
        """A hyperparameter dict passed POSITIONALLY to a train function --
        `lgb.train(params, ...)`, `xgb.train({...}, ...)` -- rather than unpacked
        with `**`. Scan the call's positional args for a dict (an inline literal, or
        a Name resolving to its nearest-preceding dict) that holds `name`, and return
        that key's value node."""
        call = self._call_at(use_lineno, model)
        if call is None:
            return None
        for arg in call.args:
            dict_node = None
            if isinstance(arg, ast.Dict):
                dict_node = arg
            elif isinstance(arg, ast.Name):
                cand = self._nearest_def(arg.id, call.lineno)
                if isinstance(cand, ast.Dict):
                    dict_node = cand
            if dict_node is not None:
                for k, v in zip(dict_node.keys, dict_node.values):
                    if isinstance(k, ast.Constant) and k.value == name:
                        return v
        return None

    # ---- public ------------------------------------------------------------

    def resolve_entry(self, entry: dict) -> Optional[dict]:
        """Turn one LLM entry into a confirmed hyperparameter record, or a
        status='unresolved' record when the value can't be resolved to a literal
        (design §5: flag, don't emit)."""
        name = entry["name"]
        model = entry.get("model")
        lineno = int(entry["lineno"])
        passed = entry.get("passed_as", "keyword")

        node = None
        if passed in ("reference", "attribute"):
            node = self._nearest_def(entry.get("ref") or name, lineno)
        elif passed == "positional":
            names = self._positional_param_names(model) if model else None
            call = self._call_at(lineno, model)
            if names and name in names and call is not None:
                idx = names.index(name)
                if idx < len(call.args):
                    node = call.args[idx]
        else:  # keyword, incl. **params unpack and positional-dict train calls
            node = (self._keyword_node(lineno, name)
                    or self._dict_value_node(name, lineno)
                    or self._unpacked_dict_node(name, model, lineno)
                    or self._positional_dict_node(name, model, lineno))

        if node is None:
            return {"name": name, "model": model, "lineno": lineno,
                    "value": None, "type": None, "status": "unresolved"}

        value, vtype = self._resolve_node(node, lineno)
        if vtype is None:
            return {"name": name, "model": model, "lineno": lineno,
                    "value": None, "type": None, "status": "unresolved"}

        rec = {"name": name, "value": value, "type": vtype,
               "model": model, "lineno": lineno, "status": "ok"}
        # anti-hallucination cross-check (design §5): AST wins on mismatch
        seen = entry.get("value_seen", None)
        if seen is not None and seen != value:
            rec["llm_mismatch"] = {"value_seen": seen, "resolved": value}
        return rec


def resolve_all(source: str, llm_entries: List[dict]) -> List[dict]:
    r = Resolver(source)
    return [r.resolve_entry(e) for e in llm_entries]


# --------------------------------------------------------------------------- #
# LLM input shaping
# --------------------------------------------------------------------------- #

def model_generation_block(source: str, stages) -> str:
    """Render ONLY the model_generation lines, each prefixed with its real 1-based
    line number, as the LLM input for hyperparameter identification. The line
    numbers are load-bearing: the LLM echoes them back so the resolver knows
    where each value lives (design §4)."""
    lines = source.splitlines()
    want = set()
    for b in stages:
        if b.get("stage") == "model_generation":
            want.update(range(b["start"], b["end"] + 1))
    rendered = [f"{n:>4}: {lines[n - 1]}" for n in sorted(want) if 1 <= n <= len(lines)]
    return "\n".join(rendered)


# --------------------------------------------------------------------------- #
# orchestration (the whole task)
# --------------------------------------------------------------------------- #

def extract(source: str, stages, models, quiet: bool = True) -> List[dict]:
    """LLM-first hyperparameter extraction: the LLM identifies which
    model_generation args are training hyperparameters and locates each; the
    Resolver reads the authoritative value from the AST (never the LLM). Emits
    GT-shaped records (name, value, type, model, lineno); an entry whose value
    can't be resolved to a literal is logged and dropped (grammar needs a literal
    default)."""
    block = model_generation_block(source, stages)
    entries = label_hyperparameters(block, models=models, quiet=quiet)
    resolver = Resolver(source)
    out, unresolved = [], []
    for e in entries:
        rec = resolver.resolve_entry(e)
        if rec and rec.get("status") == "ok":
            if rec.get("llm_mismatch"):
                print(f"  [cross-check] {rec['name']}@{rec['lineno']}: LLM saw "
                      f"{rec['llm_mismatch']['value_seen']!r}, AST has "
                      f"{rec['llm_mismatch']['resolved']!r} — using AST")
            out.append({k: rec[k] for k in ("name", "value", "type", "model", "lineno")})
        else:
            unresolved.append(e)
    if unresolved:
        names = ", ".join(f"{e.get('name')}@{e.get('lineno')}" for e in unresolved)
        print(f"  [unresolved, dropped] {names}")
    
    print(out)
    return out


if __name__ == "__main__":
    # facts-only debug: resolve a hand-written entries.json against a script,
    # no API call (the LLM half is exercised through the pipeline).
    args = sys.argv[1:]
    if not args:
        print("Usage: python hyperparameters.py <script.py> <entries.json>")
        sys.exit(1)
    src = Path(args[0]).read_text(encoding="utf-8")
    entries = json.loads(Path(args[1]).read_text()) if len(args) > 1 else []
    print(json.dumps(resolve_all(src, entries), indent=2, default=str))
