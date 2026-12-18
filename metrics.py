"""Metric extraction — the whole task in one component.

LLM-first, mirroring hyperparameters. Identifying a reported metric is a MEANING
problem, not a syntax one: the vocabulary of metric calls is open (every library
adds its own), method semantics differ across libraries (`.score`/`.evaluate`/
`.compute`), custom wrappers hide the real call behind indirection we proved (in
stage labelling) can't be followed deterministically, derived metrics
(`rmse = sqrt(mse)`) are a semantic judgment, and hand-written formulas can't be
recognised from variable names. So the LLM identifies every reported metric; this
module only owns the FACTS it genuinely can:

  * model_evaluation_block — shapes the LLM input from (source, stages)
  * resolve_metrics — anchors each LLM-claimed metric to a REAL source line
    (anti-hallucination), validates semanticType against the closed ExtremeXP
    enum, normalises kind/type, dedups
  * extract() — orchestration: shape input -> identify (LLM) -> anchor (AST)

Division of labor (project principle): deterministic code owns FACTS, the LLM
owns MEANING. The catalog that used to CLASSIFY is gone; a tiny unambiguous set
survives only as a cross-check that FLAGS (never silently overrides) an LLM
semanticType disagreement, the same spirit as the hyperparameter value check.

Output feeds ExtremeXP `define metric NAME { (semanticType T;)? kind K; type ID; }`
(task_grammar.tx). semanticType is OPTIONAL and has exactly 5 values; kind + type
are REQUIRED.

Facts-only debug CLI (no API): python metrics.py <script.py> <entries.json>
"""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path
from typing import List, Optional

from llm_labeller import label_metrics

# The closed ExtremeXP semanticType enum. The LLM may tag a metric with one of
# these or null; anything else is coerced to null so the DSL stays valid.
SEMANTIC_TYPES = {
    "ML_Accuracy", "ML_Recall", "ML_Precision", "ML_F1Score", "Model_TrainingTime",
}

VALID_KINDS = {"single-value", "series"}

# NOT a classifier (the LLM classifies). Only the handful of callees whose
# meaning is unambiguous across every library, kept to FLAG an obvious LLM
# mislabel — we print the disagreement, we do not override. Incompleteness here
# is fine by design: it is a sanity check, not the source of truth.
_SEMANTIC_CROSSCHECK = {
    "accuracy_score": "ML_Accuracy",
    "balanced_accuracy_score": "ML_Accuracy",
    "top_k_accuracy_score": "ML_Accuracy",
    "f1_score": "ML_F1Score",
    "precision_score": "ML_Precision",
    "recall_score": "ML_Recall",
}


# --------------------------------------------------------------------------- #
# LLM input shaping
# --------------------------------------------------------------------------- #

def model_evaluation_block(source: str, stages) -> str:
    """Render ONLY the model_evaluation lines, each prefixed with its real 1-based
    line number, as the LLM input for metric identification. The line numbers are
    load-bearing: the LLM echoes them back so we can anchor each metric to real
    source (mirrors hyperparameters.model_generation_block)."""
    lines = source.splitlines()
    want = set()
    for b in stages:
        if b.get("stage") == "model_evaluation":
            want.update(range(b["start"], b["end"] + 1))
    rendered = [f"{n:>4}: {lines[n - 1]}" for n in sorted(want) if 1 <= n <= len(lines)]
    return "\n".join(rendered)


# --------------------------------------------------------------------------- #
# the deterministic anchor (FACTS half) — no classification, only validation
# --------------------------------------------------------------------------- #

def resolve_metrics(source: str, entries: List[dict]) -> List[dict]:
    """Turn raw LLM metric claims into confirmed records.

    Facts this owns (the LLM owns everything else):
      - lineno must point at a REAL line in the file (else the claim is a
        hallucination and is dropped);
      - semanticType must be one of the 5 ExtremeXP values, else the metric is
        OUT OF SCOPE and dropped (METRIC_RULES §1 criterion 4);
      - kind must be single-value | series (defaulted);
      - a disagreement with the unambiguous cross-check set is FLAGGED.
    Dedups on (name, semanticType); sorts by line.
    """
    lines = source.splitlines()
    n_lines = len(lines)

    out, seen, dropped, dropped_untyped = [], set(), [], []
    for e in entries:
        name = e.get("name")
        lineno = e.get("lineno")
        if not name or lineno is None:
            continue
        try:
            lineno = int(lineno)
        except (TypeError, ValueError):
            continue
        # anti-hallucination: the cited line must exist in the source.
        if not (1 <= lineno <= n_lines):
            dropped.append(f"{name}@{lineno}")
            continue

        # Scope: we extract ONLY metrics that map to one of the 5 ExtremeXP
        # semanticType values (METRIC_RULES §1 criterion 4). A metric with no
        # ExtremeXP type (RMSE/MAE/R2/AUC/log-loss/...) is out of scope -> drop it.
        st = e.get("semantic_type")
        if st not in SEMANTIC_TYPES:
            dropped_untyped.append(f"{name}@{lineno}")
            continue
        kind = e.get("kind") if e.get("kind") in VALID_KINDS else "single-value"
        metric_fn = e.get("metric_fn") or name

        rec = {
            "name": name,
            "metric_fn": metric_fn,
            "semantic_type": st,
            "kind": kind,
            "type": "float",
            "lineno": lineno,
            "source_line": lines[lineno - 1].strip(),
        }

        # cross-check FLAG (does not override the LLM): only for the unambiguous
        # callees everyone agrees on. Match on the callee tail.
        tail = str(metric_fn).split(".")[-1].split("(")[0]
        expected = _SEMANTIC_CROSSCHECK.get(tail)
        if expected is not None and st != expected:
            rec["semantic_mismatch"] = {"llm": st, "crosscheck": expected}

        key = (name, st)
        if key in seen:
            continue
        seen.add(key)
        out.append(rec)

    out.sort(key=lambda m: m["lineno"])
    if dropped:
        print(f"  [hallucinated line, dropped] {', '.join(dropped)}")
    if dropped_untyped:
        print(f"  [no ExtremeXP type, out of scope] {', '.join(dropped_untyped)}")
    return out


# --------------------------------------------------------------------------- #
# orchestration (the whole task)
# --------------------------------------------------------------------------- #

def extract(source: str, stages, ml_problem: Optional[str] = None,
            models=None, quiet: bool = True) -> List[dict]:
    """LLM-first metric extraction: the LLM identifies every reported evaluation
    metric over the model_evaluation lines (named calls, methods, in-file or
    imported wrappers, derived, or hand-written math) and maps each to the closed
    ExtremeXP semanticType enum; this module anchors each claim to a real source
    line and validates the enum/kind (never classifies)."""
    block = model_evaluation_block(source, stages)
    entries = label_metrics(block, ml_problem=ml_problem, models=models, quiet=quiet)
    out = resolve_metrics(source, entries)
    for rec in out:
        if rec.get("semantic_mismatch"):
            mm = rec["semantic_mismatch"]
            print(f"  [cross-check] {rec['name']}@{rec['lineno']}: LLM typed "
                  f"{mm['llm']!r}, unambiguous callee suggests {mm['crosscheck']!r} "
                  f"— keeping LLM, flagged for review")
    # strip the internal flag from the emitted records
    clean = [{k: v for k, v in r.items() if k != "semantic_mismatch"} for r in out]
    print(f"{len(clean)} metric(s) found.")

    print(clean)
    return clean


def _format_table(metrics: List[dict]) -> str:
    if not metrics:
        return "(no metrics found)"
    header = f"{'name':<18} {'metric_fn':<24} {'semanticType':<16} {'kind':<12} {'line':>4}"
    rows = [header, "-" * len(header)]
    for m in metrics:
        rows.append(f"{m['name']:<18} {str(m['metric_fn']):<24} "
                    f"{str(m['semantic_type'] or '-'):<16} {m['kind']:<12} {m['lineno']:>4}")
    rows.append("-" * len(header))
    rows.append(f"{len(metrics)} metric(s). The LLM identified these; code anchored "
                f"each to a real line and validated the ExtremeXP semanticType enum.")
    return "\n".join(rows)


if __name__ == "__main__":
    # facts-only debug: anchor a hand-written entries.json against a script, no
    # API call (the LLM half is exercised through the pipeline).
    args = sys.argv[1:]
    if not args:
        print("Usage: python metrics.py <script.py> <entries.json>")
        print("  (entries.json = the metric claims an LLM would return; no API call)")
        sys.exit(1)
    src = Path(args[0]).read_text(encoding="utf-8")
    entries = json.loads(Path(args[1]).read_text()) if len(args) > 1 else []
    recs = resolve_metrics(src, entries)
    if "--json" in args:
        print(json.dumps(recs, indent=2, default=str))
    else:
        print(_format_table(recs))
