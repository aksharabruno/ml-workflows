"""Chunk-classification pipeline: script -> stage-labeled results (+ optional task files).

Flow (see also the llm_labeler / ast_chunker / task_generator modules):
  ast_chunker  splits the script into logical units
  llm_labeler  asks the LLM to label each chunk (never emits line numbers)
  ast_chunker  resolves / derives / merges the labels into line-level stages
  -> results/stage_results/<stem>_result.json  (stages[], hyperparameters[], metrics[])
  Every run also extracts hyperparameters (AST candidates labeled by the LLM) and
  metrics (AST calls matched against a catalog — deterministic, no LLM call).
  With --decompose, task_generator then decomposes the script into executable
  task files under results/generated/<stem>/.

Usage:
  python pipeline.py <path>              # classify + extract hyperparameters
  python pipeline.py <path> --decompose   # ... + generate task files
  python pipeline.py --all               # classify every file in ground_truth.json
  python pipeline.py --all --decompose    # ... + generate task files for each
Score results with: python evaluate.py
The --all sweep only runs files that have a ground_truth.json entry, so it never
touches a script whose ground truth has not been written yet (R30).
"""

import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(_REPO_ROOT))

from ast_chunker import chunk_source, resolve_labels, expand_to_lines, lines_to_stages, dump_tree
from candidate_extractor import extract_candidates
from metric_extractor import extract_metrics
from llm_labeller import label_chunks, label_hyperparameters
import task_generator

DATA_DIR = _REPO_ROOT / "data"
RESULTS_ROOT = _REPO_ROOT / "results"
RESULTS_DIR = RESULTS_ROOT / "stage_results"


def extract_hyperparameters(source: str, models, quiet: bool = True):
    """AST candidates (facts) + LLM labels (meaning), joined by id into the
    confirmed hyperparameters for this script. Value stays the AST's; role and
    the is-hyperparameter verdict are the LLM's. `models` enriches the prompt
    with the catalog when a detected model matches."""
    candidates = extract_candidates(source)
    labels = label_hyperparameters(candidates, models=models, quiet=quiet)
    model_names = {m.split(".")[-1] for m in (models or [])}
    out = []
    for c in candidates:
        lab = labels.get(c["id"])
        if not (lab and lab["is_hyperparameter"]):
            continue
        # The model/estimator object itself is NOT a hyperparameter — it is
        # already recorded in `models`, and only its configuration arguments
        # (n_estimators=..., C=...) are tunable. Drop a construction call whose
        # callee names a detected model (e.g. `model = LogisticRegression()`).
        if c["resolution"] == "call" and c.get("callee") \
                and c["callee"].split("(")[0].split(".")[-1] in model_names:
            continue
        # One value field: the resolved literal, else the source expression.
        # `resolution` says which; value_repr only duplicated the literal.
        value = c["value"] if c["resolution"] == "literal" else c["value_repr"]
        out.append({
            "name": c["name"],
            "role": lab["role"],
            "resolution": c["resolution"],
            "value": value,
            "lineno": c["lineno"],
        })
    return out


def run(input_path: Path, quiet: bool = False, decompose: bool = False):
    source = input_path.read_text(encoding="utf-8")
    chunks = chunk_source(source)
    
    #if not quiet:
    #    print(dump_tree(chunks))                # pre-labeling view; debugging

    # --- LLM labeling (llm_labeler owns the model interaction) ---
    parsed, llm_labels = label_chunks(source, chunks, quiet=quiet)
    
    #if not quiet:
    #    print(llm_labels)                       # raw LLM output; debugging

    # --- resolve/derive/merge into line-level stages (ast_chunker) ---
    resolved = resolve_labels(chunks, llm_labels)
    stages = lines_to_stages(expand_to_lines(source, chunks, resolved))
    
    #if not quiet:
    #    print(dump_tree(chunks, labels=resolved))  # final stages; debugging

    n_llm = sum(1 for c in chunks if c["llm"])
    result = {
        "file": input_path.name,
        "is_ml_training_workflow": parsed.get("is_ml_training_workflow", False),
        "ml_problem": parsed.get("ml_problem", "unknown"),
        "models": parsed.get("models", []),
        "stages": stages,
    }

    if result["is_ml_training_workflow"]:
        try:
            result["hyperparameters"] = extract_hyperparameters(
                source, result["models"], quiet=quiet)
        except Exception as exc:
            print(f"{input_path.name}: hyperparameter extraction skipped — {exc}")
            result["hyperparameters"] = []
        # metrics are deterministic (catalog, no LLM) — the "outputs" half
        try:
            result["metrics"] = extract_metrics(source, ml_problem=result["ml_problem"])
        except Exception as exc:
            print(f"{input_path.name}: metric extraction skipped — {exc}")
            result["metrics"] = []
    else:
        result["hyperparameters"] = []
        result["metrics"] = []

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / f"{input_path.stem}_result.json"
    out_path.write_text(json.dumps(result, indent=2))
    print(f"{input_path.name}: {len(stages)} blocks, "
          f"{n_llm}/{len(chunks)} chunks LLM-labeled, "
          f"{len(result['hyperparameters'])} hyperparameter(s), "
          f"{len(result['metrics'])} metric(s) -> {out_path.name}")

    # --- optional downstream: decompose into task files ---
    # Only training workflows decompose into per-stage tasks; inference-only or
    # non-ML scripts have no training stages to route, so skip them (gated on the
    # pipeline's own prediction — GT is unavailable for arbitrary inputs).
    if decompose and result["is_ml_training_workflow"]:
        try:
            task_generator.generate(input_path, mode=str(RESULTS_DIR))
        except (Exception, SystemExit) as exc:
            # a decomposition failure (UNSUPPORTED / etc.) must not void the
            # results we already wrote, nor stop a batch run.
            print(f"{input_path.name}: decomposition skipped — {exc}")
    elif decompose:
        print(f"{input_path.name}: decomposition skipped — not a training workflow.")

    return result


def corpus_files():
    """Files with a ground_truth.json entry (R30: GT written before we run)."""
    gt = json.loads((DATA_DIR / "ground_truth.json").read_text())
    test_dir = DATA_DIR / "test_data"
    for entry in gt:
        name = entry.get("file_name")
        if not name:
            continue
        path = test_dir / name
        if path.exists():
            yield path
        else:
            print(f"[skip] {name}: not found in test_data/")


def run_all(decompose: bool = False):
    files = list(corpus_files())
    suffix = " (+ task files)" if decompose else ""
    print(f"Running chunk pipeline on {len(files)} file(s){suffix}...\n")
    ok = failed = 0
    for path in files:
        try:
            # every file is classified + has its hyperparameters extracted;
            # --decompose also generates task files (fail-safe per file).
            run(path, quiet=True, decompose=decompose)
            ok += 1
        except Exception as exc:  # keep going; one bad file shouldn't stop the sweep
            print(f"{path.name}: FAILED — {exc}")
            failed += 1
    print(f"\nDone: {ok} ok, {failed} failed.")


if __name__ == "__main__":
    args = sys.argv[1:]
    if not args:
        print("Usage:")
        print("  python pipeline.py <path>             # classify + extract hyperparameters")
        print("  python pipeline.py <path> --decompose # ... + generate task files")
        print("  python pipeline.py --all              # every file in ground_truth.json")
        print("  python pipeline.py --all --decompose  # ... + generate task files for each")
        sys.exit(1)

    if args[0] in ("--all", "-a"):
        run_all(decompose="--decompose" in args)
    else:
        p = Path(args[0])
        if not p.exists():
            print(f"File not found: {p}")
            sys.exit(1)
        run(p, decompose="--decompose" in args)
