"""
Evaluate pipeline results against ground_truth.json.

Reads results/stage_results/<stem>_result.json for each script entry in the ground truth.

Stage scoring unit: line × stage.
  - Only lines covered by a ground-truth range are scored (predictions are
    gap-free by design, so unlabeled ground-truth lines carry no signal).
  - Glue lines (blank, comment-only, bare print) are masked out so boundary
    placement inside glue never counts for or against the model.
  - Ranges are clamped to the actual file length.

Also reports file-level accuracy for ml_problem and is_ml_training_workflow.
"""

import json
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
DATA_DIR = REPO_ROOT / "data"
RESULTS_ROOT = REPO_ROOT / "results"
GROUND_TRUTH_PATH = DATA_DIR / "ground_truth.json"
RESULTS_DIR = RESULTS_ROOT / "stage_results"
TEST_DATA_DIR = DATA_DIR / "test_data"


def is_glue(line: str) -> bool:
    stripped = line.strip()
    return (
        not stripped
        or stripped.startswith("#")
        or stripped.startswith("print(")
        or stripped.startswith("print ")
    )


def expand_gt(stage_labels: dict) -> dict[int, set[str]]:
    """Expand {"1-5": "stage", "7": "stage"} to per-line label sets."""
    by_line: dict[int, set[str]] = defaultdict(set)
    for key, label in stage_labels.items():
        parts = key.split("-")
        start = int(parts[0])
        end = int(parts[1]) if len(parts) > 1 else start
        for lineno in range(start, end + 1):
            by_line[lineno].add(label)
    return by_line


def expand_pred(stages: list) -> dict[int, set[str]]:
    """Expand result "stages" blocks to per-line label sets."""
    by_line: dict[int, set[str]] = defaultdict(set)
    for block in stages:
        for lineno in range(block["start"], block["end"] + 1):
            by_line[lineno].add(block["stage"])
    return by_line


def print_table(tp, fp, fn, title: str):
    all_labels = sorted(tp.keys() | fp.keys() | fn.keys())
    if not all_labels:
        print(f"\n{title}: no data.\n")
        return

    col = 36
    print(f"\n{'─' * (col + 32)}")
    print(f"  {title}")
    print(f"{'─' * (col + 32)}")
    print(f"{'Stage':<{col}} {'P':>6} {'R':>6} {'F1':>6}   {'TP':>4} {'FP':>4} {'FN':>4}")
    print(f"{'─' * (col + 32)}")

    total_tp = total_fp = total_fn = 0
    for label in all_labels:
        t, f_p, f_n = tp[label], fp[label], fn[label]
        p = t / (t + f_p) if (t + f_p) > 0 else 0.0
        r = t / (t + f_n) if (t + f_n) > 0 else 0.0
        f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
        print(f"{label:<{col}} {p:>6.2f} {r:>6.2f} {f1:>6.2f}   {t:>4} {f_p:>4} {f_n:>4}")
        total_tp += t
        total_fp += f_p
        total_fn += f_n

    micro_p = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    micro_r = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    micro_f1 = 2 * micro_p * micro_r / (micro_p + micro_r) if (micro_p + micro_r) > 0 else 0.0
    print(f"{'─' * (col + 32)}")
    print(f"{'MICRO OVERALL':<{col}} {micro_p:>6.2f} {micro_r:>6.2f} {micro_f1:>6.2f}   {total_tp:>4} {total_fp:>4} {total_fn:>4}")


def coarse_problem(label: str) -> str:
    """Collapse subtype labels (e.g. classification-binary) to the base problem
    type, so coarse scoring ignores the binary/multiclass distinction."""
    label = (label or "unknown").strip().lower()
    if label.startswith("classification"):
        return "classification"
    if label.startswith("regression"):
        return "regression"
    return label


def evaluate():
    with open(GROUND_TRUTH_PATH) as f:
        ground_truth = json.load(f)

    # Positives need stage_labels to be line-scorable; negatives (no stage_labels)
    # are still evaluated — they count toward workflow detection only.
    entries = [
        e for e in ground_truth
        if e["file_type"] == "script"
        and (e.get("stage_labels") or not e.get("is_ml_training_workflow", True))
    ]

    tp: dict[str, int] = defaultdict(int)
    fp: dict[str, int] = defaultdict(int)
    fn: dict[str, int] = defaultdict(int)

    problem_correct = 0
    problem_coarse_correct = 0
    problem_mismatches: list[tuple[str, str, str, bool]] = []
    workflow_correct = 0
    evaluated = 0
    positives_evaluated = 0  # denominator for ml_problem (negatives excluded)

    print(f"Evaluating {len(entries)} script entries...\n")
    print(f"{'File':<22} {'lines':>5} {'match':>5} {'acc':>6}   {'ml_problem':<28} {'wf':>3}")
    print("─" * 78)

    for entry in entries:
        stem = Path(entry["file_name"]).stem
        result_path = RESULTS_DIR / f"{stem}_result.json"
        source_path = TEST_DATA_DIR / entry["file_name"]

        if not result_path.exists():
            print(f"{entry['file_name']:<22} [skip] no result — run pipeline.py first.")
            continue
        if not source_path.exists():
            print(f"{entry['file_name']:<22} [skip] source not found in test_data/.")
            continue

        with open(result_path) as f:
            result = json.load(f)
        source_lines = source_path.read_text(encoding="utf-8").splitlines()
        n_lines = len(source_lines)

        gt_by_line = expand_gt(entry["stage_labels"]) if entry.get("stage_labels") else {}
        pred_by_line = expand_pred(result.get("stages", []))

        # Pre-registered rule (evaluation design, 2026-07-23): negatives count
        # toward workflow detection only — no line-level scoring.
        if not entry.get("is_ml_training_workflow", True):
            gt_by_line = {}

        file_agree = 0
        file_scored = 0
        for lineno, true_labels in sorted(gt_by_line.items()):
            if lineno > n_lines or is_glue(source_lines[lineno - 1]):
                continue
            pred_labels = pred_by_line.get(lineno, set())
            for stage in true_labels:
                if stage in pred_labels:
                    tp[stage] += 1
                else:
                    fn[stage] += 1
            for stage in pred_labels - true_labels:
                fp[stage] += 1
            file_scored += 1
            if pred_labels == true_labels:
                file_agree += 1

        acc = file_agree / file_scored if file_scored else 0.0

        is_positive = entry.get("is_ml_training_workflow", True)
        gt_problem = entry.get("ml_problem", "unknown")
        pred_problem = result.get("ml_problem", "unknown")

        # ml_problem is scored on positives only; negatives count toward workflow
        # detection only (pre-registered rule, evaluation design 2026-07-23).
        if is_positive:
            problem_ok = gt_problem == pred_problem
            problem_correct += problem_ok
            coarse_ok = coarse_problem(gt_problem) == coarse_problem(pred_problem)
            problem_coarse_correct += coarse_ok
            if not problem_ok:
                problem_mismatches.append((entry["file_name"], gt_problem, pred_problem, coarse_ok))
            problem_str = pred_problem + ("" if problem_ok else f" (gt: {gt_problem})")
            positives_evaluated += 1
        else:
            problem_str = pred_problem + " (neg)"

        wf_ok = entry.get("is_ml_training_workflow") == result.get("is_ml_training_workflow")
        workflow_correct += wf_ok

        print(f"{entry['file_name']:<22} {file_scored:>5} {file_agree:>5} {acc:>6.2f}   {problem_str:<28} {'ok' if wf_ok else 'X':>3}")
        evaluated += 1

    print_table(tp, fp, fn, "Stage labeling (per line, glue masked)")

    if evaluated:
        if positives_evaluated:
            print(f"\nml_problem (subtype exact):   {problem_correct}/{positives_evaluated}  (positives only)")
            print(f"ml_problem (coarse type):     {problem_coarse_correct}/{positives_evaluated}  (positives only)")
        print(f"is_ml_training_workflow:      {workflow_correct}/{evaluated}  (incl. {evaluated - positives_evaluated} negatives)")
        if problem_mismatches:
            print("\nml_problem mismatches:")
            for name, gt_p, pred_p, coarse_ok in problem_mismatches:
                kind = "subtype only" if coarse_ok else "COARSE WRONG"
                print(f"  {name:<22} pred={pred_p:<26} gt={gt_p:<26} [{kind}]")
    print(f"\nFiles evaluated: {evaluated} / {len(entries)}")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:  # optional: score a different results dir (ablations)
        _p = Path(sys.argv[1])
        RESULTS_DIR = _p if _p.is_absolute() else REPO_ROOT / _p
    evaluate()
