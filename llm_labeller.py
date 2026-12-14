"""LLM labeling layer for the chunk pipeline.

Owns everything about talking to the model: client construction, model + token
config, the API call, and parsing the response into per-chunk stage labels. The
pipeline calls label_chunks() and never touches the anthropic SDK directly.
"""

import ast
import json
import re
from typing import Dict, Optional, Tuple

import anthropic
from dotenv import load_dotenv

from prompts import build_chunk_prompt, build_hyperparam_prompt, build_metric_prompt

load_dotenv()

MODEL = "claude-opus-4-8"
MAX_TOKENS = 8192

VALID = {
    "environment_configuration", "data_preparation", "feature_engineering",
    "model_generation", "model_evaluation", "program_structure",
}


def _parse_json_response(raw_response: str, verbose: bool = False) -> Optional[Dict]:
    """
    Attempt to extract and parse a JSON object from an LLM response.

    Strategies:
    1. Direct JSON parsing
    2. Extract JSON from markdown code blocks
    3. Extract balanced JSON objects from text
    4. Fallback to Python literal_eval for non-strict JSON

    Returns:
        dict if successful, otherwise None
    """

    def log(msg):
        if verbose:
            print(f"[JSON PARSER] {msg}")

    # ---------- 1. Direct parse ----------
    try:
        return json.loads(raw_response)
    except Exception as e:
        log(f"Direct parse failed: {e}")

    # ---------- 2. Extract from code blocks ----------
    code_blocks = re.findall(r"```(?:json)?\s*(.*?)\s*```", raw_response, re.DOTALL)

    for block in code_blocks:
        try:
            return json.loads(block)
        except Exception as e:
            log(f"Code block JSON parse failed: {e}")

    # ---------- 3. Extract balanced JSON objects ----------
    def extract_balanced_json(text: str):
        stack = []
        start = None

        for i, ch in enumerate(text):
            if ch == '{':
                if not stack:
                    start = i
                stack.append(ch)
            elif ch == '}':
                if stack:
                    stack.pop()
                    if not stack and start is not None:
                        yield text[start:i + 1]
                        start = None

    for candidate in extract_balanced_json(raw_response):
        try:
            return json.loads(candidate)
        except Exception as e:
            log(f"Balanced JSON parse failed: {e}")

    # ---------- 4. Fallback: Python-style dict ----------
    for candidate in extract_balanced_json(raw_response):
        try:
            parsed = ast.literal_eval(candidate)
            if isinstance(parsed, dict):
                return parsed
        except Exception as e:
            log(f"literal_eval failed: {e}")

    # ---------- 5. Give up ----------
    log("All parsing strategies failed")
    return None


def label_chunks(source: str, chunks, quiet: bool = False) -> Tuple[Dict, Dict[int, str]]:
    """Send the chunked script to the LLM and return (parsed, llm_labels).

    parsed      : full response dict (is_ml_training_workflow, ml_problem, chunk_labels).
    llm_labels  : {chunk_id: stage} filtered to the VALID stage set.
    """

    print("Labelling by LLM begins...")

    prompt = build_chunk_prompt(source, chunks)
    client = anthropic.Anthropic()
    response = client.messages.create(
        model=MODEL,
        max_tokens=MAX_TOKENS,
        messages=[{"role": "user", "content": prompt}],
    )
    text_block = next((b for b in response.content if b.type == "text"), None)
    if text_block is None:
        raise RuntimeError("no text block in LLM response")
    parsed = _parse_json_response(text_block.text, verbose=not quiet)
    if not parsed:
        raise RuntimeError("could not parse LLM response")

    raw = parsed.get("chunk_labels", {})
    llm_labels = {int(k): v for k, v in raw.items()
                  if isinstance(v, str) and v in VALID}
    
    print("Done!")
    return parsed, llm_labels


def label_hyperparameters(model_gen_block: str, models=None, quiet: bool = True) -> list:
    """LLM-first identification over the model_generation lines.

    The model READS the model_generation source (with real line numbers) and
    returns the training hyperparameters it finds — each located for the
    deterministic resolver (name, model, lineno, passed_as, ref, value_seen). It
    never owns a value; the resolver re-reads every literal from the AST (see
    prompts.build_hyperparam_prompt and the hyperparameters module).

    Returns a list of LLM entry dicts (possibly empty).
    """
    print("Identifying hyperparameters in script...")

    if not model_gen_block.strip():
        return []
    prompt = build_hyperparam_prompt(model_gen_block, models)
    client = anthropic.Anthropic()
    response = client.messages.create(
        model=MODEL,
        max_tokens=MAX_TOKENS,
        messages=[{"role": "user", "content": prompt}],
    )
    text_block = next((b for b in response.content if b.type == "text"), None)
    if text_block is None:
        raise RuntimeError("no text block in LLM response")
    parsed = _parse_json_response(text_block.text, verbose=not quiet)
    if not parsed:
        raise RuntimeError("could not parse LLM response")

    entries = parsed.get("hyperparameters", parsed if isinstance(parsed, list) else [])
    out = []
    for e in entries:
        if not (isinstance(e, dict) and e.get("name") and e.get("lineno") is not None):
            continue
        out.append({
            "name": e["name"],
            "model": e.get("model"),
            "lineno": int(e["lineno"]),
            "passed_as": e.get("passed_as", "keyword"),
            "ref": e.get("ref"),
            "value_seen": e.get("value_seen"),
        })

    print(f"{len(out)} hyperparameter(s) identified.")
    return out


def label_metrics(model_eval_block: str, ml_problem=None, models=None,
                  quiet: bool = True) -> list:
    """LLM-first identification over the model_evaluation lines.

    The model READS the model_evaluation source (with real line numbers) and
    returns every reported evaluation metric it finds, in any form (named call,
    method, custom wrapper, derived, or hand-written math), each mapped to the
    closed ExtremeXP semanticType enum or null. Deterministic code (the metrics
    module) only anchors each claim to a real line and validates the enum; it
    never classifies (see prompts.build_metric_prompt).

    Returns a list of LLM metric entry dicts (possibly empty).
    """
    print("Identifying metrics in script...")

    if not model_eval_block.strip():
        return []
    prompt = build_metric_prompt(model_eval_block, ml_problem=ml_problem, models=models)
    client = anthropic.Anthropic()
    response = client.messages.create(
        model=MODEL,
        max_tokens=MAX_TOKENS,
        messages=[{"role": "user", "content": prompt}],
    )
    text_block = next((b for b in response.content if b.type == "text"), None)
    if text_block is None:
        raise RuntimeError("no text block in LLM response")
    parsed = _parse_json_response(text_block.text, verbose=not quiet)
    if not parsed:
        raise RuntimeError("could not parse LLM response")

    entries = parsed.get("metrics", parsed if isinstance(parsed, list) else [])
    out = []
    for e in entries:
        if not (isinstance(e, dict) and e.get("name") and e.get("lineno") is not None):
            continue
        out.append({
            "name": e["name"],
            "metric_fn": e.get("metric_fn"),
            "semantic_type": e.get("semantic_type"),
            "kind": e.get("kind", "single-value"),
            "lineno": int(e["lineno"]),
        })

    print(f"{len(out)} metric(s) identified.")
    return out
