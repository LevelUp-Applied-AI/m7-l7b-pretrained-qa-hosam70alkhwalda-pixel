"""
Module 7 Week B — Tuesday Stretch (Honors): Adversarial QA Probe.

Reuses the QA pipeline + EM/F1 functions from `lab.py`. Implement the TODO
functions below; see the stretch page for full task description.
"""

import json
import os
import sys

import pandas as pd

# Import the lab's existing functions (we reuse build_qa_pipeline, predict_one,
# evaluate_qa, normalize_answer, exact_match, token_f1)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
import lab  # noqa: E402


def load_adversarial_set(path: str = "stretch/tuesday/adversarial_set.csv") -> pd.DataFrame:
    """
    Load the adversarial test set CSV.

    Verifies columns: qid, question, context, gold_answer, pattern_tag.
    """
    df = pd.read_csv(path)
    required = {"qid", "question", "context", "gold_answer", "pattern_tag"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"adversarial_set.csv is missing required columns: {missing}"
        )
    # Verify extractability: every gold_answer must be a literal substring of context
    bad = []
    for _, row in df.iterrows():
        if str(row["gold_answer"]) not in str(row["context"]):
            bad.append(row["qid"])
    if bad:
        raise ValueError(
            f"gold_answer is not a substring of context for qids: {bad}"
        )
    return df
 


def evaluate_adversarial(qa, df: pd.DataFrame) -> dict:
    """
    Run the QA pipeline on the adversarial set; compute aggregate + per-pattern metrics.

    Returns:
        {
          "em": float, "f1": float, "n": int,
          "per_pattern": { tag: {"em": float, "f1": float, "n": int}, ... },
          "predictions": [ ... lab.evaluate_qa-shaped entries plus pattern_tag ... ],
        }
    """
    tag_lookup = dict(zip(df["qid"].astype(str), df["pattern_tag"].astype(str)))
 
    # Reuse lab.evaluate_qa for aggregate metrics + base predictions list
    base_result = lab.evaluate_qa(qa, df)
 
    # Enrich each prediction with its pattern_tag
    predictions = []
    for pred in base_result["predictions"]:
        enriched = dict(pred)
        enriched["pattern_tag"] = tag_lookup.get(str(pred["qid"]), "unknown")
        predictions.append(enriched)
 
    # Compute per-pattern aggregates
    per_pattern: dict = {}
    for pred in predictions:
        tag = pred["pattern_tag"]
        if tag not in per_pattern:
            per_pattern[tag] = {"em_sum": 0.0, "f1_sum": 0.0, "n": 0}
        per_pattern[tag]["em_sum"] += pred["em"]
        per_pattern[tag]["f1_sum"] += pred["f1"]
        per_pattern[tag]["n"] += 1
 
    per_pattern_out = {}
    for tag, acc in per_pattern.items():
        n = acc["n"]
        per_pattern_out[tag] = {
            "em": acc["em_sum"] / n,
            "f1": acc["f1_sum"] / n,
            "n": n,
        }
 
    return {
        "em": base_result["em"],
        "f1": base_result["f1"],
        "n": base_result["n"],
        "per_pattern": per_pattern_out,
        "predictions": predictions,
    }

def main() -> None:
    """Load adversarial set, run evaluation, write predictions + metrics."""
    df = load_adversarial_set()
    qa = lab.build_qa_pipeline(lab.get_qa_model_name())
    result = evaluate_adversarial(qa, df)
 
    pred_df = pd.DataFrame(result["predictions"])
    pred_df.to_csv("stretch/tuesday/adversarial_predictions.csv", index=False)
 
    metrics = {
        "em": result["em"],
        "f1": result["f1"],
        "n": result["n"],
        "per_pattern": result["per_pattern"],
        "model": lab.get_qa_model_name(),
    }
    with open("stretch/tuesday/adversarial_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
 
    print(f"Aggregate EM = {result['em']:.4f}")
    print(f"Aggregate F1 = {result['f1']:.4f}")
    print(f"n            = {result['n']}")
    print("Per-pattern breakdown:")
    for tag, stats in result["per_pattern"].items():
        print(f"  [{tag}]  EM={stats['em']:.4f}  F1={stats['f1']:.4f}  n={stats['n']}")
 
 
if __name__ == "__main__":
    main()