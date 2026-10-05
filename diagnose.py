"""Explain why questions fail recall@5.

Usage:
    uv run python diagnose.py <student_search_results.json> <answered.json>

Not part of the submission: keep it out of the repository.
"""
import json
import os
import sys
from collections import Counter
from typing import Any

IOU_THRESHOLD = 0.05
TOP = 5


def iou(a0: int, a1: int, b0: int, b1: int) -> float:
    """Return intersection over union of two character ranges."""
    inter = max(0, min(a1, b1) - max(a0, b0))
    union = (a1 - a0) + (b1 - b0) - inter
    return inter / union if union > 0 else 0.0


def load(path: str) -> Any:
    """Read a JSON file."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def classify(truth: dict[str, Any], found: list[dict[str, Any]]) -> str:
    """Say what happened to one ground-truth source."""
    same_file = False
    for rank, src in enumerate(found, start=1):
        if src["file_path"] != truth["file_path"]:
            continue
        same_file = True
        score = iou(
            src["first_character_index"], src["last_character_index"],
            truth["first_character_index"], truth["last_character_index"],
        )
        if score >= IOU_THRESHOLD:
            return "OK" if rank <= TOP else f"A. ranked {TOP + 1}+"
    if same_file:
        return "B. right file, wrong region"
    return "C. file never retrieved"


def main() -> None:
    """Print every failing source and a summary by cause."""
    if len(sys.argv) != 3:
        print(__doc__)
        return
    student = load(sys.argv[1])
    dataset = load(sys.argv[2])
    by_id = {r["question_id"]: r for r in student["search_results"]}

    causes: Counter[str] = Counter()
    extensions: Counter[str] = Counter()
    for q in dataset["rag_questions"]:
        result = by_id.get(q["question_id"])
        if result is None:
            causes["D. question missing from your output"] += 1
            print(f"\n[D. MISSING] {q['question']}")
            continue
        found = result["retrieved_sources"]
        for truth in q.get("sources", []):
            cause = classify(truth, found)
            causes[cause] += 1
            if cause == "OK":
                continue
            if cause.startswith("C"):
                extensions[os.path.splitext(truth["file_path"])[1]] += 1
            print(f"\n[{cause}] {q['question']}")
            print(
                f"  expected: {truth['file_path']} "
                f"[{truth['first_character_index']}:"
                f"{truth['last_character_index']}]"
            )
            for src in found[:3]:
                print(
                    f"  got:      {src['file_path']} "
                    f"[{src['first_character_index']}:"
                    f"{src['last_character_index']}]"
                )

    print("\n" + "=" * 50)
    for cause, count in sorted(causes.items()):
        print(f"{count:4d}  {cause}")
    if extensions:
        print("\nExtensions of never-retrieved files:")
        for ext, count in extensions.most_common():
            print(f"{count:4d}  {ext or '(none)'}")


if __name__ == "__main__":
    main()
