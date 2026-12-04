"""Attach benchmark grades without changing effGen execution status."""
import json
from pathlib import Path


def attach_grade(path, row, case=None, scorer_source=None):
    path = Path(path)
    if not path.exists():
        return False
    result = json.loads(path.read_text(encoding="utf-8"))
    grade = {
        "scorer": row.get("scorer"), "score": row.get("score"),
        "correct": row.get("correct"), "expected_answer": row.get("expected"),
        "extracted_answer": row.get("extracted_answer"),
        "execution_success": row.get("execution_success"),
        "scorer_source": scorer_source,
    }
    if case:
        grade["benchmark"] = case.get("benchmark")
        if "dataset_variant" in case:
            grade["dataset_variant"] = case["dataset_variant"]
    if row.get("scoring_error"):
        grade["error"] = row["scoring_error"]
    result["benchmark_evaluation"] = grade
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)
    return True
