"""Run citation recall/precision against the starter golden set."""
from __future__ import annotations
import json
from pathlib import Path
from src.config import settings
from src.retrieval.rag import retrieve, citations_for

def main() -> None:
    rows = [json.loads(line) for line in Path("eval/golden_qa.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    recalls, precisions = [], []
    for row in rows:
        actual = {(c["celex"], c["article"]) for c in citations_for(retrieve(row["question"], corpus_version=settings.CORPUS_VERSION))}
        expected = {(c["celex"], c["article"]) for c in row["expected"]}
        recall = len(actual & expected) / len(expected) if expected else 1.0
        precision = len(actual & expected) / len(actual) if actual else 0.0
        recalls.append(recall); precisions.append(precision)
        print(f"{row['question']}\n  recall={recall:.2f} precision={precision:.2f}")
    print(f"Overall: recall={sum(recalls)/len(recalls):.2f} precision={sum(precisions)/len(precisions):.2f}")

if __name__ == "__main__":
    main()
