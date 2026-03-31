from __future__ import annotations

import json
from pathlib import Path
from statistics import mean
from typing import Any, Dict, List

import pandas as pd

from qa_system import QASystem

BASE_DIR = Path(__file__).resolve().parent
TEST_SET_PATH = BASE_DIR / "test_questions.json"
OUTPUT_PATH = BASE_DIR / "evaluation_report.csv"


def keyword_hit(answer: str, expected_keywords: List[str]) -> bool:
    return any(keyword in answer for keyword in expected_keywords)


def run_evaluation() -> pd.DataFrame:
    if not TEST_SET_PATH.exists():
        raise FileNotFoundError("未找到 test_questions.json，请先准备测试集。")

    test_set: List[Dict[str, Any]] = json.loads(TEST_SET_PATH.read_text(encoding="utf-8"))
    qa = QASystem()
    rows = []
    try:
        for item in test_set:
            result = qa.answer(item["question"])
            is_correct = keyword_hit(result["answer"], item.get("expected_keywords", []))
            rows.append({
                "question": item["question"],
                "answer": result["answer"],
                "expected_keywords": ", ".join(item.get("expected_keywords", [])),
                "matched": is_correct,
                "retrieval_time": result["retrieval_time"],
                "generation_time": result["generation_time"],
                "total_time": result["total_time"],
            })
    finally:
        qa.close()

    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")
    accuracy = df["matched"].mean() if not df.empty else 0
    avg_time = mean(df["total_time"]) if not df.empty else 0
    print(f"Top1 关键词命中准确率：{accuracy:.2%}")
    print(f"平均总耗时：{avg_time:.2f}s")
    print(f"报告已保存到：{OUTPUT_PATH}")
    return df


if __name__ == "__main__":
    run_evaluation()
