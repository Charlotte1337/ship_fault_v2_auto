from __future__ import annotations

import time
from typing import Any, Dict, List

from hybrid_retriever import HybridRetriever
from llm_generator import LocalLLM


class QASystem:
    def __init__(self) -> None:
        self.retriever = HybridRetriever()
        self.llm = LocalLLM()

    @staticmethod
    def _format_node(node: Dict[str, Any], idx: int) -> str:
        props = node.get("props", {})
        labels = ",".join(node.get("labels", []))
        rel_lines = []
        for rel in node.get("relationships", []):
            related_name = rel.get("related_props", {}).get("name") or rel.get("related_props", {}).get("phenomenon") or rel.get("related_props", {}).get("cause") or rel.get("related_props", {}).get("solution") or "未知关联实体"
            rel_lines.append(f"- {rel.get('type', '关联')} -> {related_name}")
        relation_text = "\n".join(rel_lines) if rel_lines else "- 无显式关联"
        return (
            f"【检索结果 {idx}】\n"
            f"标签：{labels}\n"
            f"名称：{props.get('name', '未知')}\n"
            f"故障现象：{props.get('phenomenon', '')}\n"
            f"故障原因：{props.get('cause', '')}\n"
            f"维修方案：{props.get('solution', '')}\n"
            f"注意事项：{props.get('note', '')}\n"
            f"综合分数：{node.get('hybrid_score', 0)}\n"
            f"证据：{'；'.join(node.get('evidence', []))}\n"
            f"关联路径：\n{relation_text}"
        )

    def format_context(self, retrieved_nodes: List[Dict[str, Any]]) -> str:
        if not retrieved_nodes:
            return "未检索到相关船舶故障知识。"
        return "\n\n".join(self._format_node(node, idx + 1) for idx, node in enumerate(retrieved_nodes))

    def answer(self, question: str) -> Dict[str, Any]:
        start_retrieval = time.time()
        retrieval_bundle = self.retriever.hybrid_search(question)
        retrieval_time = round(time.time() - start_retrieval, 4)
        retrieved_nodes = retrieval_bundle["retrieved_nodes"]

        if not self.retriever.is_ship_related(retrieval_bundle["normalized_query"]):
            return {
                "question": question,
                "normalized_query": retrieval_bundle["normalized_query"],
                "answer": "未识别到与船舶装备故障相关的领域关键词，请重新描述设备、现象或故障部位。",
                "retrieved_nodes": [],
                "retrieval_time": retrieval_time,
                "generation_time": 0.0,
                "total_time": retrieval_time,
                "no_knowledge": True,
                "retrieval_stats": retrieval_bundle["stats"],
                "context": "",
            }

        if not retrieved_nodes:
            return {
                "question": question,
                "normalized_query": retrieval_bundle["normalized_query"],
                "answer": "当前知识图谱未检索到相关证据，建议补充案例或人工复核。",
                "retrieved_nodes": [],
                "retrieval_time": retrieval_time,
                "generation_time": 0.0,
                "total_time": retrieval_time,
                "no_knowledge": True,
                "retrieval_stats": retrieval_bundle["stats"],
                "context": "",
            }

        context = self.format_context(retrieved_nodes)
        start_generation = time.time()
        prompt = self.llm.format_prompt(question, context)
        answer = self.llm.generate(prompt)
        generation_time = round(time.time() - start_generation, 4)
        total_time = round(retrieval_time + generation_time, 4)

        return {
            "question": question,
            "normalized_query": retrieval_bundle["normalized_query"],
            "answer": answer,
            "retrieved_nodes": retrieved_nodes,
            "retrieval_time": retrieval_time,
            "generation_time": generation_time,
            "total_time": total_time,
            "no_knowledge": False,
            "retrieval_stats": retrieval_bundle["stats"],
            "context": context,
        }

    def close(self) -> None:
        self.retriever.close()
