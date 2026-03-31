from __future__ import annotations

import json
import pickle
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

import faiss
import numpy as np
from neo4j import GraphDatabase
from sentence_transformers import SentenceTransformer

from config_loader import load_config


@dataclass
class RetrievalStats:
    keyword_hits: int
    vector_hits: int
    hybrid_hits: int


class HybridRetriever:
    def __init__(self) -> None:
        self.config = load_config()
        neo4j_cfg = self.config["neo4j"]
        retrieval_cfg = self.config["retrieval"]
        index_cfg = self.config["index"]
        model_cfg = self.config["models"]

        self.top_k_vector = retrieval_cfg["top_k_vector"]
        self.top_k_keyword = retrieval_cfg["top_k_keyword"]
        self.top_k_hybrid = retrieval_cfg["top_k_hybrid"]
        self.keyword_weight = retrieval_cfg["keyword_weight"]
        self.vector_weight = retrieval_cfg["vector_weight"]
        self.relation_limit_per_node = retrieval_cfg["relation_limit_per_node"]
        self.fulltext_index_name = neo4j_cfg["fulltext_index_name"]
        self.database = neo4j_cfg.get("database", "neo4j")

        self.driver = GraphDatabase.driver(
            neo4j_cfg["uri"], auth=(neo4j_cfg["user"], neo4j_cfg["password"])
        )
        self.vector_model = SentenceTransformer(model_cfg["embedding_model_path"])
        self.index = faiss.read_index(index_cfg["faiss_index_path"])

        with open(index_cfg["meta_path"], "rb") as f:
            self.meta = pickle.load(f)
        self.node_ids = self.meta["node_ids"]
        self.node_metas = self.meta["node_metas"]
        self.texts = self.meta["texts"]

        synonyms_path = Path(index_cfg["synonyms_path"])
        self.synonyms = json.loads(synonyms_path.read_text(encoding="utf-8")) if synonyms_path.exists() else {}

        self.ship_keywords = [
            "发动机", "液压", "电气", "船舶", "甲板", "主机", "辅机", "舵机", "发电机", "泵",
            "燃油", "滑油", "冷却", "启动", "漏油", "断电", "卡滞", "异响", "故障", "报警",
            "配电板", "电动机", "变压器", "继电器", "接触器", "熔断器"
        ]

    def normalize_query(self, query: str) -> str:
        normalized = query
        for raw, canonical in self.synonyms.items():
            normalized = normalized.replace(raw, canonical)
        return normalized

    def is_ship_related(self, query: str) -> bool:
        query_lower = query.lower()
        return any(keyword in query_lower for keyword in self.ship_keywords)

    def _extract_keywords(self, query: str) -> List[str]:
        query = re.sub(r"[，。！？、；：,.!?:;()（）【】\s]", "", query)
        core_words = [
            "发动机", "启动", "液压", "电气", "故障", "无法", "漏油", "断电", "卡滞", "异响",
            "导航", "甲板机械", "燃油", "冷却", "配电板", "继电器", "舵机", "发电机"
        ]
        keywords = [word for word in core_words if word in query]
        if not keywords:
            keywords = [query[:4], query[4:8], query[8:]] if len(query) > 8 else [query]
        return [word for word in keywords if word]

    def _keyword_search_neo4j(self, keywords: List[str]) -> Dict[int, Dict[str, Any]]:
        results: Dict[int, Dict[str, Any]] = {}
        query_text = " ".join(keywords)
        cypher = f"""
        CALL db.index.fulltext.queryNodes('{self.fulltext_index_name}', $query_text) YIELD node, score
        OPTIONAL MATCH (node)-[r]-(related)
        RETURN id(node) AS node_id,
               labels(node) AS labels,
               properties(node) AS props,
               collect(DISTINCT {{
                   type: type(r),
                   related_node_id: id(related),
                   related_labels: labels(related),
                   related_props: properties(related)
               }})[..$relation_limit] AS relationships,
               score
        ORDER BY score DESC
        LIMIT $top_k
        """
        with self.driver.session(database=self.database) as session:
            records = session.run(
                cypher,
                query_text=query_text,
                top_k=self.top_k_keyword,
                relation_limit=self.relation_limit_per_node,
            )
            for record in records:
                node_id = record["node_id"]
                results[node_id] = {
                    "node_id": node_id,
                    "labels": record["labels"],
                    "props": record["props"],
                    "relationships": record["relationships"],
                    "score": float(record["score"]),
                    "source": "keyword",
                }
        return results

    def _vector_search_faiss(self, query: str) -> Dict[int, Dict[str, Any]]:
        query_vec = self.vector_model.encode([query], normalize_embeddings=True)
        distances, indices = self.index.search(query_vec.astype(np.float32), k=self.top_k_vector)
        valid_pairs = [(int(idx), float(score)) for idx, score in zip(indices[0], distances[0]) if idx != -1]
        if not valid_pairs:
            return {}

        node_ids = [self.node_ids[idx] for idx, _ in valid_pairs]
        score_map = {self.node_ids[idx]: score for idx, score in valid_pairs}

        cypher = """
        UNWIND $node_ids AS nid
        MATCH (n) WHERE id(n) = nid
        OPTIONAL MATCH (n)-[r]-(m)
        RETURN nid,
               labels(n) AS labels,
               properties(n) AS props,
               collect(DISTINCT {
                   type: type(r),
                   related_node_id: id(m),
                   related_labels: labels(m),
                   related_props: properties(m)
               })[..$relation_limit] AS relationships
        """
        results: Dict[int, Dict[str, Any]] = {}
        with self.driver.session(database=self.database) as session:
            records = session.run(cypher, node_ids=node_ids, relation_limit=self.relation_limit_per_node)
            for record in records:
                node_id = record["nid"]
                results[node_id] = {
                    "node_id": node_id,
                    "labels": record["labels"],
                    "props": record["props"],
                    "relationships": record["relationships"],
                    "score": score_map.get(node_id, 0.0),
                    "source": "vector",
                }
        return results

    @staticmethod
    def _build_evidence(node_data: Dict[str, Any]) -> str:
        props = node_data.get("props", {})
        name = props.get("name") or props.get("phenomenon") or props.get("cause") or props.get("solution") or "未知实体"
        return f"{','.join(node_data.get('labels', []))} | {name}"

    def hybrid_search(self, raw_query: str) -> Dict[str, Any]:
        normalized_query = self.normalize_query(raw_query)
        keywords = self._extract_keywords(normalized_query)
        keyword_res = self._keyword_search_neo4j(keywords)
        vector_res = self._vector_search_faiss(normalized_query)

        scored_nodes: Dict[int, Dict[str, Any]] = {}
        for node_id, info in keyword_res.items():
            scored_nodes[node_id] = {
                "score": self.keyword_weight * info["score"],
                "data": info,
                "evidence": [f"关键词命中：{self._build_evidence(info)}"],
            }

        for node_id, info in vector_res.items():
            vector_score = self.vector_weight * info["score"]
            if node_id in scored_nodes:
                scored_nodes[node_id]["score"] += vector_score
                scored_nodes[node_id]["evidence"].append(f"向量命中：{self._build_evidence(info)}")
            else:
                scored_nodes[node_id] = {
                    "score": vector_score,
                    "data": info,
                    "evidence": [f"向量命中：{self._build_evidence(info)}"],
                }

        sorted_nodes = sorted(scored_nodes.items(), key=lambda item: item[1]["score"], reverse=True)
        final_results: List[Dict[str, Any]] = []
        for _, bundle in sorted_nodes[: self.top_k_hybrid]:
            node_data = bundle["data"]
            node_data["hybrid_score"] = round(bundle["score"], 4)
            node_data["evidence"] = bundle["evidence"]
            final_results.append(node_data)

        return {
            "normalized_query": normalized_query,
            "keywords": keywords,
            "retrieved_nodes": final_results,
            "stats": RetrievalStats(
                keyword_hits=len(keyword_res),
                vector_hits=len(vector_res),
                hybrid_hits=len(final_results),
            ),
        }

    def close(self) -> None:
        self.driver.close()
