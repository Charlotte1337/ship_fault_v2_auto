from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any, Dict, List

import faiss
import numpy as np
from neo4j import GraphDatabase
from sentence_transformers import SentenceTransformer

from config_loader import load_config


def node_to_text(labels: List[str], props: Dict[str, Any]) -> str:
    return " | ".join([
        f"标签：{','.join(labels)}",
        f"名称：{props.get('name', '')}",
        f"现象：{props.get('phenomenon', '')}",
        f"原因：{props.get('cause', '')}",
        f"方案：{props.get('solution', '')}",
        f"注意：{props.get('note', '')}",
    ])


def rebuild_vector_index() -> str:
    cfg = load_config()
    neo4j_cfg = cfg["neo4j"]
    driver = GraphDatabase.driver(
        neo4j_cfg["uri"], auth=(neo4j_cfg["user"], neo4j_cfg["password"])
    )

    cypher = """
    MATCH (n)
    RETURN id(n) AS node_id, labels(n) AS labels, properties(n) AS props
    ORDER BY id(n)
    """

    records: List[Dict[str, Any]] = []
    with driver.session(database=neo4j_cfg.get("database", "neo4j")) as session:
        for record in session.run(cypher):
            records.append({
                "node_id": record["node_id"],
                "labels": record["labels"],
                "props": record["props"],
            })
    driver.close()

    if not records:
        raise RuntimeError("Neo4j 中没有可用于构建索引的节点。")

    texts = [node_to_text(item["labels"], item["props"]) for item in records]
    node_ids = [item["node_id"] for item in records]
    node_metas = [{"labels": item["labels"], "props": item["props"]} for item in records]

    model = SentenceTransformer(cfg["models"]["embedding_model_path"])
    embeddings = model.encode(texts, normalize_embeddings=True).astype(np.float32)
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    faiss.write_index(index, cfg["index"]["faiss_index_path"])
    with Path(cfg["index"]["meta_path"]).open("wb") as f:
        pickle.dump({"node_ids": node_ids, "node_metas": node_metas, "texts": texts}, f)

    return f"索引重建完成，共写入 {len(records)} 个节点。"


if __name__ == "__main__":
    print(rebuild_vector_index())
