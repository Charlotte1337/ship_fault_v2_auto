from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import List

import pandas as pd
import streamlit as st
from neo4j import GraphDatabase
from streamlit_agraph import Config, Edge, Node, agraph

from build_index import rebuild_vector_index
from config_loader import load_config
from export_utils import export_to_pdf, export_to_word
from qa_system import QASystem

CONFIG = load_config()
BASE_DIR = Path(__file__).resolve().parent

st.set_page_config(
    page_title=CONFIG["app"]["title"],
    page_icon=CONFIG["app"]["page_icon"],
    layout=CONFIG["app"]["layout"],
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
.main-header {font-size: 2.4rem !important; font-weight: 700; color: #1E3A8A; margin-bottom: 0.4rem;}
.sub-header {font-size: 1.05rem !important; color: #334155; margin-bottom: 1rem;}
.answer-box {background-color: #F8FAFC; border-left: 4px solid #2563EB; padding: 1rem; border-radius: 8px; color: #000000;}
.evidence-box {background-color: #F8FAFC; border: 1px solid #CBD5E1; padding: 0.8rem; border-radius: 8px; margin-bottom: 0.6rem;}
.metric-box {background-color: #EFF6FF; padding: 0.8rem; border-radius: 8px; text-align: center; color: #000000;}
small.hint {color: #64748B;}
</style>
""",
    unsafe_allow_html=True,
)


def init_state() -> None:
    defaults = {
        "history": [],
        "feedback": {},
        "theme": "浅色",
        "page": "main",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


init_state()


@st.cache_resource(show_spinner=False)
def get_qa() -> QASystem:
    return QASystem()


@st.cache_data(show_spinner=False)
def get_default_questions() -> List[str]:
    return [
        "发动机无法启动可能原因？",
        "液压系统漏油怎么处理？",
        "船舶电气突然断电如何排查？",
        "舵机无法响应怎么诊断？",
    ]


qa = get_qa()


def add_knowledge_to_neo4j(device: str, phenomenon: str, cause: str, solution: str, note: str = "") -> None:
    neo4j_cfg = CONFIG["neo4j"]
    driver = GraphDatabase.driver(neo4j_cfg["uri"], auth=(neo4j_cfg["user"], neo4j_cfg["password"]))
    database = neo4j_cfg.get("database", "neo4j")
    with driver.session(database=database) as session:
        session.run(
            """
            MERGE (d:设备 {name: $device})
            MERGE (p:故障现象 {phenomenon: $phenomenon})
            ON CREATE SET p.name = $phenomenon
            MERGE (c:故障原因 {cause: $cause})
            ON CREATE SET c.name = $cause
            MERGE (s:维修步骤 {solution: $solution})
            ON CREATE SET s.name = $solution
            MERGE (n:注意事项 {note: $note})
            ON CREATE SET n.name = CASE WHEN $note = '' THEN '通用注意事项' ELSE $note END
            MERGE (d)-[:关联现象]->(p)
            MERGE (p)-[:可能由]->(c)
            MERGE (c)-[:对应维修]->(s)
            MERGE (s)-[:注意]->(n)
            """,
            device=device,
            phenomenon=phenomenon,
            cause=cause,
            solution=solution,
            note=note,
        )
    driver.close()



def process_uploaded_text(raw_text: str) -> str:
    success = 0
    for line in raw_text.splitlines():
        if not line.strip():
            continue
        parts = [part.strip() for part in line.split(";")]
        if len(parts) < 4:
            continue
        device, phenomenon, cause, solution = parts[:4]
        note = parts[4] if len(parts) > 4 else ""
        if all([device, phenomenon, cause, solution]):
            add_knowledge_to_neo4j(device, phenomenon, cause, solution, note)
            success += 1
    if success == 0:
        return "未识别到有效知识条目。建议格式：设备;现象;原因;方案;注意事项"
    rebuild_msg = rebuild_vector_index()
    return f"成功导入 {success} 条知识。{rebuild_msg}"



def answer_to_lines(question: str, result: dict) -> List[str]:
    lines = [
        f"时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"问题：{question}",
        "",
        result["answer"],
        "",
        f"归一化问题：{result['normalized_query']}",
        f"检索耗时：{result['retrieval_time']}s",
        f"生成耗时：{result['generation_time']}s",
        f"总耗时：{result['total_time']}s",
    ]
    if result.get("retrieved_nodes"):
        lines.append("")
        lines.append("检索依据：")
        for idx, node in enumerate(result["retrieved_nodes"], start=1):
            name = node.get("props", {}).get("name") or node.get("props", {}).get("phenomenon") or node.get("props", {}).get("cause") or "未知实体"
            lines.append(f"{idx}. {','.join(node.get('labels', []))} | {name} | score={node.get('hybrid_score', 0)}")
    return lines


with st.sidebar:
    st.title("🚢 系统面板")
    st.markdown("#### 📚 知识库管理")
    st.caption("推荐导入格式：设备;现象;原因;方案;注意事项")
    uploaded = st.file_uploader("上传故障案例 txt", type=["txt"])
    if uploaded and st.button("导入知识", use_container_width=True):
        text = uploaded.getvalue().decode("utf-8")
        st.success(process_uploaded_text(text))

    st.markdown("#### 🧪 评测文件")
    if st.button("执行内置测试集", use_container_width=True):
        try:
            import evaluate
            df = evaluate.run_evaluation()
            st.success(f"评测完成，共 {len(df)} 条问题。")
        except Exception as exc:
            st.error(f"评测失败：{exc}")

    st.markdown("#### 📦 竞赛交付提醒")
    st.markdown(
        "- 已支持证据展示\n- 已支持图谱可视化\n- 已支持测试报告生成\n- 建议补充知识图谱设计文档"
    )

    if st.button("导出对话历史 JSON", use_container_width=True):
        history_str = json.dumps(st.session_state.history, ensure_ascii=False, indent=2)
        st.download_button(
            label="点击下载 JSON",
            data=history_str,
            file_name=f"history_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
            mime="application/json",
            use_container_width=True,
        )

st.markdown(f'<div class="main-header">{CONFIG["app"]["title"]}</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">面向竞赛交付的轻量化版本：配置化、可解释、可评测、可扩展</div>', unsafe_allow_html=True)

question = st.text_input(
    "请输入故障问题",
    placeholder="例如：发动机无法启动是什么原因？",
    label_visibility="collapsed",
)

example_cols = st.columns(len(get_default_questions()))
for idx, q in enumerate(get_default_questions()):
    with example_cols[idx]:
        if st.button(q, key=f"example_{idx}", use_container_width=True):
            question = q

ask = st.button("🚀 开始诊断", type="primary", use_container_width=True)

if ask and question:
    with st.spinner("正在检索知识图谱并生成诊断结果..."):
        result = qa.answer(question)

    st.markdown(f"### ❓ 用户问题\n{question}")
    st.markdown('<div class="answer-box">', unsafe_allow_html=True)
    st.markdown(result["answer"])
    st.markdown("</div>", unsafe_allow_html=True)

    stat_cols = st.columns(4)
    stats = result["retrieval_stats"]
    stat_cols[0].metric("关键词命中", stats.keyword_hits)
    stat_cols[1].metric("向量命中", stats.vector_hits)
    stat_cols[2].metric("融合返回", stats.hybrid_hits)
    stat_cols[3].metric("总耗时", f"{result['total_time']:.2f}s")

    st.markdown("### 🔎 检索依据")
    if result["retrieved_nodes"]:
        for idx, node in enumerate(result["retrieved_nodes"], start=1):
            props = node.get("props", {})
            title = props.get("name") or props.get("phenomenon") or props.get("cause") or f"结果{idx}"
            st.markdown('<div class="evidence-box">', unsafe_allow_html=True)
            st.markdown(f"**{idx}. {title}**")
            st.markdown(f"- 标签：{', '.join(node.get('labels', []))}")
            st.markdown(f"- 综合得分：{node.get('hybrid_score', 0)}")
            for evidence in node.get("evidence", []):
                st.markdown(f"- {evidence}")
            relationships = node.get("relationships", [])
            if relationships:
                st.markdown("- 关联路径：")
                for rel in relationships[:5]:
                    related_name = rel.get("related_props", {}).get("name") or rel.get("related_props", {}).get("phenomenon") or rel.get("related_props", {}).get("cause") or rel.get("related_props", {}).get("solution") or "未知实体"
                    st.markdown(f"  - {rel.get('type', '关联')} → {related_name}")
            st.markdown("</div>", unsafe_allow_html=True)
    else:
        st.info("未检索到可展示的证据。")

    st.markdown("### 🔗 图谱可视化")
    if result["retrieved_nodes"]:
        nodes = [Node(id="query", label=question[:18], size=30, color="#FF6B6B", shape="dot")]
        edges = []
        added = {"query"}
        for node in result["retrieved_nodes"]:
            node_id = str(node["node_id"])
            node_name = node.get("props", {}).get("name") or node.get("props", {}).get("phenomenon") or node.get("props", {}).get("cause") or node.get("props", {}).get("solution") or "未知实体"
            if node_id not in added:
                nodes.append(Node(id=node_id, label=node_name[:16], size=24, color="#4ECDC4", shape="dot"))
                added.add(node_id)
            edges.append(Edge(source="query", target=node_id, label="命中", color="#2563EB"))
            for rel in node.get("relationships", [])[:4]:
                rel_id = str(rel["related_node_id"])
                rel_name = rel.get("related_props", {}).get("name") or rel.get("related_props", {}).get("phenomenon") or rel.get("related_props", {}).get("cause") or rel.get("related_props", {}).get("solution") or "关联实体"
                if rel_id not in added:
                    nodes.append(Node(id=rel_id, label=rel_name[:14], size=18, color="#96CEB4", shape="square"))
                    added.add(rel_id)
                edges.append(Edge(source=node_id, target=rel_id, label=rel.get("type", "关联"), color="#F7DC6F"))
        agraph(
            nodes=nodes,
            edges=edges,
            config=Config(
                width=1100,
                height=520,
                directed=True,
                physics=True,
                stabilize=True,
                nodeHighlightBehavior=True,
                highlightColor="#F7B733",
            ),
        )
    else:
        st.info("当前无图谱节点可视化。")

    st.markdown("### 📤 导出报告")
    report_lines = answer_to_lines(question, result)
    pdf_buf = export_to_pdf(report_lines)
    word_buf = export_to_word(report_lines)
    exp1, exp2 = st.columns(2)
    exp1.download_button(
        label="📄 导出 PDF",
        data=pdf_buf,
        file_name=f"故障诊断_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
        mime="application/pdf",
        use_container_width=True,
    )
    exp2.download_button(
        label="📝 导出 Word",
        data=word_buf,
        file_name=f"故障诊断_{datetime.now().strftime('%Y%m%d_%H%M%S')}.docx",
        mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        use_container_width=True,
    )

    st.session_state.history.append(
        {
            "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "question": question,
            "answer": result["answer"],
            "total_time": result["total_time"],
            "normalized_query": result["normalized_query"],
        }
    )

if st.session_state.history:
    st.markdown("### 📜 历史对话")
    history_df = pd.DataFrame(st.session_state.history)
    for idx, row in history_df.iloc[::-1].iterrows():
        with st.expander(f"{row['time']} | {row['question']} | {row['total_time']:.2f}s"):
            st.markdown(f"**归一化问题**：{row['normalized_query']}")
            st.markdown(row["answer"])

st.markdown("---")
st.caption("建议后续再补：知识图谱设计文档、源代码调用关系图、Windows 可执行打包与演示视频。")
