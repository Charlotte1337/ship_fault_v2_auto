# 船舶装备故障诊断智能问答系统（轻微改代码版）

这个版本基于你原有代码做了以下增强：

- 去掉了 `HybridRetriever` 的重复定义
- 把路径和 Neo4j 配置统一放进 `config.yaml`
- 增加了同义词归一化 `synonyms.json`
- 补上了 `build_index.py`，支持知识导入后重建 FAISS 索引
- 增加了 `evaluate.py`，支持生成测试报告
- 前端新增“检索依据”展示，更贴合竞赛的可解释性要求
- 知识导入格式扩成：`设备;现象;原因;方案;注意事项`

## 启动

```bash
pip install -r requirements.txt
streamlit run app.py
```

## 首次使用前

请确认以下文件存在：

- `models/bge-small-zh-v1.5/`
- `models/qwen2.5-0.5b-instruct-q4_K_M.gguf`
- `faiss_index.bin`
- `index_meta.pkl`

如果新增了图谱知识，请执行：

```bash
python build_index.py
```

## 评测

```bash
python evaluate.py
```

会输出 `evaluation_report.csv`。


## 云部署新增文件
本项目已补充以下 Render Docker 部署文件：

- Dockerfile
- start.sh
- .dockerignore
- render.yaml

### Render 部署时建议设置的环境变量
- `AURA_HOST`：你的 Neo4j AuraDB 主机名
- `AURA_PORT`：通常填 `7687`

### 部署说明
1. 将项目上传到 GitHub
2. 在 Render 中创建 Web Service
3. 选择 `Docker` 环境
4. 配置 `AURA_HOST` 和 `AURA_PORT`
5. 部署完成后访问 Render 分配的 URL


## 自动下载模型版说明

这个版本不需要把大模型上传到 GitHub。

### Render 环境变量
- `AURA_HOST`：你的 Neo4j AuraDB 主机名
- `AURA_PORT`：通常填 `7687`
- `MODEL_URL`：GGUF 模型直链下载地址
- `EMBEDDING_ZIP_URL`：`bge-small-zh-v1.5` 文件夹压缩包的直链下载地址

### 文件下载规则
- GGUF 模型会下载到：`models/qwen2.5-0.5b-instruct-q4_k_m.gguf`
- 向量模型使用 zip 包下载并自动解压到：`models/bge-small-zh-v1.5/`

### 注意
- `models/` 已加入 `.dockerignore`
- 第一次部署会先下载模型，所以启动会慢一些
