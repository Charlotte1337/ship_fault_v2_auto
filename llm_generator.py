from __future__ import annotations

from llama_cpp import Llama

from config_loader import load_config


class LocalLLM:
    def __init__(self) -> None:
        config = load_config()
        model_cfg = config["models"]
        self.gen_cfg = config["generation"]
        self.llm = Llama(
            model_path=model_cfg["llm_model_path"],
            n_ctx=model_cfg["llm_n_ctx"],
            n_threads=model_cfg["llm_n_threads"],
            verbose=False,
        )

    def format_prompt(self, query: str, context: str) -> str:
        system_prompt = """你是一名专业的船舶装备故障诊断专家。请严格根据提供的知识图谱检索结果回答。
要求：
1. 若证据不足，明确写出“当前知识不足，建议补充案例或人工复核”。
2. 输出结构固定为：故障现象、可能原因、维修步骤、注意事项、检索依据、建议置信度。
3. 维修步骤必须编号。
4. 不要杜撰图谱中不存在的设备型号、参数或操作结论。"""
        return f"""<|im_start|>system
{system_prompt}
<|im_end|>
<|im_start|>user
已知检索信息：
{context}

用户问题：{query}
<|im_end|>
<|im_start|>assistant
"""

    def generate(self, prompt: str) -> str:
        output = self.llm(
            prompt,
            max_tokens=self.gen_cfg["max_new_tokens"],
            temperature=self.gen_cfg["temperature"],
            repeat_penalty=1.1,
            stop=["<|im_end|>", "<|im_start|>"],
            echo=False,
        )
        return output["choices"][0]["text"].strip()
