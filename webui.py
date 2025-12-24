"""
gui_inference.py
本地 Gradio 推理程序 —— 适配 Mac M 系列 (MPS)
功能：
- 加载 base model 与 adapter (PEFT/LoRA)
- 可视化控件：prompt、max_new_tokens、temperature、top_p、repetition_penalty、do_sample
- 加载/卸载 adapter、Merge&Save（把 adapter 合并进 base 并保存）
- 显示设备/精度/状态
- 简单日志输出
"""

import os
import time
import traceback
import torch
import gradio as gr
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

# ====== 默认路径（请按需修改） ======
DEFAULT_BASE = "/Users/air/PycharmProjects/PythonProject3/量化/AI/Llama3-Chinese-8B-Instruct"
DEFAULT_ADAPTER = "/Users/air/PycharmProjects/PythonProject3/量化/AI/dpo_output/checkpoint-6"

# 全局变量（由 UI 控制）
global_state = {
    "tokenizer": None,
    "base_model": None,
    "model": None,
    "base_model_name": DEFAULT_BASE,
    "adapter_path": DEFAULT_ADAPTER,
    "device": "mps" if torch.backends.mps.is_available() else "cpu",
    "use_half_for_inference": True,   # 会在 MPS 上自动启用
    "loaded_adapter": False,
}

def log(msg, logs_box=None):
    t = time.strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{t}] {msg}"
    print(line)
    if logs_box is not None:
        # prepend latest message
        logs = logs_box.value or ""
        logs_box.value = line + "\n" + logs
    return line

# ====== 加载模型函数 ======
def load_models(base_model_name: str, adapter_path: str, logs_box=None):
    """
    加载 tokenizer、base model、并（可选）加载 adapter（PEFT）。
    在 MPS 上会尝试把模型转为半精度以节省显存（仅用于推理）。
    """
    try:
        log("开始加载 tokenizer ...", logs_box)
        tokenizer = AutoTokenizer.from_pretrained(base_model_name, use_fast=False)
        # ensure pad_token exists
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        log("开始加载 base 模型（可能需要一些时间）...", logs_box)
        # 对推理我们优先尝试 fp16 权重以节省显存（仅当在 MPS/支持的 device）
        device = global_state["device"]
        use_half = (device == "mps") and global_state["use_half_for_inference"]

        dtype = torch.float16 if use_half else torch.float32
        # low_cpu_mem_usage helps reduce peak CPU memory while loading
        base_model = AutoModelForCausalLM.from_pretrained(
            base_model_name,
            torch_dtype=dtype,
            low_cpu_mem_usage=True
        )

        model = base_model
        loaded_adapter = False

        # 如果 path 存在且是 adapter，尝试加载 adapter
        if adapter_path and os.path.exists(adapter_path):
            try:
                log(f"发现 adapter：{adapter_path}，正在加载 PEFT adapter ...", logs_box)
                model = PeftModel.from_pretrained(base_model, adapter_path)
                loaded_adapter = True
            except Exception as e:
                log("加载 adapter 失败，使用 base 模型继续。错误信息：" + str(e), logs_box)
                # fallback to base_model
                model = base_model
                loaded_adapter = False
        else:
            log("没有找到 adapter 路径或路径不存在，已只加载 base 模型。", logs_box)

        # 将模型移动到设备并设置精度
        log(f"将模型移动到设备：{device}，use_half={use_half}", logs_box)
        model.to(device)
        if use_half:
            try:
                model.half()  # 在 MPS 上通常可用
            except Exception as e:
                log("model.half() 失败，继续使用当前精度。错误：" + str(e), logs_box)

        # 更新全局状态
        global_state.update({
            "tokenizer": tokenizer,
            "base_model": base_model,
            "model": model,
            "base_model_name": base_model_name,
            "adapter_path": adapter_path,
            "loaded_adapter": loaded_adapter,
        })

        status = f"加载完成。device={device}, adapter_loaded={loaded_adapter}, dtype={dtype}"
        log(status, logs_box)
        return status
    except Exception as e:
        tb = traceback.format_exc()
        log("加载模型出错：" + str(e), logs_box)
        log(tb, logs_box)
        return "加载模型失败： " + str(e)

# ====== 生成函数 ======
def generate_text(prompt: str,
                  max_new_tokens: int,
                  temperature: float,
                  top_p: float,
                  repetition_penalty: float,
                  do_sample: bool,
                  logs_box=None):
    """
    使用已经加载的 model/tokenizer 生成文本
    """
    try:
        if global_state["model"] is None or global_state["tokenizer"] is None:
            return "请先点击【加载模型】按钮加载模型（base + adapter）"

        tokenizer = global_state["tokenizer"]
        model = global_state["model"]
        device = global_state["device"]

        log(f"收到 prompt(len={len(prompt)}). 生成参数: max_new_tokens={max_new_tokens}, temperature={temperature}, top_p={top_p}, rep_penalty={repetition_penalty}, do_sample={do_sample}", logs_box)

        # 编码
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, padding=False).to(device)

        # 生成
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=do_sample,
                temperature=temperature,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.pad_token_id,
            )

        text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        log("生成完成，长度：" + str(len(text)), logs_box)
        return text
    except Exception as e:
        tb = traceback.format_exc()
        log("生成出错：" + str(e), logs_box)
        log(tb, logs_box)
        return "生成失败: " + str(e)

# ====== 合并 adapter 并保存（可选） ======
def merge_and_save(save_dir: str, logs_box=None):
    """
    将加载的 adapter 合并进 base model 并保存为完整模型（以便以后直接加载完整模型）
    """
    try:
        if global_state["model"] is None:
            return "未加载模型"

        model = global_state["model"]
        base_model = global_state["base_model"]
        # 如果是 PeftModel，尝试 merge_and_unload（会返回 base model）
        if hasattr(model, "merge_and_unload"):
            log("开始 merge_and_unload ...", logs_box)
            merged = model.merge_and_unload()
            # merged 是一个普通 transformers 模型
            os.makedirs(save_dir, exist_ok=True)
            merged.save_pretrained(save_dir)
            # 也保存 tokenizer
            global_state["tokenizer"].save_pretrained(save_dir)
            log("合并并保存完成: " + save_dir, logs_box)
            return "合并并保存完成: " + save_dir
        else:
            # 如果没有 merge_and_unload，尝试直接调用 base_model.save_pretrained (adapter 未合并)
            log("当前 PeftModel 无 merge_and_unload 方法，尝试保存 base_model（注意：adapter 未合并）", logs_box)
            os.makedirs(save_dir, exist_ok=True)
            base_model.save_pretrained(save_dir)
            global_state["tokenizer"].save_pretrained(save_dir)
            return "保存 base_model（adapter 未合并）到: " + save_dir
    except Exception as e:
        tb = traceback.format_exc()
        log("合并或保存失败：" + str(e), logs_box)
        log(tb, logs_box)
        return "合并保存失败: " + str(e)

# ====== UI 布局（Gradio） ======
def build_ui():
    with gr.Blocks(title="Local LLM Inference - Visual UI") as demo:
        gr.Markdown("## 本地可视化推理（支持 base + adapter / PEFT）")
        with gr.Row():
            with gr.Column(scale=1):
                base_input = gr.Textbox(label="Base 模型路径或名称", value=global_state["base_model_name"], lines=1)
                adapter_input = gr.Textbox(label="Adapter (PEFT) 路径（若无可留空）", value=global_state["adapter_path"], lines=1)
                load_btn = gr.Button("加载模型（Base + Adapter）", variant="primary")
                merge_dir = gr.Textbox(label="Merge & Save 到目录（例如 ./merged_model）", value="./merged_model", lines=1)
                merge_btn = gr.Button("Merge & Save")
                status = gr.Textbox(label="状态 / 日志（顶部为最新）", interactive=False, lines=6, elem_id="status_box")
                # give logs_box as same Textbox (we will write into it)
                logs_box = status

                gr.HTML("<small>设备信息会在加载后显示。若使用 M 系列，程序会尝试使用 FP16 推理以节省显存。</small>")

            with gr.Column(scale=2):
                prompt = gr.Textbox(label="Prompt（输入要让模型回答的文本）", lines=6, value="你好，介绍一下你自己。")
                with gr.Row():
                    max_tokens = gr.Slider(minimum=16, maximum=1024, value=200, step=1, label="max_new_tokens")
                    temp = gr.Slider(minimum=0.1, maximum=1.5, value=0.8, step=0.05, label="temperature")
                with gr.Row():
                    top_p = gr.Slider(minimum=0.1, maximum=1.0, value=0.9, step=0.01, label="top_p")
                    rep_pen = gr.Slider(minimum=0.5, maximum=2.0, value=1.2, step=0.05, label="repetition_penalty")
                sample_toggle = gr.Checkbox(value=True, label="Use sampling (do_sample)")
                gen_btn = gr.Button("Generate")
                clear_logs = gr.Button("清空日志")

                output = gr.Textbox(label="模型输出", lines=12)

        # 事件绑定
        def on_load_click(b_model, a_path):
            # update status and global path
            global_state["base_model_name"] = b_model
            global_state["adapter_path"] = a_path
            s = load_models(b_model, a_path, logs_box)
            # return status text to status box
            return s

        load_btn.click(on_load_click, inputs=[base_input, adapter_input], outputs=[status])

        def on_gen_click(prompt_text, max_t, temperature, top_p_v, rep_penalty_v, do_sample_v):
            res = generate_text(prompt_text, int(max_t), float(temperature), float(top_p_v), float(rep_penalty_v), bool(do_sample_v), logs_box)
            return res

        gen_btn.click(on_gen_click, inputs=[prompt, max_tokens, temp, top_p, rep_pen, sample_toggle], outputs=[output])

        def on_merge_click(save_dir):
            return merge_and_save(save_dir, logs_box)

        merge_btn.click(on_merge_click, inputs=[merge_dir], outputs=[status])

        def on_clear_logs():
            logs_box.value = ""
            return ""

        clear_logs.click(on_clear_logs, inputs=None, outputs=[status])

        # initial status
        status.value = f"Ready. device={global_state['device']}. 点击加载模型开始。"

    return demo

if __name__ == "__main__":
    demo = build_ui()
    # 本地运行（可改 host/port）
    demo.launch(server_name="127.0.0.1", server_port=7860, share=False)
