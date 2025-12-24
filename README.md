# Local LLaMA3-Chinese DPO Inference & Training Toolkit (macOS / Apple Silicon)

一个面向 **macOS（Apple Silicon / M 系列）** 的本地大模型 **DPO 训练 + LoRA 推理 + 可视化交互** 工具，  
支持 **LLaMA3-Chinese-8B-Instruct** 及其 DPO / PEFT 微调结果的加载、推理与合并。

> Designed for local experimentation, research, and personal alignment training.

---

## ✨ Features | 功能特性

### ✅ Core Features | 核心功能
- 🚀 **Base Model + LoRA / DPO Adapter 加载**
- 🧠 **DPO（Direct Preference Optimization）微调支持**
- 🖥️ **Gradio 可视化推理界面**
- 🍎 **Apple Silicon (MPS) 原生支持**
- ⚡ **FP16 / FP32 自动推理适配（macOS）**
- 🔀 **Adapter 合并并导出完整模型（Merge & Save）**
- 🧩 **完整 HuggingFace / PEFT 生态兼容**

### 🧪 Training & Inference
- 支持 **人工打分偏好数据集（chosen / rejected）**
- 本地 DPO 训练（无 CUDA 也可跑）
- 推理参数可视化调节（temperature / top_p / repetition_penalty 等）
- 支持 CLI / GUI 双模式使用

---

## 🖥️ Environment | 运行环境

- **OS**: macOS (Apple Silicon M1 / M2 / M3)
- **Python**: 3.8 / 3.9（推荐与训练环境一致）
- **Device**: MPS / CPU
- **GPU**: Apple GPU（非 CUDA）

---

## 📦 Dependencies | 依赖

```bash
pip install -U \
  torch \
  transformers \
  peft \
  accelerate \
  trl \
  datasets \
  gradio
⚠️ 注意：
macOS 不支持 CUDA / bitsandbytes GPU 量化
本项目 默认不使用 4bit / 8bit 量化
FP16 仅用于推理（MPS 支持）
🚀 Quick Start | 快速开始
1️⃣ 推理（可视化 UI）
python gui_inference.py
启动后在浏览器访问：
http://127.0.0.1:7860
你可以：
指定 Base Model 路径
加载 DPO / LoRA Adapter
调节推理参数
Merge 并导出完整模型
2️⃣ 纯命令行推理（简化版）
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import torch

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    torch_dtype=torch.float16
)

model = PeftModel.from_pretrained(model, ADAPTER_PATH)
model.to("mps").eval()

inputs = tokenizer("你好，你是谁？", return_tensors="pt").to("mps")
out = model.generate(**inputs, max_new_tokens=200)
print(tokenizer.decode(out[0], skip_special_tokens=True))
🧠 About DPO | 关于 DPO
DPO（Direct Preference Optimization）是一种无需显式 Reward Model 的偏好对齐方法：
数据形式：(prompt, chosen, rejected)
更稳定、实现更简单
非常适合 个人对齐 / 本地价值观微调
本项目即基于真实人工打分数据进行 DPO 训练。
⚠️ Known Limitations | 已知限制
❌ 不支持 CUDA / bitsandbytes GPU 量化
⚠️ FP16 仅推荐用于推理
🐢 8B 模型在 CPU 下推理较慢（推荐 MPS）
👤 Author | 作者
GitHub: emo空气
GitHub (EN): emoair
Built with patience, trial-and-error, and a lot of debugging on macOS 🍎
⭐ Acknowledgements | 致谢
HuggingFace Transformers
TRL / PEFT Team
Meta LLaMA
Open-source community
