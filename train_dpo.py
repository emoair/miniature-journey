import os
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig
from trl import DPOTrainer, DPOConfig

# —— 配置部分 —— #
model_name = "/Users/air/PycharmProjects/PythonProject3/量化/AI/Llama3-Chinese-8B-Instruct"  # 你的 LLaMA3 模型

# tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False)
tokenizer.pad_token = tokenizer.eos_token

# 模型——正常 FP16 加载（不量化）
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float16,  # 用 FP16 减少显存
    low_cpu_mem_usage=True
)

# LoRA 配置（只训练 adapter 层）
lora_config = LoraConfig(
    r=8,
    lora_alpha=32,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)

# 加载数据集（你自己的 DPO 格式 jsonl）
dataset = load_dataset("json", data_files="dpo_data.jsonl")["train"]

# DPO 训练配置
training_args = DPOConfig(
    output_dir="./dpo_output",
    per_device_train_batch_size=1,
    gradient_accumulation_steps=8,
    learning_rate=5e-5,
    num_train_epochs=2,
    logging_steps=10,
    save_steps=500,
    optim="adamw_torch",
    fp16=False
)

# 构造 Trainer
trainer = DPOTrainer(
    model=model,
    ref_model=None,   # 如果有 reference model 可传
    args=training_args,
    train_dataset=dataset,
    tokenizer=tokenizer,
    peft_config=lora_config,
)

# 启动训练
trainer.train()
