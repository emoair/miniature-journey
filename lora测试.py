import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

# —— 配置部分 —— #
base_model_name = "/Users/air/PycharmProjects/PythonProject3/量化/AI/Llama3-Chinese-8B-Instruct"  # 你的 base 模型路径或名称
adapter_path = "/Users/air/PycharmProjects/PythonProject3/量化/AI/dpo_output/checkpoint-6"  # 你的 adapter 保存路径

# 设备
device = "mps" if torch.backends.mps.is_available() else "cpu"

# Tokenizer
tokenizer = AutoTokenizer.from_pretrained(base_model_name, use_fast=False)
tokenizer.pad_token = tokenizer.eos_token

# 载入 base 模型（FP32）
base_model = AutoModelForCausalLM.from_pretrained(
    base_model_name,
    torch_dtype=torch.float16,
)

# 把 adapter 权重融合到 base 上
model = PeftModel.from_pretrained(base_model, adapter_path)

# 移到设备
model.to(device).eval()

def generate(prompt, max_new_tokens=100):
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            top_p=0.9,
            temperature=0.8,
            repetition_penalty=0.6,
        )
    return tokenizer.decode(out[0], skip_special_tokens=True)

# 交互示例
if __name__ == "__main__":
    while True:
        q = input("User: ")
        if q.strip().lower() in ["exit","quit"]:
            break
        print("AI:", generate(q))
