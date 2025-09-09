# -*- coding: utf-8 -*-
import argparse
import torch
import json
from tqdm import tqdm
from PIL import Image
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

def main():
    # --- 1. 设置模型路径和评测数据路径 ---
    model_path = "/data1/xiepuxuan/codes/daily2/pretrained_models/models--OpenGVLab--InternVL-Chat-V1-5"
    benchmark_file_path = "/data2/xiepuxuan/dataset/AnimaLLaMA/eval/choice_question.json"
    print(f"开始加载模型: {model_path}")

    # --- 2. 加载模型和分词器 (使用4-bit量化) ---
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16
    )

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        quantization_config=quantization_config,
        trust_remote_code=True,
        device_map='auto'
    )
    model.eval()
    print("模型加载成功！")

    # --- 3. 加载评测数据 ---
    print(f"正在加载评测数据: {benchmark_file_path}")
    with open(benchmark_file_path, 'r') as f:
        questions = json.load(f)
        
    print(f"数据加载成功，共 {len(questions)} 条。")

    # --- 4. 初始化统计变量 ---
    choice_map = ["A", "B", "C", "D"]
    correct_count = 0
    total_count = 0

    # --- 5. 开始循环评测 ---
    for item in tqdm(questions, desc="评测进度"):
        try:
            # 准备图片
            image_path = item['images'][0]
            image_path = image_path.replace("/data2/xiepuxuan/dataset/", "/data2/xiepuxuan/dataset/AnimaLLaMA/")
            image = Image.open(image_path).convert('RGB')

            # 准备问题和选项
            question_text = item['question']
            choices_text = "".join([f"({choice_map[i]}) {choice.strip()}" for i, choice in enumerate(item['choices'])]).replace("\n"," ")
            
            # 构建符合InternVL聊天模板的Prompt
            prompt = f"请回答下面的问题。\n问题: {question_text}\n选项: {choices_text}\n请只输出正确选项的字母，例如：A"

            # ---- 模型推理 ----
            response, history = model.chat(
                tokenizer=tokenizer,
                query=prompt,
                image=image,
                history=None   # 初始没有对话历史
            )
            
            # 提取正确答案
            correct_answer_letter = choice_map[item['answer']]
            
            # 检查模型回答是否正确
            if response and response.strip().upper().startswith(correct_answer_letter):
                correct_count += 1
            
            total_count += 1

        except Exception as e:
            print(f"\n处理数据时发生错误: {item.get('images', ['Unknown Image'])} - 错误: {e}")
            continue

        # 动态更新进度条
        if total_count > 0:
            accuracy = 100 * correct_count / total_count
            tqdm.write(f"当前进度: {total_count}/{len(questions)} | 正确数: {correct_count} | 准确率: {accuracy:.2f}%")

    # --- 6. 打印最终结果 ---
    final_accuracy = 100 * correct_count / total_count if total_count > 0 else 0
    print("\n--- 评测完成 ---")
    print(f"总共评测了 {total_count} 条数据。")
    print(f"正确回答了 {correct_count} 条。")
    print(f"最终准确率: {final_accuracy:.2f}%")

if __name__ == "__main__":
    main()
