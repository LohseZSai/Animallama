# -*- coding: utf-8 -*-
import torch
from PIL import Image
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
import warnings
import os
# 忽略一些不影响结果的警告
warnings.filterwarnings("ignore")

def main():
    # --- 1. 设置模型路径 ---
    # 确认这个路径是你存放InternVL模型的正确路径
    model_path = "/data1/xiepuxuan/codes/daily2/pretrained_models/models--OpenGVLab--InternVL-Chat-V1-5"
    
    print(f"开始加载模型: {model_path}")

    # --- 2. 加载模型和分词器 (使用4-bit量化) ---
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16
    )

    try:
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
    except Exception as e:
        print(f"加载模型时出错: {e}")
        print("请确认模型路径是否正确，以及是否已完整下载。")
        return

    # --- 3. 准备一张测试图片 ---
    # 模型文件夹里自带了测试图片，我们直接使用它
    # 确认这张测试图片存在
    test_image_path = f"{model_path}/examples/image1.jpg"
    if not os.path.exists(test_image_path):
        print(f"测试图片未找到: {test_image_path}")
        print("请确认模型已完整下载，或者更换为一张你自己的图片路径。")
        return
        
    image = Image.open(test_image_path).convert('RGB')
    print(f"已加载测试图片: {test_image_path}")
    print("------------------------------------------")

    # --- 4. 开始交互式问答循环 ---
    while True:
        try:
            # 获取用户输入的问题
            prompt_text = input("请输入你的问题 (输入 'exit' 或 'quit' 退出): ")
            
            if prompt_text.lower() in ['exit', 'quit']:
                print("再见！")
                break

            # 定义模型的推理参数
            generation_config = {
                'do_sample': True,  # 使用采样，让回答更多样性
                'top_p': 0.8,
                'top_k': 40,
                'temperature': 0.8,
                'num_beams': 1,
                'max_new_tokens': 512, # 允许模型生成更长的回答
            }

            # 调用模型进行推理
            print("模型正在思考，请稍候...")
            response, history = model.chat(tokenizer, image, prompt_text, generation_config)
            
            # 打印模型的回答
            print("\n模型回答:")
            print(response)
            print("------------------------------------------")

        except Exception as e:
            print(f"推理时发生错误: {e}")
            break

if __name__ == "__main__":
    main()