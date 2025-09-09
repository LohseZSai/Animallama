import argparse
import sys
import json
sys.path.append("../..")
sys.path.append("../../..")

from termcolor import colored
from tqdm import tqdm

import llava
from llava import conversation as clib
from llava.media import Image, Video

"""
lora 效果很差，不如全参数微调
加入部分预训练数据
需不需要lora微调视觉编码器？？
还是lora同时微调llm和视觉编码器+projector
感觉相机陷阱图像和通用数据还是存在比较大的gap
Lite
baseline:75.05
projector+llm:76.5
llm:77.8(200batch) 78.40(400batch) 80.15(600batch) 81.07(800batch) 80.54(1000batch) 81.08(1100batch) 81.17(1400batch) 81.51(1800batch) 81.85(2000batch) 83.02(2200batch) 82.34(2400batch)
83.31(2800batch) 83.97(3100batch)

Normal
baseline:75.19
projector+llm:
llm:
lora_llm
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", "-m", type=str, required=True)
    parser.add_argument("--model-base", type=str, default=None)
    parser.add_argument("--conv-mode", "-c", type=str, default="auto")
    parser.add_argument("--text", type=str)
    parser.add_argument("--media", type=str, nargs="+")
    parser.add_argument("--use-lora", type=bool, default=False)
    args = parser.parse_args()

    # Load model
    model = llava.load(args.model_path, args.model_base, use_lora=args.use_lora)

    # Set conversation mode
    clib.default_conversation = clib.conv_templates[args.conv_mode].copy()

    choice_list = ["(A)", "(B)", "(C)", "(D)"]

    with open("/data1/xiepuxuan/dataset/AnimaLLaMA/eval/choice_question.json", 'r') as f:
        questions = json.load(f)

    all_question_cnt = 0
    easy_classification_question_cnt = 0
    fine_grained_classification_question_cnt = 0
    behavior_question_cnt = 0
    count_question_cnt = 0
    correct = 0
    easy_correct = 0
    fine_grained_correct = 0
    behavior_correct = 0
    count_correct = 0
    pbar = tqdm(questions)
    for item in pbar:
        try:
            images = item['images']
            question = item['question']
            choices = item['choices']
            question_type = item['question_type']
            prompt = []
            for image in images:
                prompt.append(Image(image))
                break
            if question_type not in ['fine_grained_classification', 'easy_classification']:
                continue
            if question_type in ['fine_grained_classification', 'easy_classification', 'count']:
                text = question + "\n"
                answer = choice_list[item['answer']]
            else:
                text = question + "\n"
                answer_list = item['answer']
                sorted(answer_list)
                answer = ",".join([choice_list[i] for i in answer_list])
            # text += "".join(choices)
            prompt.append(text)
            # Generate response
            response = model.generate_content(prompt)
            # 将response、image和answer保存到文件中
            with open("/data1/xiepuxuan/dataset/AnimaLLaMA/eval/choice_question_result.jsonl", 'a') as f:
                f.write(json.dumps({
                    "response": response,
                    "images": images,
                    "answer": choices[item['answer']]
                }, indent=4) + '\n')
        except:
            continue

if __name__ == "__main__":
    main()