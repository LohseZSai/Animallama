import argparse
import sys
import json
sys.path.append(".")
sys.path.append("..")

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
            # if question_type not in ['behavior']:
            #     continue
            if question_type in ['fine_grained_classification', 'easy_classification', 'count']:
                text = question + " Please answer only the serial number of the answer, e.g. (A).\n"
                answer = choice_list[item['answer']]
            else:
                text = question + " There may be multiple correct answers, please list all the answers you think are correct, and separate them with \",\". Answer only the serial number of the answer, e.g. (A).\n"
                answer_list = item['answer']
                sorted(answer_list)
                answer = ",".join([choice_list[i] for i in answer_list])
            text += "".join(choices)
            prompt.append(text)
            # Generate response
            response = model.generate_content(prompt)
            if response == answer:
                correct += 1
                if question_type == 'easy_classification':
                    easy_correct += 1
                elif question_type == 'fine_grained_classification':
                    fine_grained_correct += 1
                elif question_type == 'behavior':
                    behavior_correct += 1
                elif question_type == 'count':
                    count_correct += 1
            all_question_cnt += 1
            if question_type == 'easy_classification':
                easy_classification_question_cnt += 1
            elif question_type == 'fine_grained_classification':
                fine_grained_classification_question_cnt += 1
            elif question_type == 'behavior':
                behavior_question_cnt += 1
            elif question_type == 'count':
                count_question_cnt += 1
            accuracy = correct / ( all_question_cnt + 1e-6)
            easy_accuracy = easy_correct / (easy_classification_question_cnt + 1e-6)
            fine_grained_accuracy = fine_grained_correct / (fine_grained_classification_question_cnt + 1e-6)
            behavior_accuracy = behavior_correct / (behavior_question_cnt + 1e-6)
            count_accuracy = count_correct / (count_question_cnt + 1e-6)
            accuracy = round(accuracy, 2)
            easy_accuracy = round(easy_accuracy, 2)
            fine_grained_accuracy = round(fine_grained_accuracy, 2)
            behavior_accuracy = round(behavior_accuracy, 2)
            count_accuracy = round(count_accuracy, 2)
            pbar.set_description(f"Acc: {accuracy}, Fine: {fine_grained_accuracy}, Beha: {behavior_accuracy}, Count: {count_accuracy}")
        except Exception as e:
            print(e)
            continue
    print(
        f"Accuracy: {accuracy}, Easy: {easy_accuracy}, Fine-grained: {fine_grained_accuracy}, Behavior: {behavior_accuracy}, Count: {count_accuracy}")
    print(all_question_cnt, easy_classification_question_cnt, fine_grained_classification_question_cnt,
          behavior_question_cnt, count_question_cnt)
    print(correct, easy_correct, fine_grained_correct, behavior_correct, count_correct)
    # print(
    #     f"Accuracy: {accuracy}, Easy: {easy_accuracy}, Fine-grained: {fine_grained_accuracy}")
    # print(all_question_cnt, fine_grained_classification_question_cnt)
    # print(correct, fine_grained_correct)

if __name__ == "__main__":
    main()