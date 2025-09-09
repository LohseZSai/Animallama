import torch
from PIL import Image
from transformers import AutoModel, AutoTokenizer
import json
from tqdm import tqdm

model = AutoModel.from_pretrained('/data2/xiepuxuan/pretrained_model/models--openbmb--MiniCPM-V-2_6/', trust_remote_code=True,
    attn_implementation='sdpa', torch_dtype=torch.bfloat16) # sdpa or flash_attention_2, no eager
model = model.eval().cuda()
tokenizer = AutoTokenizer.from_pretrained('/data2/xiepuxuan/pretrained_model/models--openbmb--MiniCPM-V-2_6/', trust_remote_code=True)

with open("/data2/xiepuxuan/dataset/AnimaLLaMA/eval/choice_question.json", 'r') as f:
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

choice_list = ["(A)", "(B)", "(C)", "(D)"]

for item in pbar:
    try:
        images = item['images']
        question = item['question']
        choices = item['choices']
        question_type = item['question_type']
        content = []
        for image in images:
            media = Image.open(image).convert('RGB')
            content.append(media)
        if question_type in ['fine_grained_classification', 'easy_classification', 'count']:
            text = question + " Please answer only the serial number of the answer, e.g. (A).\n"
            answer = choice_list[item['answer']]
            # answer = choices[item['answer']].strip()
        else:
            text = question + " There may be multiple correct answers, please list all the answers you think are correct, and separate them with \",\". Answer only the serial number of the answer, e.g. (A).\n"
            answer_list = item['answer']
            sorted(answer_list)
            answer = ",".join([choice_list[i] for i in answer_list])
            # answer = ",".join([choices[i].strip() for i in answer_list])
        text += "".join(choices)
        content.append(text)
        msgs = [
            {
                "role": "user",
                "content": f"{content}"
            }
        ]
        response = model.chat(
            image=None,
            msgs=msgs,
            tokenizer=tokenizer
        )
        if question_type != 'count':
            continue
        if question_type != 'behavior':
            response = response.split(' ')[0]
        else:
            if len(response.split(',')) > 1:
                response = response.replace(' ', '')
            else:
                response = response.split(' ')[0]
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
        accuracy = correct / (all_question_cnt + 1e-6)
        easy_accuracy = easy_correct / (easy_classification_question_cnt + 1e-6)
        fine_grained_accuracy = fine_grained_correct / (fine_grained_classification_question_cnt + 1e-6)
        behavior_accuracy = behavior_correct / (behavior_question_cnt + 1e-6)
        count_accuracy = count_correct / (count_question_cnt + 1e-6)
        accuracy = round(accuracy, 5)
        easy_accuracy = round(easy_accuracy, 5)
        fine_grained_accuracy = round(fine_grained_accuracy, 5)
        behavior_accuracy = round(behavior_accuracy, 5)
        count_accuracy = round(count_accuracy, 5)
        pbar.set_description(
            f"Acc: {accuracy}, Easy: {easy_accuracy}, Fine-grained: {fine_grained_accuracy}")
    except Exception as e:
        print(e)
        continue
print(
    f"Accuracy: {accuracy}, Easy: {easy_accuracy}, Fine-grained: {fine_grained_accuracy}, Behavior: {behavior_accuracy}, Count: {count_accuracy}")
print(all_question_cnt, easy_classification_question_cnt, fine_grained_classification_question_cnt,
      behavior_question_cnt, count_question_cnt)
print(correct, easy_correct, fine_grained_correct, behavior_correct, count_correct)