import json
import random
import sys

sys.path.append(".")
sys.path.append("..")

from termcolor import colored
from tqdm import tqdm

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
        if question_type in ['fine_grained_classification', 'easy_classification', 'count']:
            text = question + " Please answer only the serial number of the answer, e.g. (A).\n"
            answer = item['answer']
            # 从0-3中随机选择一个作为答案
            response = random.randint(0, 4)
        else:
            text = question + " There may be multiple correct answers, please list all the answers you think are correct, and separate them with \",\". Answer only the serial number of the answer, e.g. (A).\n"
            answer_list = item['answer']
            sorted(answer_list)
            answer = answer_list
            answer_len = random.randint(1, 5)
            response = random.sample([0, 1, 2, 3], answer_len)
        text += "".join(choices)
        prompt.append(text)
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
        accuracy = round(accuracy, 4)
        easy_accuracy = round(easy_accuracy, 4)
        fine_grained_accuracy = round(fine_grained_accuracy, 4)
        behavior_accuracy = round(behavior_accuracy, 4)
        count_accuracy = round(count_accuracy, 4)
        pbar.set_description(
            f"Acc: {accuracy}, Fine: {fine_grained_accuracy}, Beha: {behavior_accuracy}, Count: {count_accuracy}, BSC: {easy_accuracy}")
    except:
        continue
print(
    f"Accuracy: {accuracy}, Easy: {easy_accuracy}, Fine-grained: {fine_grained_accuracy}, Behavior: {behavior_accuracy}, Count: {count_accuracy}")
print(all_question_cnt, easy_classification_question_cnt, fine_grained_classification_question_cnt,
      behavior_question_cnt, count_question_cnt)
print(correct, easy_correct, fine_grained_correct, behavior_correct, count_correct)
