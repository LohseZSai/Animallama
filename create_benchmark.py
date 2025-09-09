import os
import random
from random import choice

from tqdm import tqdm
import json


"""
简单分类任务：每个选项随机出
细粒度分类任务：总共4个选项，其中2个选项是和正确选项相似的选项，剩下一个选项随机出（应该从闭集中随机出还是单独收集一个映射集合？）如果找不到类似的，直接从闭集里选相似类别
简单判断任务：是否是某物种、是否存在动物 正确错误1:1
细粒度判断任务：是否是某个相似类别的物种 正确错误4:6
计数任务：存在多少只动物，每只动物大概的位置在哪里
行为任务：图像中的物种在做什么

错误姓名修复 done
从SS中筛选出不在训练集中的数量标签和行为标签

"""

category_set = set()
category_dict = {}
similar_category_dict = {}
count_dict = {}
behavior_dict = {}
count_choice = ["1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11-50", "51+"]
behavior_choice = []

with open("/data2/xiepuxuan/dataset/AnimaLLaMA/category_wordnet.txt", 'r') as f:
    data = f.readlines()
    for line in data:
        k = line.split(":")[0]
        v = line.split(":")[1].strip().split(",")
        similar_category_dict[k] = set(v[:-1])

def create_classification_benchmark():
    classification_questions = [
        "What species of animal is captured in the image?",
        "Which animal appears in the image?",
        "What is the animal in the image?",
        "What is the species of the animal in the image?",
        "What species of animal is captured in the image?",
        "What kind of animal is in the picture?"
        "The animal appearing in the image is"
    ]
    count_questions = [
        f"What is the number of animals in the image?",
        f"How many animals are in the image?",
        f"Count the number of animals in the image.",
        f"Please count the number of animals in the image.",
        f"Determine the number of animals in the given image.",
        f"How many animals can be found in this image?",
        f"What is the total number of animals in this scene?",
        f"How many distinct animals are visible in this image?",
        f"Identify the number of animals present in the image.",
        f"Provide a count of all animals in the picture.",
        f"How many animals are in the image, including those that are partially visible?"
    ]
    behavior_questions = [
        "Describe all the behavior of the animals in the images.",
        "Identify and describe all observable behaviors of the animals in the images.",
        "What are the animals doing in these images?",
        "Identify the action of the animals in the images.",
        "What activity is the animals engaged in?",
        "What is the main behavior exhibited by the animals in the images?",
    ]
    val_seq_set = set()
    choices_prefix = ["(A) ", "(B) ", "(C) ", "(D) "]
    result = []
    with open("/data2/xiepuxuan/dataset/animallama_test.json", "r") as f:
        data = json.load(f)
        for seq_id, item in tqdm(data.items()):
            category = item[0]['category']
            category_set.add(category)
            val_seq_set.add(seq_id)
            if category not in category_dict:
                category_dict[category] = []
            category_dict[category].append(item)
    # 简单分类任务
    for category, item in category_dict.items():
        if category in ['human', 'mammals']:
            continue
        if len(item) > 10:
            test_item = random.sample(item, 10)
        else:
            test_item = item
        for it in test_item:
            images = []
            for img in it:
                images.append(img['file_path'])
            question = random.choice(classification_questions)
            correct_answer_idx = random.randint(0, 3)
            choices = []
            have_choose = set()
            have_choose.add(it[0]['category'])
            for i in range(4):
                if i == correct_answer_idx:
                    choices.append(choices_prefix[i] + it[0]['category'] + "\n")
                else:
                    can_choose = category_set - have_choose
                    choose = random.choice(list(can_choose))
                    have_choose.add(choose)
                    choices.append(choices_prefix[i] + choose + "\n")
            result.append({
                "images": images,
                "question": question,
                "choices": choices,
                "answer": correct_answer_idx,
                "question_type": "easy_classification"
            })

    # 细粒度分类任务
    for category, item in category_dict.items():
        if category in ['human', 'mammals']:
            continue
        if category not in similar_category_dict:
            continue
        if len(item) > 10:
            test_item = random.sample(item, 10)
        else:
            test_item = item
        for it in test_item:
            images = []
            for img in it:
                images.append(img['file_path'])
            question = random.choice(classification_questions)
            correct_answer_idx = random.randint(0, 3)
            choices = []
            have_choose = set()
            have_choose.add(it[0]['category'])
            for i in range(4):
                if i == correct_answer_idx:
                    choices.append(choices_prefix[i] + it[0]['category'] + "\n")
                else:
                    # 优先从细粒度类别中选取
                    if it[0]['category'] in similar_category_dict:
                        can_choose = similar_category_dict[it[0]['category']] - have_choose
                        if len(can_choose) == 0:
                            can_choose = category_set - set(it[0]['category']) - have_choose
                    else:
                        can_choose = category_set - set(it[0]['category']) - have_choose
                    random_choice = random.choice(list(can_choose))
                    choices.append(choices_prefix[i] + random_choice + "\n")
                    have_choose.add(random_choice)
            result.append({
                "images": images,
                "question": question,
                "choices": choices,
                "answer": correct_answer_idx,
                "question_type": "fine_grained_classification"
            })

    # 计数任务
    # TODO 先只使用SS中的数量数据，后续再考虑加入其他数据集中的数据
    with open("/data2/xiepuxuan/dataset/SS/ss_images_information_in_seq.json", "r") as f:
        data = json.load(f)
        for seq_id, item in tqdm(data.items()):
            if seq_id in val_seq_set:
                count = item[0]['count']
                if count not in count_dict:
                    count_dict[count] = []
                count_dict[count].append(item)
                standing = item[0]['standing']
                moving = item[0]['moving']
                resting = item[0]['resting']
                interacting = item[0]['interacting']
                if standing >= 0.5:
                    if "standing" not in behavior_dict:
                        behavior_dict["standing"] = []
                    behavior_dict["standing"].append(item)
                if moving >= 0.5:
                    if "moving" not in behavior_dict:
                        behavior_dict["moving"] = []
                    behavior_dict["moving"].append(item)
                if resting >= 0.5:
                    if "resting" not in behavior_dict:
                        behavior_dict["resting"] = []
                    behavior_dict["resting"].append(item)
                if interacting >= 0.5:
                    if "interacting" not in behavior_dict:
                        behavior_dict["interacting"] = []
                    behavior_dict["interacting"].append(item)

    for count, item in count_dict.items():
        if len(item) > 120:
            test_item = random.sample(item, 120)
        else:
            test_item = item
        for it in test_item:
            images = []
            for img in it:
                images.append(img['file_path'])
            question = random.choice(count_questions).replace("animals", it[0]['category'] + "s")
            correct_answer = it[0]['count']
            correct_answer_idx = random.randint(0, 3)
            choices = []
            have_choose = set()
            have_choose.add(str(correct_answer))
            for i in range(4):
                if i == correct_answer_idx:
                    choices.append(choices_prefix[i] + str(correct_answer) + "\n")
                else:
                    can_choose = set(count_choice) - have_choose
                    choose = random.choice(list(can_choose))
                    have_choose.add(choose)
                    choices.append(choices_prefix[i] + choose + "\n")
            result.append({
                "images": images,
                "question": question,
                "choices": choices,
                "answer": correct_answer_idx,
                "question_type": "count"
            })

    # 行为判断任务
    # TODO 先只使用SS中的行为数据，后续再考虑加入其他数据集中的数据
    # 随机从每个桶中挑选出100个，但是要注意seq的去重操作
    behavior_test_items = {}
    for behavior, item in behavior_dict.items():
        if len(item) > 150:
            test_item = random.sample(item, 150)
        else:
            test_item = item
        for it in test_item:
            if it[0]['seq_id'] in behavior_test_items:
                continue
            behavior_test_items[it[0]['seq_id']] = it
    for seq_id, it in behavior_test_items.items():
        images = []
        for img in it:
            images.append(img['file_path'])
        question = random.choice(behavior_questions)
        correct_answers = set()
        correct_answer_cnt = 0
        correct_answer_idxs = []
        if it[0]['standing'] >= 0.5:
            correct_answers.add("standing")
            correct_answer_cnt += 1
        if it[0]['moving'] >= 0.5:
            correct_answers.add("moving")
            correct_answer_cnt += 1
        if it[0]['resting'] >= 0.5:
            correct_answers.add("resting")
            correct_answer_cnt += 1
        if it[0]['interacting'] >= 0.5:
            correct_answers.add("interacting")
            correct_answer_cnt += 1
        # for i in range(correct_answer_cnt):
        #     correct_answer_idx = random.randint(0, 3)
        #     while correct_answer_idx in correct_answer_idxs:
        #         correct_answer_idx = random.randint(0, 3)
        #     correct_answer_idxs.append(correct_answer_idx)
        choices = ['standing', 'moving', 'resting', 'interacting']
        # 将choices打乱
        random.shuffle(choices)
        for i in range(4):
            behavior_i = choices[i]
            if behavior_i in correct_answers:
                correct_answer_idxs.append(i)
            choices[i] = choices_prefix[i] + behavior_i + "\n"
        sorted(correct_answer_idxs)
        result.append({
            "images": images,
            "question": question,
            "choices": choices,
            "answer": correct_answer_idxs,
            "question_type": "behavior"
        })



    # 将result随机打乱
    random.shuffle(result)
    with open("/data2/xiepuxuan/dataset/AnimaLLaMA/eval/choice_question.json", 'w') as f:
        json.dump(result, f, indent=4)
    print(len(result))




if __name__ == '__main__':
    create_classification_benchmark()

