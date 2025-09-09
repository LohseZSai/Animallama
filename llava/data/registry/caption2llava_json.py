import json

from tqdm import tqdm
import os
import random

dataset_path = "/data1/xiepuxuan/dataset"
random.seed(1024)

"""
如果是多帧图像，输入的prompt也要是多张图像的special tokens
先按照物种9:1的比例划分训练和测试集
对于训练集的各个物种，再按照比例划分物种特征和caption
    小于3000的按照7:3划分
    大于3000的按照6:4划分
"""

all_dataset_list = [
    "WCS", # 质量一般，大部分都是单张图像
    "Idaho", # 图像很大，很清晰
    "CCT", # 质量还行
    "SnapshotSafari", # 质量高，可以多一些，基本都是3帧图像
    "SS" # 质量高，可以多一些，基本都是3帧图像
]

category_set = set()

dataset_category = {}

animallama_result = {}

train_animallama_result = {}
test_animallama_result = {}
out_train_animallama_result = {}
train_animallama_result_classify = {}
train_animallama_result_caption = {}


def get_datasets_statistic():
    for dataset in all_dataset_list:
        category_num = {}
        with open(os.path.join(dataset_path, dataset, dataset.lower() + "_images_information_in_seq.json"), "r") as f:
            data = json.load(f)
        for k, item in tqdm(data.items()):
            category = item[0]['category']
            category_set.add(category)
            if category not in category_num:
                category_num[category] = 0
            category_num[category] += 1
            if category not in dataset_category:
                dataset_category[category] = []
            dataset_category[category].append({
                k: item
            })
    for category, item  in dataset_category.items():
        # 从item中随机选取10%作为测试集
        test_item = random.sample(item, int(len(item) * 0.1))
        train_item = [it for it in item if it not in test_item]
        if len(train_item) > 3000:
            train_item_subset = random.sample(train_item, 3000)
            classify_item_subset = random.sample(train_item_subset, int(len(train_item_subset) * 0.6))
            caption_item_subset = [it for it in train_item_subset if it not in classify_item_subset]
        else:
            train_item_subset = train_item
            classify_item_subset = random.sample(train_item_subset, int(len(train_item_subset) * 0.7))
            caption_item_subset = [it for it in train_item_subset if it not in classify_item_subset]
        for it in train_item_subset:
            train_animallama_result.update(it)
        for it in test_item:
            test_animallama_result.update(it)
        # 超出3000的部分
        for it in train_item:
            out_train_animallama_result.update(it)
        for it in classify_item_subset:
            train_animallama_result_classify.update(it)
        for it in caption_item_subset:
            train_animallama_result_caption.update(it)
    with open("/data1/xiepuxuan/dataset/animallama_train.json", "w") as f:
        json.dump(train_animallama_result, f, indent=4)
    with open("/data1/xiepuxuan/dataset/animallama_test.json", "w") as f:
        json.dump(test_animallama_result, f, indent=4)
    with open("/data1/xiepuxuan/dataset/animallama_out_train.json", "w") as f:
        json.dump(out_train_animallama_result, f, indent=4)
    with open("/data1/xiepuxuan/dataset/animallama_train_classify.json", "w") as f:
        json.dump(train_animallama_result_classify, f, indent=4)
    with open("/data1/xiepuxuan/dataset/animallama_train_caption.json", "w") as f:
        json.dump(train_animallama_result_caption, f, indent=4)



prompt_set = set()

# get_datasets_statistic()

with open("/data1/xiepuxuan/dataset/chat.json", "r") as f:
    data = json.load(f)

for item in tqdm(data):
    prompt_set.add(item["conversations"][0]["value"])
for dataset in all_dataset_list:
    outputs = []
    with open(os.path.join(dataset_path, dataset, "caption", dataset.lower() + "_caption.json"), "r") as f:
        data = json.load(f)
    with open(os.path.join(dataset_path, dataset, "split", dataset.lower() + "_train_seq_list.txt"), "r") as f:
        train_list = f.readlines()
        train_list = [item.strip() for item in train_list]
    for k, item in tqdm(data.items()):
        id = item['seq_id']
        if id not in train_list:
            continue
        images = item['images']
        caption = item['caption']
        prompt = random.choice(list(prompt_set))
        prompt = prompt.replace("<image>", "<image>" * len(images))
        result = {
            "id": id,
            "images": images,
            "conversations": [
                {
                    "from": "human",
                    "value": prompt
                },
                {
                    "from": "gpt",
                    "value": caption
                }
            ]
        }
        outputs.append(result)
    with open(os.path.join(dataset_path, dataset, "caption", dataset.lower() + ".json"), "w") as f:
        json.dump(outputs, f, indent=4)
    print(dataset, len(outputs))
