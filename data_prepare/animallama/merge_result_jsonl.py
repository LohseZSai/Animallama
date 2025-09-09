import json
import random

from tqdm import tqdm
import os

all_dataset_list = [
    "WCS", # 质量一般，大部分都是单张图像
    "Idaho", # 图像很大，很清晰
    "CCT", # 质量还行
    "SnapshotSafari", # 质量高，可以多一些，基本都是3帧图像
    "SS" # 质量高，可以多一些，基本都是3帧图像
]

all_data_json = {}

result = {}

prompt_set = set()

# with open("/data1/xiepuxuan/dataset/chat.json", "r") as f:
#     data = json.load(f)
#
# for item in tqdm(data):
#     prompt_set.add(item["conversations"][0]["value"])

with open("/data1/xiepuxuan/dataset/AnimaLLaMA/classification_prompt.txt", "r") as f:
    data = f.readlines()
    for line in data:
        prompt_set.add(line.strip())

result = []


for dataset in tqdm(all_dataset_list):
    with open(f"/data1/xiepuxuan/dataset/{dataset}/{dataset.lower()}_images_information_in_seq.json", "r") as f:
        seq_data = json.load(f)
        all_data_json.update(seq_data)
for i in tqdm(range(0, 49)):
    with open(f"/data1/xiepuxuan/dataset/AnimaLLaMA/result_{i}.jsonl", "r") as f:
        for line in tqdm(f.readlines()):
            line = json.loads(line)
            seq_id = line['custom_id']
            answer = line['response']['body']['choices'][0]['message']['content']
            images = []
            if "None" in answer:
                continue
            seq_images = all_data_json[seq_id]
            for img in seq_images:
                images.append(img['file_path'])
            prompt = "<image>" * len(images)
            rd = random.randint(0, 1)
            if rd == 0:
                prompt = prompt + "\n" + random.choice(list(prompt_set))
            else:
                prompt = random.choice(list(prompt_set)) + "\n" + prompt
            conversations = [
                {
                    "from": "human",
                    "value": prompt
                },
                {
                    "from": "gpt",
                    "value": answer
                }
            ]
            result.append({
                "id": seq_id,
                "images": images,
                "conversations": conversations
            })
with open("/data1/xiepuxuan/dataset/AnimaLLaMA/animallama_classification.json", "w") as f:
    json.dump(result, f, indent=4)

