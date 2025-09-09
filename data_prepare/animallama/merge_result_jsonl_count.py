import json
import random

from tqdm import tqdm
import os

all_dataset_list = [
    "WCS", # 质量一般，大部分都是单张图像
    # "Idaho", # 图像很大，很清晰
    # "CCT", # 质量还行
    # "SnapshotSafari", # 质量高，可以多一些，基本都是3帧图像
    # "SS" # 质量高，可以多一些，基本都是3帧图像
]

all_data_json = {}

result = {}

prompt_set = {f"What is the number of animals in the image?", f"How many animals are in the image?",
              f"Count the number of animals in the image.", f"Please count the number of animals in the image.",
              f"Determine the number of animals in the given image.", f"How many animals can be found in this image?",
              f"What is the total number of animals in this scene?",
              f"How many distinct animals are visible in this image?",
              f"Identify the number of animals present in the image.",
              f"Provide a count of all animals in the picture.",
              f"How many animals are in the image, including those that are partially visible?"}


result = []


for dataset in tqdm(all_dataset_list):
    with open(f"/data1/xiepuxuan/dataset/{dataset}/{dataset.lower()}_train_bbox.json", "r") as f:
        seq_data = json.load(f)
        for item in seq_data:
            image_id = item['info']['wcs_id']
            if image_id not in all_data_json:
                all_data_json[image_id] = item['info']
for i in tqdm(range(0, 3)):
    with open(f"/data1/xiepuxuan/dataset/WCS/count/result_{i}.jsonl", "r") as f:
        for line in tqdm(f.readlines()):
            line = json.loads(line)
            image_id = line['custom_id']
            answer = line['response']['body']['choices'][0]['message']['content']
            images = []
            if "None" in answer:
                continue
            if image_id not in all_data_json:
                continue
            info = all_data_json[image_id]
            seq_id = info['seq_id']
            if seq_id == 'unknown':
                seq_id = image_id
            images.append(info['file_path'])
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

