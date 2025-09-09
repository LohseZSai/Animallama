import json
import os
import random
from tqdm import tqdm

prompt_set = set()

need_seq_id = set()

with open("/data1/xiepuxuan/dataset/animallama_train_caption.json", "r") as f:
    data = json.load(f)
    for k, v in data.items():
        need_seq_id.add(k)
#
result = []
#
all_dataset_list = [
    "WCS", # 质量一般，大部分都是单张图像
    "Idaho", # 图像很大，很清晰
    "CCT", # 质量还行
    "SnapshotSafari", # 质量高，可以多一些，基本都是3帧图像
    "SS" # 质量高，可以多一些，基本都是3帧图像
]
#
all_data_json = {}
seq_datas = []
for dataset in tqdm(all_dataset_list):
    with open(f"/data1/xiepuxuan/dataset/{dataset}/caption/{dataset.lower()}.json", "r") as f:
        seq_data = json.load(f)
        seq_datas.extend(seq_data)

for item in tqdm(seq_datas):
    if item['id'] not in need_seq_id:
        continue
    result.append(item)
#
# with open("/data1/xiepuxuan/dataset/AnimaLLaMA/animallama_caption.json", "w") as f:
#     json.dump(result, f, indent=4)


with open("/data1/xiepuxuan/dataset/AnimaLLaMA/animallama_caption.json", 'r') as f:
    data = json.load(f)
print(len(data))
# with open("/data1/xiepuxuan/dataset/AnimaLLaMA/classification_result_new.json", 'w') as f:
#     data.extend(result)
#     json.dump(data, f, indent=4)
