import json
import os
from tqdm import tqdm

result = []
with open("/data1/xiepuxuan/dataset/AnimaLLaMA/r1_gpt_4o_response_fix.json", 'r', encoding='utf-8') as f:
    data = f.readlines()
for line in tqdm(data):
    try:
        line = line.strip()
        line = line.replace("```", "")
        line = line.replace("json", "")
        line = line.replace("None", "null")
        line = line.replace("body_size", "body size")
        line = line.replace("activity_time", "activity time")
        json_str = json.loads(line)
        category_name = json_str.split("_")[0]
        json_str_ = json_str.split("_")[1]
        json_data = json.loads(json_str_)
        json_data['category'] = category_name
        result.append(json_data)
    except:
        with open("/data1/xiepuxuan/dataset/AnimaLLaMA/wrong_r1_gpt_4o_response_fix.json", "a") as f:
            f.write(line + "\n")
with open("/data1/xiepuxuan/dataset/AnimaLLaMA/category_detail.json", 'w') as f:
    f.write(json.dumps(result, indent=4))