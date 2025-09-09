import json
import os
from tqdm import tqdm

# def trim_string(s):
#     # 找到第一个`{`的位置
#     start_index = s.find('{')
#     # 如果没有找到`{`，则返回空字符串或原始字符串（根据需求）
#     if start_index == -1:
#         return ""
#
#     # 找到最后一个`}`的位置
#     end_index = s.rfind('}')
#     # 如果没有找到单独的`}`，则处理方式同上
#     if end_index == -1:
#         return ""
#
#     # 返回从start_index到end_index+1的部分（包含`{`和`}`）
#     return s[start_index:end_index + 1]
#
# with open("/data1/xiepuxuan/dataset/AnimaLLaMA/r1_gpt_4o_response.json", 'r', encoding='utf-8') as f:
#     data = f.readlines()
# for line in data:
#     line = line.strip()
#     json_str = json.loads(line)
#     category_name = json_str.split("_")[0]
#     json_str_ = json_str.split("_")[1]
#     json_data = json.loads(json_str_)
dataset_type = {}
with open("/data1/xiepuxuan/dataset/AnimaLLaMA/animallama_classification.json", 'rb') as f:
    data = json.load(f)
for item in tqdm(data):
    # length = len(item['images'])
    dataset = item['images'][0].split('/')[4]
    if dataset not in dataset_type:
        dataset_type[dataset] = {}
    question_type = "def"
    if question_type not in dataset_type[dataset]:
        dataset_type[dataset][question_type] = 0
    dataset_type[dataset][question_type] += 1
print()
