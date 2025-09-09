import json
import os
from tqdm import tqdm

val_seq_set = set()
have_done_seq_set = set()
count_dict_count = {}

ss_cnt = 0

with open("/data1/xiepuxuan/dataset/animallama_test.json", "r") as f:
    data = json.load(f)
    for seq_id, item in tqdm(data.items()):
        val_seq_set.add(seq_id)

with open("/data1/xiepuxuan/dataset/SS/ss_images_information_in_seq.json", "r") as f:
    data = json.load(f)

need_annotations = []
for k, item in tqdm(data.items()):
    for it in item:
        if "S8_Q09_R3_IMAG1250" in it['file_path']:
            print()
    if k in val_seq_set:
        count = item[0]['count']
        if count not in count_dict_count:
            count_dict_count[count] = 0
        count_dict_count[count] += 1
print(count_dict_count)