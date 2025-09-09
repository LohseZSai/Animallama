import json
import os
from tqdm import tqdm
import random

image_bbox_dict = {}
num_dict = {}

select_num_dict = []

train_seq_set = set()

with open("/data1/xiepuxuan/dataset/animallama_train.json", "r") as f:
    data = json.load(f)
    for seq_id, items in data.items():
        train_seq_set.add(seq_id)

with open("/data1/xiepuxuan/dataset/WCS/wcs_20220205_bboxes_with_classes.json", "r") as f:
    data = json.load(f)
    annotations = data["annotations"]

for annotation in tqdm(annotations):
    image_id = annotation["image_id"]
    if 'bbox' not in annotation:
        continue
    bbox = annotation["bbox"]
    if image_id not in image_bbox_dict:
        image_bbox_dict[image_id] = {}
        image_bbox_dict[image_id]['bbox'] = []
    image_bbox_dict[image_id]['bbox'].append(bbox)

with open("/data1/xiepuxuan/dataset/WCS/wcs_images_information_in_seq.json", "r") as f:
    data = json.load(f)

for seq_id, images in tqdm(data.items()):
    for image in images:
        image_id = image['id']
        if image_id not in image_bbox_dict:
            continue
        image_bbox_dict[image_id]['info'] = image
        image_bbox_dict[image_id]['seq_id'] = seq_id
        image_bbox_dict[image['wcs_id']] = image

for image_id, info in tqdm(image_bbox_dict.items()):
    if 'seq_id' not in info:
        continue
    seq_id = info['seq_id']
    if seq_id not in train_seq_set:
        continue
    num = len(info['bbox'])
    if num not in num_dict:
        num_dict[num] = []
    num_dict[num].append(info)
for num, items in num_dict.items():
    if num == 2:
        # 从items中随机选择2000个
        select_items = random.sample(items, 2000)
        for item in select_items:
            height = item['info']['height']
            width = item['info']['width']
            bbox = item['bbox']
            # 将bbox的坐标归一化到[0, 1]，只保留3位小数
            for i in range(len(bbox)):
                bbox[i][0] = round(bbox[i][0] / width, 3)
                bbox[i][1] = round(bbox[i][1] / height, 3)
                bbox[i][2] = round(bbox[i][2] / width, 3)
                bbox[i][3] = round(bbox[i][3] / height, 3)
        select_num_dict.extend(select_items)
    elif num in [3, 4, 5, 6, 7, 8, 9, 10]:
        select_items = items
        for item in select_items:
            height = item['info']['height']
            width = item['info']['width']
            bbox = item['bbox']
            # 将bbox的坐标归一化到[0, 1]
            for i in range(len(bbox)):
                bbox[i][0] = round(bbox[i][0] / width, 3)
                bbox[i][1] = round(bbox[i][1] / height, 3)
                bbox[i][2] = round(bbox[i][2] / width, 3)
                bbox[i][3] = round(bbox[i][3] / height, 3)
        select_num_dict.extend(select_items)
print()
# with open("/data1/xiepuxuan/dataset/WCS/wcs_train_bbox.json", "w") as f:
#     json.dump(select_num_dict, f, indent=4)