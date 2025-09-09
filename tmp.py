import json
import os
from tqdm import tqdm

done = []

all_ready_used_file = set()
bbox_images = set()

with open("/data1/xiepuxuan/dataset/WCS/wcs_images_information_in_seq.json", "r") as f:
    seq_data = json.load(f)
    for k, item in tqdm(seq_data.items()):
        for instance in item:
            image_id = instance['id']
            all_ready_used_file.add(image_id)

with open("/data1/xiepuxuan/dataset/WCS/wcs_20220205_bboxes_with_classes.json", "r") as f:
    bbox_data = json.load(f)
    images = bbox_data['images']
    annotations = bbox_data['annotations']
    categories = bbox_data['categories']
    for annotation in annotations:
        image_id = annotation['image_id']
        bbox_images.add(image_id)
    can_use_file = bbox_images - all_ready_used_file
    cnt = 0
    for image in images:
        image_id = image['id']
        file_name = image['file_name']
        if image_id not in can_use_file:
            continue
        if "human" in file_name:
            continue
        cnt += 1
    print(cnt)
