import base64
import json
from PIL import Image, ImageFile
import io
from openai import OpenAI
from tqdm import tqdm
import argparse

api_key = "sk-afe04a6272574e2c8460a93308ceedc7"
ImageFile.LOAD_TRUNCATED_IMAGES = True

def encode_image(image_path):
    # 将图像按照原来的宽高比例缩放到最大边为1024
    img = Image.open(image_path)
    max_size = 1024
    if img.width > max_size or img.height > max_size:
        if img.width > img.height:
            img = img.resize((max_size, int(max_size * img.height / img.width)))
        else:
            img = img.resize((int(max_size * img.width / img.height), max_size))
    img_byte_array = io.BytesIO()
    if image_path.endswith(".png"):
        img.save(img_byte_array, format="PNG")
    else:
        img.save(img_byte_array, format="JPEG")
    img_byte_array = img_byte_array.getvalue()
    # 将图像转换为base64编码
    encoded_image = base64.b64encode(img_byte_array).decode("utf-8")
    return encoded_image


client = OpenAI(api_key=api_key, base_url="https://dashscope.aliyuncs.com/compatible-mode/v1")

with open("/data1/xiepuxuan/dataset/WCS/wcs_train_bbox.json", "r") as f:
    datas = json.load(f)

# 将data分成4份
data1 = datas[:len(datas) // 4]
data2 = datas[len(datas) // 4: len(datas) // 2]
data3 = datas[len(datas) // 2: 3 * len(datas) // 4]
data4 = datas[3 * len(datas) // 4:]

data_list = [data1, data2, data3, data4]

if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--split", type=int, required=True)
    args = parser.parse_args()

    data = data_list[args.split]

    # with open(f"/data1/xiepuxuan/dataset/classification_done_{args.split}.txt", "r") as f:
    #     done = f.readlines()
    #     done = [x.strip() for x in done]
    # for seq_id in done:
    #     data.pop(seq_id)
    # print()
    # done = []

    batch_json = []

    for item in tqdm(data):
        try:
            content = []
            bbox = item['bbox']
            info = item['info']
            category = info['category']
            image_path = info['file_path']
            image_id = info['wcs_id']
            image_suffix = image_path.split(".")[-1].lower()
            base64_image = encode_image(image_path)
            prompt = f"Species: {category}\nBounding box: {bbox}"
            content.append({
                "type": "image_url",
                "image_url": {
                    "url": f"data:image/{image_suffix};base64,{base64_image}"
                }
            })
            content.append(
                {
                    "type": "text",
                    "text": prompt
                }
            )
            with open(f"/data1/xiepuxuan/dataset/WCS/count/batch_input_file_{args.split}.jsonl", "a") as f:
                f.write(json.dumps(
                    {
                        "custom_id": image_id,
                        "method": "POST",
                        "url": "/v1/chat/completions",
                        "body": {
                            "model": "qwen-vl-max",
                            "messages": [
                                {
                                    "role": "system",
                                    "content": "You’re an AI assistant specialized in wildlife camera trap image interpretation."
                                               "Given images, the species captured in images and bounding box coordinates [x1, y1, x2, y2] (normalized between 0 and 1),"
                                               "write a detailed caption for the wildlife camera trap images. So you will be provided with:\n"
                                               "Species: [xxx]\nbox: [x1, y1, x2, y2]\nInstructions:\n"
                                               "1) Mentioning the type of animal that have been provided, its actions and the number of them (be sure to equal the number of bboxes), do not reply to other information.\n"
                                               "2) Please be sure to describe the number and approximate location of the species based on the bounding box."
                                               "3) Please use bounding box to guide the description of the spatial layout and the number of animals, but do not explicitly mention the coordinates.\n"
                                               "4) Never pose questions; only provide explanations.\n"
                                               "5) Never mention information you are unsure of and species that have not been provided to you.",
                                },
                                {
                                    "role": "user",
                                    "content": content
                                }
                            ]
                        }
                    }
                ) + "\n")

        except Exception as e:
            print(e)
            continue