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
    try:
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
    except Exception as e:
        print(image_path, e)
        return None


client = OpenAI(api_key=api_key, base_url="https://dashscope.aliyuncs.com/compatible-mode/v1")

with open("/data1/xiepuxuan/dataset/animallama_train_classify.json", "r") as f:
    datas = json.load(f)

# 将data分成4份
data1 = {k: datas[k] for k in list(datas.keys())[:len(datas)//4]}
data2 = {k: datas[k] for k in list(datas.keys())[len(datas)//4:len(datas)//2]}
data3 = {k: datas[k] for k in list(datas.keys())[len(datas)//2:3*len(datas)//4]}
data4 = {k: datas[k] for k in list(datas.keys())[3*len(datas)//4:]}

data_list = [data1, data2, data3, data4]

if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--split", type=int, required=True)
    args = parser.parse_args()

    data = data_list[args.split]

    with open(f"/data1/xiepuxuan/dataset/classification_done_{args.split}.txt", "r") as f:
        done = f.readlines()
        done = [x.strip() for x in done]
    for seq_id in done:
        data.pop(seq_id)
    print()
    done = []

    batch_json = []


    for k, item in tqdm(data.items()):
        try:
            content = []
            category = item[0]['category']
            images_num = len(item)
            correct = True
            if images_num == 1:
                prompt = "This is a camera trap image of " + category + ", please tell me how you can tell that this is " + category + ", giving your detailed basis and reasoning for your judgement straight away. If you don't think there are any animals in the image, just answer \"None\"."
            else:
                prompt = "These" + category + " images are from the same camera trap capture sequence, please tell me how you can tell that these are " + category + ", giving your detailed basis and reasoning for your judgement straight away. If you don't think there are any animals in the images, just answer \"None\"."
            for instance in item:
                image_path = instance['file_path']
                image_suffix = image_path.split(".")[-1].lower()
                base64_image = encode_image(image_path)
                if base64_image is None:
                    correct = False
                    break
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
            if not correct:
                continue
            # batch_json.append({
            #     "custom_id": k,
            #     "method": "POST",
            #     "url": "/v1/chat/completions",
            #     "body": {
            #         "model": "qwen-vl-plus",
            #         "messages":[
            #             # {
            #             #     "role": "system",
            #             #     "content": "You are an experienced wildlife researcher who will receive camera trap images from users and answer their questions.",
            #             # },
            #             {
            #                 "role": "user",
            #                 "content": content
            #             }
            #         ]
            #     }
            # })
            # completion = client.chat.completions.create(
            #     model="qwen-vl-plus",
            #     messages=[
            #         # {
            #         #     "role": "system",
            #         #     "content": "You are an experienced wildlife researcher who will receive camera trap images from users and answer their questions.",
            #         # },
            #         {
            #             "role": "user",
            #             "content": content,
            #         }
            #     ],
            # )
            with open(f"/data1/xiepuxuan/dataset/batch_input_file_{args.split}.jsonl", "a") as f:
                f.write(json.dumps(
                    {
                        "custom_id": k,
                        "method": "POST",
                        "url": "/v1/chat/completions",
                        "body": {
                            "model": "qwen-vl-max",
                            "messages": [
                                {
                                    "role": "system",
                                    "content": "You are an experienced wildlife researcher.",
                                },
                                {
                                    "role": "user",
                                    "content": content
                                }
                            ]
                        }
                    }
                ) + "\n")
            # with open(f"/data1/xiepuxuan/dataset/classification_result_{args.split}.txt", "a") as f:
            #     f.write(json.dumps({
            #         k: {
            #             "category": category,
            #             "result": completion.choices[0].message.content
            #         }
            #     }) + "\n")
            # done.append(k)

        except Exception as e:
            print(e)
            with open(f"/data1/xiepuxuan/dataset/classification_done_{args.split}.txt", "a") as f:
                for seq_id in done:
                    f.write(seq_id + "\n")
            break