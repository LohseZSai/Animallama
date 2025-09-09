from openai import OpenAI
import json
from tqdm import tqdm
import base64
from PIL import Image
import io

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
        print(e)
        return None

client = OpenAI(
    api_key="sk-cv1nMFQHnyUxzf0c6dK2QYSEzjCB8mpJxc0K9rRdOr2gwwoX",
    base_url="https://api.chatanywhere.tech/v1"
)

with open("/data1/xiepuxuan/dataset/AnimaLLaMA/category_wiki_drop.json", 'r') as f:
    category_data = json.load(f)
print("read_done")
pbar = tqdm(category_data.items())
for item_dict in pbar:
    content = []
    category_name = item_dict[0]
    item = item_dict[1]
    text = ""
    for k, v in item.items():
        text += (k.replace('\n', '') + ": ")
        text += (v.replace('\n', '') + "\n")
    content.append(
        {
            "type": "text",
            "text": text
        }
    )
    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {
                "role": "system",
                "content": [{
                    "type": "text",
                    "text": "You’re an AI assistant specialized in wildlife. You are provided with common visual features and other characteristics that help identify the species. Please extract all characteristics without omitting any key information: horn, body size, fur, stripes, body, neck, tail, head, nose, eyes, mouth, fangs, legs, wings, habitat, activity time.\nInstructions:\n(1) Please do not provide any features that are not mentioned.\n(2) If there are differences between people of different ages or genders, please describe them in the same ITEM and do not answer them separately. For example, \"males do not have horns, while females do.\"\n(3) If the given feature does not contain the above information, output “None.”.\n(4) Do not provide specific countries or regions for the habitat description; only describe the habitat environment.\n(5) Each feature must be placed in the same item, do not answer separately.\n(6) Ensure the output is a valid JSON object in a compact format without any additional explanations, escape characters, newline characters, or backslashes."
                }]
            },
            {
                "role": "user",
                "content": content
            }
        ],
        max_tokens=4096,
    ).choices[0].message.content
    response = category_name + "_" + response
    with open("/data1/xiepuxuan/dataset/AnimaLLaMA/r1_gpt_4o_response_fix.json", 'a') as f:
        f.write(json.dumps(response) + "\n")
