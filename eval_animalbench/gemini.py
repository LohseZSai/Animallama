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
    # base_url="https://api.chatanywhere.org/v1"
)

with open("/data2/xiepuxuan/dataset/AnimaLLaMA/eval/choice_question.json", 'r') as f:
    questions = json.load(f)

choice_list = ["(A)", "(B)", "(C)", "(D)"]

all_question_cnt = 0
easy_classification_question_cnt = 0
fine_grained_classification_question_cnt = 0
behavior_question_cnt = 0
count_question_cnt = 0
correct = 0
easy_correct = 0
fine_grained_correct = 0
behavior_correct = 0
count_correct = 0
pbar = tqdm(questions)
i = 0
for item in pbar:
    images = item['images']
    question = item['question']
    choices = item['choices']
    question_type = item['question_type']
    i += 1
    if i < 1300:
        continue
    input_images = []
    content = []
    image = images[0]
    encoded_image = encode_image(image)
    if encoded_image is None:
        continue
    input_images.append(encoded_image)
    if question_type in ['fine_grained_classification', 'easy_classification', 'count']:
        text = question + " Please answer only the serial number of the answer, e.g. (A). You must choose an answer from it.\n"
        answer = choice_list[item['answer']]
        # answer = choices[item['answer']].strip()
    else:
        text = question + " There may be multiple correct answers, please list all the answers you think are correct, and separate them with \",\". Answer only the serial number of the answer, e.g. (A).\n"
        answer_list = item['answer']
        sorted(answer_list)
        answer = ",".join([choice_list[i] for i in answer_list])
        # answer = ",".join([choices[i].strip() for i in answer_list])
    text += "".join(choices)
    content.append(
        {
            "type": "text",
            "text": text
        }
    )
    for image in input_images:
        content.append(
            {
                "type": "image_url",
                "image_url": {
                    "url": f"data:image/jpeg;base64,{image}",
                }
            }
        )
    response = client.chat.completions.create(
        model="gemini-1.5-pro-latest",
        messages=[
            {
                "role": "user",
                "content": content
            }
        ],
        max_tokens=100,
    ).choices[0].message.content
    response = response.replace("<think></think>\n", "")
    with open("/data2/xiepuxuan/dataset/AnimaLLaMA/eval/gemini-2.5-pro_response.json", 'a') as f:
        f.write(json.dumps(response) + "_" + answer + "\n")
    if response == answer:
        correct += 1
        if question_type == 'easy_classification':
            easy_correct += 1
        elif question_type == 'fine_grained_classification':
            fine_grained_correct += 1
        elif question_type == 'behavior':
            behavior_correct += 1
        elif question_type == 'count':
            count_correct += 1
    all_question_cnt += 1
    if question_type == 'easy_classification':
        easy_classification_question_cnt += 1
    elif question_type == 'fine_grained_classification':
        fine_grained_classification_question_cnt += 1
    elif question_type == 'behavior':
        behavior_question_cnt += 1
    elif question_type == 'count':
        count_question_cnt += 1
    accuracy = correct / (all_question_cnt + 1e-6)
    easy_accuracy = easy_correct / (easy_classification_question_cnt + 1e-6)
    fine_grained_accuracy = fine_grained_correct / (fine_grained_classification_question_cnt + 1e-6)
    behavior_accuracy = behavior_correct / (behavior_question_cnt + 1e-6)
    count_accuracy = count_correct / (count_question_cnt + 1e-6)
    accuracy = round(accuracy, 4)
    easy_accuracy = round(easy_accuracy, 4)
    fine_grained_accuracy = round(fine_grained_accuracy, 4)
    behavior_accuracy = round(behavior_accuracy, 4)
    count_accuracy = round(count_accuracy, 4)
    pbar.set_description(
        f"Acc: {accuracy}, Fine: {fine_grained_accuracy}, Beha: {behavior_accuracy}, Count: {count_accuracy}")


print(f"Accuracy: {accuracy}, Easy: {easy_accuracy}, Fine-grained: {fine_grained_accuracy}, Behavior: {behavior_accuracy}, Count: {count_accuracy}")
print(all_question_cnt, easy_classification_question_cnt, fine_grained_classification_question_cnt,
      behavior_question_cnt, count_question_cnt)
print(correct, easy_correct, fine_grained_correct, behavior_correct, count_correct)
