import clip
import json
from tqdm import tqdm
from PIL import Image
import io
import torch

device = "cuda" if torch.cuda.is_available() else "cpu"
model, preprocess = clip.load('ViT-L/14', device)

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
    input_images = []
    content = []
    image = images[0]
    if question_type not in ['behavior']:
        continue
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
    for image in images:
        try:
            image = preprocess(Image.open(image)).unsqueeze(0).to(device)
            with torch.no_grad():
                img_feat = model.encode_image(image)
                img_feat /= img_feat.norm(dim=-1, keepdim=True)
                input_images.append(img_feat)
        except Exception as e:
            print(f"Error processing image {image}: {e}")
            continue
    if not input_images:
        continue
    text_option = []
    for choice in choices:
        choice = choice.strip().split(")")[1].strip().replace(" ", "")
        text_option.append(f"The animals are {choice}.")
    text_option = clip.tokenize(text_option).to(device)
    with torch.no_grad():
        text_features = model.encode_text(text_option)
        text_features /= text_features.norm(dim=-1, keepdim=True)
        input_images = torch.cat(input_images, dim=0)
        image_features = input_images.mean(dim=0, keepdim=True)
        image_features /= image_features.norm(dim=-1, keepdim=True)
        logits_per_image = image_features @ text_features.t()
        probs = logits_per_image.softmax(dim=-1).cpu().numpy()
    response = choice_list[probs.argmax()]
    # print(f"Response: {response}, Answer: {answer}")
    # break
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

print(
    f"Accuracy: {accuracy}, Easy: {easy_accuracy}, Fine-grained: {fine_grained_accuracy}, Behavior: {behavior_accuracy}, Count: {count_accuracy}")
print(all_question_cnt, easy_classification_question_cnt, fine_grained_classification_question_cnt,
      behavior_question_cnt, count_question_cnt)
print(correct, easy_correct, fine_grained_correct, behavior_correct, count_correct)
