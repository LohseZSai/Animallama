import os
from openai import OpenAI
import json

api_key = "sk-afe04a6272574e2c8460a93308ceedc7"
client = OpenAI(api_key=api_key, base_url="https://dashscope.aliyuncs.com/compatible-mode/v1")

file_stk = client.files.list()
all_files = json.loads(file_stk.model_dump_json())['data']

for file in all_files:
    print(file)
    file_id = file['id']
    if "split_" in file['filename']:
        file_object = client.files.delete(file_id)
        print(file_object.model_dump_json())