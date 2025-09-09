import json
from tqdm import tqdm

# file_list = ['batch_input_file_0.jsonl', 'batch_input_file_1.jsonl', 'batch_input_file_2.jsonl', 'batch_input_file_3.jsonl']
# file_list = ['batch_input_file_2.jsonl', 'batch_input_file_3.jsonl']
all_data = []
over_lines = []

# # 将每个文件拆分成不超过500M的文件
# for file in file_list:
#     file_path = f'/data1/xiepuxuan/dataset/{file}'
#     with open(file_path, 'r') as f:
#         data = f.readlines()
#         all_data.extend(data)
#
# cnt = 49
# # 将all_data每2000行写入一个文件
# for i in tqdm(range(0, len(all_data), 1000)):
#     with open(f'/data1/xiepuxuan/dataset/AnimaLLaMA/split_{cnt}.jsonl', 'w') as f:
#         if i + 1000 < len(all_data):
#             f.writelines(all_data[i:i+1000])
#         else:
#             f.writelines(all_data[i:])
#     cnt += 1
for i in tqdm(range(0, 24)):
    with open(f'/data1/xiepuxuan/dataset/AnimaLLaMA/split_{i}.jsonl', 'r') as f:
        data = f.readlines()
        need_lines = []
        fix = False
        for line in data:
            # 判断这一行的大小是否超过1048576 bytes
            if len(line.encode()) > 1048576:
                over_lines.append(line)
                fix = True
            else:
                need_lines.append(line)
        if fix:
            print(f"split_{i} has over line")
            with open(f'/data1/xiepuxuan/dataset/AnimaLLaMA/fix/split_{i}.jsonl', 'w') as f:
                f.writelines(need_lines)
with open(f'/data1/xiepuxuan/dataset/AnimaLLaMA/fix/over_lines.jsonl', 'a') as f:
    f.writelines(over_lines)
