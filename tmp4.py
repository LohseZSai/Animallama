import json
from tqdm import tqdm
# with open("/data1/xiepuxuan/dataset/SnapshotSafari/caption/snapshotsafari_caption.json", "r") as f:
#     data = json.load(f)
# for seq_id, d in tqdm(data.items()):
#     images = d['images']
#     caption = d['caption']
#     for image in images:
#         if 'KAR_S1_D04_R1_IMAG0218' in image:
#             print()
data = []
with open("/data1/xiepuxuan/dataset/SSSS/val.txt", "r") as f:
    for line in f.readlines():
        data.append("_".join(line.strip().split("_")[2:]))
with open("/data1/xiepuxuan/dataset/SSSS/test.txt", "r") as f:
    for line in f.readlines():
        data.append("_".join(line.strip().split("_")[2:]))
with open("/data1/xiepuxuan/dataset/SS/SnapshotSerengeti_S1-11_v2.1.json", "r") as f:
    data1 = json.load(f)
data = set(data)
data1 = data1['images']
time_dict = {}
all_count = 0
for image in tqdm(data1):
    # 按照4h为一个时间段进行划分
    file_name = image['file_name'].split("/")[-1][:-4]
    season = file_name.split("_")[0]
    if season not in ['S1', 'S2', 'S3', 'S4', 'S5', 'S6']:
        continue
    if file_name not in data:
        continue
    time = image['datetime']
    time = time.split(" ")[1]
    hour = int(time.split(":")[0])
    minute = int(time.split(":")[1])
    second = int(time.split(":")[2])
    if hour == 24:
        hour = 0
    if hour not in time_dict:
        time_dict[hour] = 0
    time_dict[hour] += 1
    all_count += 1
# 将time_dict按照时间顺序排序
time_dict = dict(sorted(time_dict.items(), key=lambda x: x[0]))
# 按照4h为一个时间段进行划分，统计每个时间段的图片数量，并绘制柱状图
import matplotlib.pyplot as plt
time_step = 4
x = []
y = []
for time, num in time_dict.items():
    x.append(time)
    y.append(round(float(num) / all_count * 100, 1))
plt.bar(x, y)
plt.xlabel("Time")
plt.ylabel("Percentage of images")

plt.savefig("/data1/xiepuxuan/dataset/SS/time_distribution.png")
plt.show()

