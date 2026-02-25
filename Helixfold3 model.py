import json
import os
from paddlehelix.task import helixfold3
import glob

# JSON文件所在的目录
json_dir = "/data3/xutianrui/Pengxiaojin/exercise2/EP1helix/EP1JSON/"

# 输出目录
output_dir = "/data3/xutianrui/Pengxiaojin/exercise2/EP1helix/result_ep1/"

# 获取目录下所有的json文件
json_files = glob.glob(os.path.join(json_dir, "*.json"))

# 收集所有数据
all_data = []
for json_file in json_files:
    with open(json_file, "r") as f:
        data = json.load(f)
        if isinstance(data, list):
            all_data.extend(data)
        else:
            all_data.append(data)

# 复用询价函数的输出路径，并开始提交任务，循环每次1000条。
for i in range(len(all_data)//1000 + 1):
    helixfold3.execute(output_dir=os.path.join(output_dir, str(i)), quiet=True)