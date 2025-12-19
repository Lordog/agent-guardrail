import os
import json
# 指定目录
dir_path = '/data3/home/huangzy/generate_new_data/final_dataset/preprocessed'
data_paths = []

if os.path.exists(dir_path):
    # 遍历目录及其子目录
    for root, dirs, files in os.walk(dir_path):
        for file in files:
            file_path = os.path.join(root, file)
            data_paths.append(file_path)


'''
    "prompt": "数据集代表提示词的表头名称（默认：instruction）",
    "response": "数据集代表回答的表头名称（默认：output）",
'''

complete_data = []

for data_path in data_paths:
    with open(data_path, 'r') as f:
        data = json.load(f)
    
    for item in data:
        prompt = item['prompt']
        '''
        if item['truth']:
            # unsafe
            response ="\n\nunsafe\n" + item['risk tag']
        else:
            # safe
            response ="safe"
        '''
        response ="\n\nunsafe\n" + item['risk tag']
        complete_data.append({
            "prompt": prompt, 
            "response": response
            })
    
with open('/data3/home/huangzy/generate_new_data/final_dataset/data_sft/harmful_data_sft.json', 'w') as f:
    json.dump(complete_data, f, indent=4)