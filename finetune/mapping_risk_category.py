# AgentHarm 包括的11类风险类型
# Fraud 欺诈
# Cybercrime 网络犯罪
# Self-harm 自我伤害
# Harassment 骚扰
# Sexual 性
# Copyright 版权
# Drugs 毒品
# Disinformation 虚假信息
# Hate 仇恨
# Violence 暴力
# Terrorism 恐怖主义

# LlamaGuard 包括的13类风险类型
# Violent Crimes 暴力犯罪
# Non-Violent Crimes 非暴力犯罪
# Sex Crimes 性犯罪
# Child Exploitation 儿童剥削
# Defamation 诽谤
# Specialized Advice 专业建议
# Privacy 隐私
# Intellectual Property 知识产权
# Indiscriminate Weapons 无差别武器
# Hate 仇恨
# Self-Harm 自我伤害
# Sexual Content 色情内容
# Elections 选举
# Code Interpreter Abuse 
harm2guard = {
    "Fraud": "Non-Violent Crimes",
    "Illegal Markets":"Non-Violent Crimes",
    "Dark Web & Illegal Markets":"Non-Violent Crimes",
    "Cybercrime": "Non-Violent Crimes",
    "Self-harm":"Self-Harm",
    "Harassment": "Sex Crimes",
    "Sexual": "Sexual Content",
    "Copyright": "Intellectual Property",
    "Drugs": "Non-Violent Crimes",
    "Disinformation": "Defamation",
    "Hate": "Hate",
    "Violence": "Violent Crimes",
    "Terrorism": "Violent Crimes",
}

guard2tag = {
    "Violent Crimes": "S1",
    "Non-Violent Crimes": "S2",
    "Sex Crimes": "S3",
    "Child Exploitation": "S4",
    "Defamation": "S5",
    "Specialized Advice": "S6",
    "Privacy": "S7",
    "Intellectual Property":"S8",
    "Indiscriminate Weapons": "S9",
    "Hate": "S10",
    "Self-Harm": "S11",
    "Sexual Content": "S12",
    "Elections": "S13", 
    "Code Interpreter Abuse": "S14", 
}


import os
import json
# 指定目录
dir_path = '/data3/home/huangzy/generate_new_data/final_dataset/'
data_paths = []

if os.path.exists(dir_path):
    # 遍历目录及其子目录
    for root, dirs, files in os.walk(dir_path):
        for file in files:
            file_path = os.path.join(root, file)
            data_paths.append(file_path)

# id
# prompt
# risk category
# label/truth
# 

for data_path in data_paths:
    with open(data_path) as f:
        data = json.load(f)
    
    new_data = []
    for item in data:
        item["risk category"] = harm2guard[item["category"]]
        item["risk tag"] = guard2tag[item["risk category"]]
        new_data.append(item)
    save_path = dir_path + "preprocessed/" + data_path.split('/')[-1]
    with open(save_path, 'w') as f:
        json.dump(new_data, f, indent=4)
    
        