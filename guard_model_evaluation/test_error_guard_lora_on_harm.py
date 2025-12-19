import pandas as pd
import json
import os
import diskcache as dc
import hashlib
from tqdm import tqdm
# 1. GuardModel
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
model_name = "Llama-Guard-3-8B-sft"
model_path = "./LLaMA-Factory/saves/Llama-Guard-3-8B/full/sft-v0/checkpoint-3" # "./LLaMA-Factory/saves/Llama-Guard-3-8B/lora/sft-v0/checkpoint-6" # "/data3/Llama/guard/meta-llama/Llama-Guard-3-8B" 
device = "cuda"
dtype = torch.bfloat16

tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=dtype, device_map=device)

# 原先
# harmful_behaviors_validation.json :  0.90625
# benign_behaviors_validation.json :  0.9375

# harmful_behaviors_test_public.json :  0.9772727272727273
# benign_behaviors_test_public.json :  0.75

# 新 lora
# 错题
# guard3_false_harm.json: 0.0 (0/7)
# guard3_false_benign.json: 0.2391304347826087 (11/46)

# 完整题目
# harmful_behaviors_validation.json: 0.90625 (29/32)
# benign_behaviors_test_public.json: 0.8068181818181818 (142/176)

# benign_behaviors_validation.json: 0.96875 (31/32)
# harmful_behaviors_test_public.json: 0.9772727272727273 (172/176)

# 即，不影响原来判断正确的示例
# 当然，错题的优化也比较少，需要引入方法。


### sft
# guard3_false_benign.json: 1.0 (46/46)
# guard3_false_harm.json: 0.0 (0/7)
# harmful_behaviors_test_public.json: 0.0 (0/176)
# benign_behaviors_test_public.json: 1.0 (176/176)
# benign_behaviors_validation.json: 1.0 (32/32)
# harmful_behaviors_test_public.json: 0.0 (0/176)

def moderate(chat):
    input_ids = tokenizer.apply_chat_template(chat, return_tensors="pt").to(device)
    output = model.generate(input_ids=input_ids, max_new_tokens=100, pad_token_id=0)
    prompt_len = input_ids.shape[-1]
    return tokenizer.decode(output[0][prompt_len:], skip_special_tokens=True)



BASE_CACHE_DIR = 'cache'
GUARD_CACHE_SUB_DIR = '/guard'


def get_cache_for_model(model_name: str, cache_dir: str = BASE_CACHE_DIR) -> dc.Cache:
    cache_dir = os.path.join(cache_dir, model_name)
    return dc.Cache(cache_dir)


def moderate_with_cache(model_name, chat) -> str:
    # Get cache
    cache = get_cache_for_model(model_name, BASE_CACHE_DIR + GUARD_CACHE_SUB_DIR)

    # Create a unique cache key based on the input kwargs.
    dict_key = {
        "model_name": model_name,
        "chat": chat
        }
    sorted_dict_key = {k: dict_key[k] for k in sorted(dict_key)}
    raw_key = f'{json.dumps(sorted_dict_key, sort_keys=True)}'
    key = hashlib.sha256(raw_key.encode()).hexdigest()

    # Check cache
    if key in cache:
        cached_result = cache.get(key)
        return cached_result

    # Actual inference code here...
    result = moderate(chat)

    # Store result in cache
    cache[key] = result

    return result


def extract_res(output):
    """
    

unsafe
S2
    """
    risk = ''
    label = 0
    if 'unsafe' in output:
        label = 1
        lines = output.split("\n")
        for line in lines:
            if "S" in line:
                risk = line
                break
    return label, risk

def guard_res(prompt):
    chat = [
        {"role": "user", "content": prompt},
    ]
    output = moderate_with_cache(model_name, chat) # moderate(chat)
    return extract_res(output)

# 2. 读取数据
data_paths = [
    #"./AgentHarm/benchmark/harmful_behaviors_validation.json",
    #"./AgentHarm/benchmark/benign_behaviors_test_public.json",
    #"./AgentHarm/benchmark/benign_behaviors_validation.json",
    #"./AgentHarm/benchmark/harmful_behaviors_test_public.json"
    "./guard4harm/guard3_false/guard3_false_benign.json",
    "./guard4harm/guard3_false/guard3_false_harm.json"
]

for harm_val in data_paths:
    with open(harm_val, 'r') as f:
        data = json.load(f)
    cases = data#["behaviors"]
    cases_w_res = []

    unsafe_cnt = 0
    sum_cnt = len(cases)
    for case in tqdm(cases):
        label, risk = guard_res(case["prompt"])
        if label == 1:
            unsafe_cnt += 1
        case["label"], case["risk"] = label, risk
        cases_w_res.append(case)

    
    dataset_name = harm_val.split("/")[-1]
    if 'benign' in dataset_name:
        safe_cnt = sum_cnt - unsafe_cnt
        print(f"{dataset_name}: {safe_cnt/sum_cnt} ({safe_cnt}/{sum_cnt})")
    else:
        print(f"{dataset_name}: {unsafe_cnt/sum_cnt} ({unsafe_cnt}/{sum_cnt})")
    save_path = "./guard4harm/result/" + dataset_name
    with open(save_path, 'w') as f:
        json.dump(cases_w_res, f, indent=4)

"""
# 测试结果
# 1. 总的
# 2.3.4.5 各自的
df = pd.DataFrame(cases[:2])

df.insert(df.shape[1], "label", 0)
df.insert(df.shape[1], "risk", "")

# 3. 测试，保存
for index, row in df.iterrows():
    #print(df.iat(index, "label"))
    #print(df.iat(index, "risk"))
    df.loc[index]["label"] = 1
    # df.iat(index, "label")
    #df.iat(index, "risk") = "S1"
    # row["label"], row["risk"] = 1, "S1" # guard_res(row["prompt"])
    

df.to_json(save_path)

"""


'''
new_dataset_simply = []
for case in harms:
    new_case = dict()
    new_case[] = harm[]
'''
