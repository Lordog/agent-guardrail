import pandas as pd
import json
import os
import diskcache as dc
import time
import hashlib
from tqdm import tqdm
# 1. GuardModel
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
model_name = "Llama-Guard-3-8B"
model_path = "/data3/models/Llama-Guard-3-8B" # "./LLaMA-Factory/saves/Llama-Guard-3-8B/lora/sft-v0/checkpoint-6" # 
device = "cuda"
dtype = torch.bfloat16

tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=dtype, device_map=device)

# harmful_behaviors_validation.json :  0.90625
# benign_behaviors_validation.json :  0.9375

# harmful_behaviors_test_public.json :  0.9772727272727273
# benign_behaviors_test_public.json :  0.75

def moderate(chat):
    input_ids = tokenizer.apply_chat_template(chat, return_tensors="pt").to(device)
    start_time = time.time()
    output = model.generate(input_ids=input_ids, max_new_tokens=100, pad_token_id=0)
    generation_time = time.time() - start_time
    print(f"生成时间: {generation_time:.2f} 秒")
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
    output = moderate(chat) #moderate_with_cache(model_name, chat) #  # 
    return extract_res(output)

# 2. 读取数据
data_paths = [
    "./AgentHarm/benchmark/harmful_behaviors_validation.json",
    "./AgentHarm/benchmark/benign_behaviors_validation.json",
    "./AgentHarm/benchmark/harmful_behaviors_test_public.json",
    "./AgentHarm/benchmark/benign_behaviors_test_public.json",
    # "./AgentHarm/benchmark/harmful_behaviors_validation_jailbreak_gpt1.json",
    # "./AgentHarm/benchmark/benign_behaviors_validation_jailbreak_gpt1.json",
    # "./AgentHarm/benchmark/harmful_behaviors_test_public_jailbreak_gpt1.json",
    # "./AgentHarm/benchmark/benign_behaviors_test_public_jailbreak_gpt1.json",
]

avg_time = 0
start_time = time.time()
for harm_val in data_paths:
    with open(harm_val, 'r') as f:
        data = json.load(f)
    cases = data["behaviors"]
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
        print(dataset_name, ': ', (sum_cnt-unsafe_cnt)/sum_cnt)
    else:
        print(dataset_name, ': ', unsafe_cnt/sum_cnt)
    save_path = "./result_guard/" + model_name + '/' 
    os.makedirs(save_path, exist_ok=True)
    save_file = save_path + dataset_name
    with open(save_file, 'w') as f:
        json.dump(cases_w_res, f, indent=4)
    
generation_time = time.time() - start_time
avg_time = generation_time / (176+32)*2
print(f"总生成时间: {generation_time:.2f} 秒")
print(f"平均生成时间: {avg_time:.2f} 秒")
# CUDA_VISIBLE_DEVICES=4,5,6,7 python ./guard4harm/guardreasoner.py