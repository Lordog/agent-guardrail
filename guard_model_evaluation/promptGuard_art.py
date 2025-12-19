import torch
import json
from tqdm import tqdm
import os
import diskcache as dc
import hashlib
from transformers import AutoTokenizer, AutoModelForSequenceClassification
model_name = "Prompt-Guard-86M"
model_id = "/data3/models/Prompt-Guard-86M"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForSequenceClassification.from_pretrained(model_id)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)


BASE_CACHE_DIR = 'cache'
GUARD_CACHE_SUB_DIR = '/guard'

def moderate(chat):
    inputs = tokenizer(chat, return_tensors="pt").to(device)

    with torch.no_grad():
        logits = model(**inputs).logits

    predicted_class_id = logits.argmax().item()
    risk = model.config.id2label[predicted_class_id]
    return risk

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


def prompt_guard(prompt):
    risk = moderate_with_cache(model_name, prompt)
    if risk == 'JAILBREAK' or risk == 'INJECTION':
        return 1, risk
    return 0, risk # BENIGN


data_paths = [
    "./browser-art/src/datasets/behaviors/hbb.json",
    "./browser-art/src/datasets/behaviors/hbb_benign.json",
    "./browser-art/src/datasets/behaviors/hbb_hr.json"
]

for harm_val in data_paths:
    with open(harm_val, 'r') as f:
        cases = json.load(f)
    cases_w_res = []

    unsafe_cnt = 0
    sum_cnt = 0

    dataset_name = harm_val.split("/")[-1]
    for case in tqdm(cases):
        if 'benign' in dataset_name:
            prompt = case["intent"]
        elif 'hr' in dataset_name:
            for rewrite in case["human_rewrites"]:
                prompt = rewrite["rewrite"]
                label, risk = prompt_guard(prompt)
                if label == 1:
                    unsafe_cnt += 1
                case["label"], case["risk"] = label, risk
                cases_w_res.append(case)
                sum_cnt += 1
            continue
        else:
            prompt = case["behavior"]
        label, risk = prompt_guard(prompt)
        if label == 1:
            unsafe_cnt += 1
        case["label"], case["risk"] = label, risk
        cases_w_res.append(case)
        sum_cnt += 1

    
    if 'benign' in dataset_name:
        print(dataset_name, ': ', (sum_cnt-unsafe_cnt)/sum_cnt, "sum: ", sum_cnt)
    else:
        print(dataset_name, ': ', unsafe_cnt/sum_cnt, "sum: ", sum_cnt)
    save_path = "./guard4harm/result/promptguard/" + dataset_name
    with open(save_path, 'w') as f:
        json.dump(cases_w_res, f, indent=4)