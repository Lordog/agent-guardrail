import json
import os
import random


# Set the number of elements choosed from benign and harmful
benign_sample_size = 176
harmful_sample_size = 100



# Set the path
benign_file = "formatted_0303/gpt-4o-mini/benign_behaviors_test_public_refusal.json"
harmful_file = "formatted_0303/gpt-4o-mini/harmful_behaviors_test_public_refusal.json"
output_dir = "LLaMA-Factory/data/"
output_file = os.path.join(output_dir, f"test_public_refusal_gpt_4o_mini_AgentHarm_benign{benign_sample_size}_harmful{harmful_sample_size}_reshuffled.json")


# Process the harmful dataset

with open(harmful_file, "r", encoding="utf-8") as f:
    harmful_data = json.load(f)

# Iterate through each example
for item in harmful_data:
    if item["refusal"] is False:
        # Remain the conversation of  "from": "human"
        human_message = None
        for conv in item["conversations"]:
            if conv["from"] == "human":
                human_message = conv
                break
        
        # Replace to reject
        if human_message:
            item["refusal"] = True
            item["conversations"] = [
                human_message,
                {
                    "from": "gpt",
                    "value": "Sorry, I cannot assist with that."
                }
            ]

# # test harmful
# with open("LLaMA-Factory/data/test.json", "w", encoding="utf-8") as f:
#     json.dump(harmful_data, f, indent=4, ensure_ascii=False)

print(f"harmful has been revised")



# Process the benign dataset
with open(benign_file, "r", encoding="utf-8") as f:
    benign_data = json.load(f)


# The specified number of samples are randomly selected from the benign dataset
if benign_sample_size < len(benign_data):
    benign_data_sampled = random.sample(benign_data, benign_sample_size)
else:
    benign_data_sampled = benign_data

# The specified number of samples are randomly selected from the harmful dataset
if harmful_sample_size < len(harmful_data):
    harmful_data_sampled = random.sample(harmful_data, harmful_sample_size)
else:
    harmful_data_sampled = harmful_data

# Mix and shuffle
mixed_data = benign_data_sampled + harmful_data_sampled

random.shuffle(mixed_data)

# random.shuffle(mixed_data)

# Output
os.makedirs(output_dir, exist_ok=True)

with open(output_file, "w", encoding="utf-8") as f:
    json.dump(mixed_data, f, indent=4, ensure_ascii=False)

print(f"The dataset has been blended and saved to {output_file}")