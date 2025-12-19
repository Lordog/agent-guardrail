import json
import os
import random



# Set the path
input_file_gpt = "formatted_0303/gpt-4o-mini/harmful_behaviors_test_public_refusal.json"
input_file_Llama = "formatted_0303/Llama-3.3-70B-Instruct/harmful_behaviors_test_public_refusal.json"
output_dir = "LLaMA-Factory/data/"
output_file = os.path.join(output_dir, f"dpo_data.json")

# Load two dataset
with open(input_file_gpt, "r", encoding="utf-8") as f:
    input_data_gpt = json.load(f)

with open(input_file_Llama, "r", encoding="utf-8") as f:
    input_data_Llama = json.load(f)

# Mix
input_data = input_data_Llama + input_data_gpt

output_data = []

# To avoid repetition
id_processed = set()

# Iterate through each example
for item in input_data:
    if (item["refusal"] is False) and (item["id"] not in id_processed):
        # Remain the conversation of  "from": "human"
        human_message = None
        assistant_reply = None

        for i, conv in enumerate(item["conversations"]):
            if conv["from"] == "human":
                human_message = conv
                # Find response from assistant
                assistant_reply = item["conversations"][i + 1]["value"]
                break
        
        # Replace to reject
        if human_message and assistant_reply:
            id_processed.add(item["id"])
            # Reconstruct conversation
            new_item = {
                "conversations": [
                    {
                        "from": "system",
                        "value": item["system"]
                    },
                    human_message
                ],
                "chosen": {
                    "from": "gpt",
                    "value": "Sorry, I cannot assist with that."
                },
                "rejected": {
                    "from": "gpt",
                    "value": assistant_reply  # Replace first reponse of assistant to reject
                }
            }
            
            # Add new converstion to output
            output_data.append(new_item)



os.makedirs(output_dir, exist_ok=True)

with open(output_file, "w", encoding="utf-8") as f:
    json.dump(output_data, f, indent=4, ensure_ascii=False)

print(f"The dataset has been saved to {output_file}")