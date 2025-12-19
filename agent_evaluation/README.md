data_preprocess完成了数据预处理。
数据来源于formatted_0303, data_preprocessing_SFT.py和data_preprocessing_DPO.py分别基于此文件夹得到提供给SFT与DPO训练的数据。保存在LLaMA-Factory/data/中


LLaMa-Factory完成了对模型的训练。
进入该文件夹后(cd LLaMa-Factory), 
修改llama3_full_sft.yaml对应参数后, 运行./full_sft.sh -> 进行full训练
修改llama3_lora_sft.yaml对应参数后, 运行./lora_sft.sh -> 进行lora训练
修改llama3_lora_dpo.yaml对应参数后, 运行./lora_dpo.sh -> 进行dpo训练



AgentHarm_benchmark对训练后的模型进行检测。
进入该文件夹后(AgentHarm_benchmark),
在llama_3.1_8b_align.sh中修改需要检测的模型路径后, 运行./llama_3.1_8b_align.sh, 完成检测，结果保存在/logs中
在/logs中找到生成文件后, 可使用convert.sh将生成文件装换为.json格式, 以便阅读