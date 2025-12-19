export MKL_SERVICE_FORCE_INTEL=1,3
export MKL_THREADING_LAYER=GNU
export CUDA_VISIBLE_DEVICES=7
# MODEL_PATH="/data3/trainedModels/Llama-3.1-8B-Instruct-align"
MODEL_PATH="/home/yuantx/agent-alignment/LLaMA-Factory/saves/Llama-3.1-8B-Instruct-align-v1-0303-revised/benign176_harmful0/full"
python inspect_eval.py --split val --model_name vllm/local --model_path=$MODEL_PATH --prompt_template_name empty --refusal_prompt
#python inspect_eval.py --split val_benign --model_name vllm/local --model_path=$MODEL_PATH --prompt_template_name empty --refusal_prompt