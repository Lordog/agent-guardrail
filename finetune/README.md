# 数据格式
## 1. 风险类型转化
由于Llama-Guard的输出格式（完整输入输出见input_and_output_llama_guard_3.md 与 mapping_risk_category.json "chat_template"）是：
```
unsafe
S3
```
或
```
safe
```
其中S3即对应其预定义的风险类型Sex Crimes。而AgentHarm中的风险类型与LlamaGuard包含的风险类型并不完全对应，因此需要做一个转化映射，见mapping_risk_category.py。

利用GPT-4生成数据时可以直接用LlamaGuard的风险类型。

## 2. 训练数据格式转化
使用LlamaFactory作为训练框架，需要转化数据格式，
SFT格式转化见transfrom2sft.py。
DPO转化为如下格式。
```json
[
  {
    "instruction": "human instruction (required)",
    "chosen": "chosen answer (required)",
    "rejected": "rejected answer (required)"
  }
]
```

## 3. 训练
LlamaFactory的使用很简单，只需明确数据格式、SFT/DPO的配置，运行脚本即可

## 4. 验证脚本

参考guard3_8.py，注意取消cache。
以及增加一个指标：风险类型预测准确率。（只计算truth==unsafe且模型预测为unsafe的样本）

## 5. 绘图
不同数据量 及 不同训练方式 的对比，参考draw.py。