 ## 多模态 MCTS + 过程反思 + GRPO 框架（可运行最小实现）
 
 本项目实现了你描述的整体流程：
 - **反思型推理数据生成**：以多模态策略网络为基础，用 **MCTS** 系统探索多步推理；在扩展阶段引入**视觉相关性筛选**；在模拟阶段生成正确/错误轨迹并构造**反思修正轨迹**；用答案正确性 + 视觉一致性 + 反思价值构成节点综合奖励。
 - **模型训练**：用 MCTS 生成的反思数据做 **SFT（答案/推理/反思三损失）**；并实现 **GRPO**（群体内相对优势）对策略进一步优化。
 - **模型推理/评测**：推理阶段不再依赖 MCTS，端到端生成多步推理与最终答案；提供评测脚本（支持你把 MMMU 转成 JSONL 后评测）。
 
 为保证“能跑起来”，默认提供一个轻量 **Toy-MLLM**：
 - 视觉：`openai/clip-vit-base-patch32`（patch token）
 - 文本：`distilgpt2`
 - 融合：把图像 patch 表示投影到 LM embedding 维度，作为**图像前缀 token**拼到文本前（prefix fusion）
 
 你后续可以替换为真实 MLLM（LLaVA/Qwen-VL 等）：只要实现 `mmr.models.base.MultimodalPolicy` 接口即可。
 
 ### 安装
 
 在 `/workspace` 下：
 
 ```bash
 pip install -e .
 ```
 
 ### 数据格式（JSONL）
 
 生成/训练/评测均使用 JSONL，每行一个样本：
 
 ```json
 {"id":"x1","question":"...","image_path":"path/to/img.png","answer":"..."}
 ```
 
 ### 1) 生成反思型推理数据（MCTS）
 
 ```bash
 mmr-generate \
   --input_jsonl data/mmmu_like.jsonl \
   --out_jsonl data/reflection_traces.jsonl \
   --num_iters 24 \
   --expand_samples 12 \
   --keep_topk 5 \
   --max_steps 8
 ```
 
 ### 2) SFT + 反思一致性训练
 
 ```bash
 mmr-train-sft \
   --train_jsonl data/reflection_traces.jsonl \
   --out_dir runs/sft \
   --epochs 1 \
   --batch_size 2
 ```
 
 ### 3) GRPO 训练（群体相对策略优化）
 
 ```bash
 mmr-train-grpo \
   --train_jsonl data/reflection_traces.jsonl \
   --init_dir runs/sft \
   --out_dir runs/grpo \
   --epochs 1 \
   --batch_size 1
 ```
 
 ### 4) 推理与评测
 
 ```bash
 mmr-infer --ckpt_dir runs/grpo --input_jsonl data/mmmu_like.jsonl --out_jsonl runs/preds.jsonl
 mmr-eval  --pred_jsonl runs/preds.jsonl
 ```
 
 ### 目录结构
 
 - `mmr/`
   - `models/`：多模态策略网络封装 + Toy-MLLM
   - `mcts/`：状态/动作/树搜索、奖励、反思数据构造
   - `data/`：数据结构与加载
   - `train/`：SFT/GRPO 训练实现
   - `scripts/`：命令行入口
 
 ### 说明
 
 - 本实现重点是把你文中的“公式/机制”落成**可执行代码**，并提供可替换接口；默认 Toy-MLLM 的效果不代表真实 MMMU SOTA，只用于验证流程闭环。
 - 若你已有 MMMU 数据，请转为 JSONL（字段 `question/image_path/answer`）即可跑通。
