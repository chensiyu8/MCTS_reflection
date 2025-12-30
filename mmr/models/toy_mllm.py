from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
from PIL import Image
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    CLIPImageProcessor,
    CLIPVisionModel,
)

from mmr.models.base import CrossModalHidden, GenerateConfig


@dataclass
class ToyMLLMConfig:
    vision_model: str = "openai/clip-vit-base-patch32"
    text_model: str = "distilgpt2"
    num_image_prefix_tokens: int = 32


class ToyMLLM(nn.Module):
    """
    一个“能跑通流程”的轻量多模态策略网络：
    - 图像：CLIP Vision 输出 patch token（含 CLS）
    - 文本：CausalLM（distilgpt2）
    - 融合：把 patch token 投影到 LM embedding 维度，截断/采样为固定数量前缀 token，拼接到文本 embedding 前

    注意：这不是强性能 MLLM，只用于验证 MCTS/训练/推理闭环。
    """

    def __init__(self, cfg: ToyMLLMConfig, device: str = "cpu"):
        super().__init__()
        self.cfg = cfg
        self.device = torch.device(device)

        self.tokenizer = AutoTokenizer.from_pretrained(cfg.text_model)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.lm = AutoModelForCausalLM.from_pretrained(cfg.text_model)
        self.vision_processor = CLIPImageProcessor.from_pretrained(cfg.vision_model)
        self.vision = CLIPVisionModel.from_pretrained(cfg.vision_model)

        v_dim = self.vision.config.hidden_size
        t_dim = self.lm.config.n_embd
        self.vision_to_text = nn.Linear(v_dim, t_dim, bias=False)

        self.to(self.device)

    def _load_image(self, image_path: str) -> torch.Tensor:
        img = Image.open(image_path).convert("RGB")
        inputs = self.vision_processor(images=img, return_tensors="pt")
        return inputs["pixel_values"].to(self.device)

    @torch.no_grad()
    def _encode_image_tokens(self, image_path: str) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        返回:
        - patch_tokens_text_space: [P, D_text]  (含 CLS/patch)
        - image_global_text_space: [D_text]
        """
        px = self._load_image(image_path)
        out = self.vision(px, output_hidden_states=False, return_dict=True)
        patch = out.last_hidden_state[0]  # [P, Dv]
        patch_t = self.vision_to_text(patch)  # [P, Dt]
        # CLS 作为全局
        global_t = patch_t[0]
        return patch_t, global_t

    def _select_prefix(self, patch_tokens: torch.Tensor) -> torch.Tensor:
        # 丢弃 CLS，保留 patch；不足则补齐/重复，过多则截断
        patches = patch_tokens[1:] if patch_tokens.shape[0] > 1 else patch_tokens
        n = self.cfg.num_image_prefix_tokens
        if patches.shape[0] >= n:
            return patches[:n]
        reps = (n + patches.shape[0] - 1) // max(1, patches.shape[0])
        tiled = patches.repeat(reps, 1)[:n]
        return tiled

    def _build_prompt(self, question: str, history_steps: List[str]) -> str:
        # 明确一步一步输出，便于 MCTS 切分动作
        hist = ""
        if history_steps:
            for i, s in enumerate(history_steps, 1):
                hist += f"Step {i}: {s.strip()}\n"
        prompt = (
            "You are a multimodal reasoning assistant.\n"
            "Given an image and a question, produce step-by-step reasoning.\n"
            "When you are ready, output the final answer as:\n"
            "Final Answer: <answer>\n\n"
            f"Question: {question.strip()}\n"
            f"{hist}"
            "Next step (one step only):"
        )
        return prompt

    @torch.no_grad()
    def generate_one_step(
        self,
        question: str,
        image_path: str,
        history_steps: List[str],
        gen_cfg: GenerateConfig,
    ) -> str:
        patch_t, _ = self._encode_image_tokens(image_path)
        prefix = self._select_prefix(patch_t)  # [N, Dt]

        prompt = self._build_prompt(question, history_steps)
        tok = self.tokenizer(prompt, return_tensors="pt")
        input_ids = tok["input_ids"].to(self.device)
        attn = tok["attention_mask"].to(self.device)

        text_emb = self.lm.get_input_embeddings()(input_ids)[0]  # [T, Dt]
        inputs_embeds = torch.cat([prefix, text_emb], dim=0).unsqueeze(0)  # [1, N+T, Dt]
        attn2 = torch.cat([torch.ones(prefix.shape[0], device=self.device), attn[0]], dim=0).unsqueeze(0)

        out_ids = self.lm.generate(
            inputs_embeds=inputs_embeds,
            attention_mask=attn2,
            max_new_tokens=gen_cfg.max_new_tokens,
            temperature=gen_cfg.temperature,
            top_p=gen_cfg.top_p,
            do_sample=gen_cfg.do_sample,
            pad_token_id=self.tokenizer.eos_token_id,
        )
        # generate 返回的是 token ids（包含“虚拟前缀”后的对齐问题），这里用解码差分来取新文本
        # 为简单起见：直接解码整个序列，再用 prompt 定位截断
        text = self.tokenizer.decode(out_ids[0], skip_special_tokens=True)
        # 尝试取 "Next step (one step only):" 之后的一行
        marker = "Next step (one step only):"
        if marker in text:
            tail = text.split(marker, 1)[1].strip()
        else:
            tail = text.strip()
        step = tail.split("\n", 1)[0].strip()
        # 防止空
        return step if step else "I should inspect the image and relate it to the question."

    @torch.no_grad()
    def rollout(
        self,
        question: str,
        image_path: str,
        history_steps: List[str],
        max_steps: int,
        gen_cfg: GenerateConfig,
    ) -> Tuple[List[str], str]:
        steps = list(history_steps)
        final_answer = ""
        for _ in range(max_steps - len(steps)):
            step = self.generate_one_step(question, image_path, steps, gen_cfg)
            steps.append(step)
            joined = "\n".join([f"Step {i+1}: {s}" for i, s in enumerate(steps)])
            # 触发终止：模型已经给出 Final Answer
            if "final answer:" in joined.lower():
                break
        # 尝试从最后若干步抽取答案
        for s in reversed(steps):
            if "final answer" in s.lower():
                final_answer = s.split(":", 1)[-1].strip()
                break
        if not final_answer:
            # 兜底：让模型直接给最终答案
            prompt = (
                "Given the image and the question, answer concisely.\n"
                f"Question: {question.strip()}\n"
                "Final Answer:"
            )
            patch_t, _ = self._encode_image_tokens(image_path)
            prefix = self._select_prefix(patch_t)
            tok = self.tokenizer(prompt, return_tensors="pt")
            input_ids = tok["input_ids"].to(self.device)
            attn = tok["attention_mask"].to(self.device)
            text_emb = self.lm.get_input_embeddings()(input_ids)[0]
            inputs_embeds = torch.cat([prefix, text_emb], dim=0).unsqueeze(0)
            attn2 = torch.cat([torch.ones(prefix.shape[0], device=self.device), attn[0]], dim=0).unsqueeze(0)
            out_ids = self.lm.generate(
                inputs_embeds=inputs_embeds,
                attention_mask=attn2,
                max_new_tokens=16,
                temperature=0.7,
                top_p=0.9,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id,
            )
            text = self.tokenizer.decode(out_ids[0], skip_special_tokens=True)
            if "final answer:" in text.lower():
                final_answer = text.split("Final Answer:", 1)[-1].strip().split("\n", 1)[0].strip()
            else:
                final_answer = text.strip().split("\n")[-1].strip()
        return steps, final_answer

    @torch.no_grad()
    def cross_modal_hidden_for_text(
        self,
        question: str,
        image_path: str,
        text: str,
        layer_from_top: int = 1,
    ) -> CrossModalHidden:
        """
        为视觉相关性奖励提供“跨模态隐藏空间”：
        - 图像 patch：CLIP patch token 投影到 text space
        - 文本 token：LM 在“图像前缀 + 文本”输入下的隐藏状态（取倒数第 layer_from_top 层）

        注意：Toy-MLLM 的融合是前缀拼接，不是真正 cross-attn，但足以提供可计算的一致性信号。
        """
        patch_t, global_t = self._encode_image_tokens(image_path)
        prefix = self._select_prefix(patch_t)

        prompt = f"Question: {question.strip()}\nText: {text.strip()}\n"
        tok = self.tokenizer(prompt, return_tensors="pt")
        input_ids = tok["input_ids"].to(self.device)
        attn = tok["attention_mask"].to(self.device)
        text_emb = self.lm.get_input_embeddings()(input_ids)[0]
        inputs_embeds = torch.cat([prefix, text_emb], dim=0).unsqueeze(0)
        attn2 = torch.cat([torch.ones(prefix.shape[0], device=self.device), attn[0]], dim=0).unsqueeze(0)

        out = self.lm(
            inputs_embeds=inputs_embeds,
            attention_mask=attn2,
            output_hidden_states=True,
            use_cache=False,
            return_dict=True,
        )
        hs = out.hidden_states  # tuple([1, N+T, D])
        idx = -int(layer_from_top)
        h = hs[idx][0]  # [N+T, D]
        # 只取文本部分（去掉 prefix）
        text_h = h[prefix.shape[0] :]
        return CrossModalHidden(text_hidden=text_h, patch_hidden=patch_t, image_hidden=global_t)

    def generate_reasoning_step(
        self,
        question: str,
        image_path: str,
        history_steps: List[str],
        cfg: GenerateConfig,
    ) -> str:
        return self.generate_one_step(question, image_path, history_steps, cfg)

    def rollout_to_answer(
        self,
        question: str,
        image_path: str,
        history_steps: List[str],
        max_steps: int,
        cfg: GenerateConfig,
    ) -> Tuple[List[str], str]:
        return self.rollout(question, image_path, history_steps, max_steps, cfg)

    def save(self, out_dir: str) -> None:
        p = Path(out_dir)
        p.mkdir(parents=True, exist_ok=True)
        # 保存 LM + 线性层 + 配置；vision 使用 HF 权重，不做额外保存（也可保存）
        self.lm.save_pretrained(str(p / "lm"))
        self.tokenizer.save_pretrained(str(p / "lm"))
        torch.save(self.vision_to_text.state_dict(), str(p / "vision_to_text.pt"))
        (p / "toy_config.json").write_text(json.dumps(asdict(self.cfg), ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, ckpt_dir: str, device: str = "cpu") -> "ToyMLLM":
        p = Path(ckpt_dir)
        cfg = ToyMLLMConfig(**json.loads((p / "toy_config.json").read_text(encoding="utf-8")))
        model = cls(cfg, device=device)
        # 载入微调后的 LM
        model.lm = AutoModelForCausalLM.from_pretrained(str(p / "lm")).to(model.device)
        model.tokenizer = AutoTokenizer.from_pretrained(str(p / "lm"))
        if model.tokenizer.pad_token is None:
            model.tokenizer.pad_token = model.tokenizer.eos_token
        model.vision_to_text.load_state_dict(torch.load(str(p / "vision_to_text.pt"), map_location=model.device))
        model.eval()
        return model
