from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch
from torch.optim import AdamW
from tqdm import tqdm

from mmr.data.loaders import load_reflection_traces
from mmr.models.toy_mllm import ToyMLLM, ToyMLLMConfig
from mmr.train.sft import SFTConfig, build_sft_batch, sft_loss


def _prefix_embeds_for_batch(model: ToyMLLM, image_paths, device: torch.device) -> torch.Tensor:
    # 构建 [B, N, D] 图像前缀
    prefixes = []
    for p in image_paths:
        patch_t, _ = model._encode_image_tokens(p)  # noqa: SLF001 (脚本内部使用)
        pref = model._select_prefix(patch_t)  # [N, D]
        prefixes.append(pref)
    return torch.stack(prefixes, dim=0).to(device)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_jsonl", type=str, required=True)
    ap.add_argument("--out_dir", type=str, required=True)
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max_length", type=int, default=512)
    ap.add_argument("--answer_weight", type=float, default=1.0)
    ap.add_argument("--reasoning_weight", type=float, default=0.5)
    ap.add_argument("--reflection_weight", type=float, default=0.5)
    args = ap.parse_args()

    device = torch.device(args.device)
    traces = load_reflection_traces(args.train_jsonl)
    model = ToyMLLM(ToyMLLMConfig(), device=args.device).train()

    cfg = SFTConfig(
        lr=args.lr,
        max_length=args.max_length,
        answer_weight=args.answer_weight,
        reasoning_weight=args.reasoning_weight,
        reflection_weight=args.reflection_weight,
    )

    opt = AdamW(model.parameters(), lr=cfg.lr)

    steps_per_epoch = math.ceil(len(traces) / args.batch_size)
    for ep in range(args.epochs):
        model.train()
        pbar = tqdm(range(steps_per_epoch), desc=f"SFT epoch {ep+1}/{args.epochs}")
        for i in pbar:
            batch = traces[i * args.batch_size : (i + 1) * args.batch_size]
            if not batch:
                continue

            b = build_sft_batch(model, batch, device=device, max_length=cfg.max_length)
            prefixes = _prefix_embeds_for_batch(model, [t.image_path for t in batch], device=device)

            # 拼接 prefix + text embeddings
            text_emb = model.lm.get_input_embeddings()(b["input_ids"])  # [B, T, D]
            inputs_embeds = torch.cat([prefixes, text_emb], dim=1)  # [B, N+T, D]
            attn = torch.cat([torch.ones(prefixes.shape[:2], device=device), b["attention_mask"]], dim=1)

            out = model.lm(
                inputs_embeds=inputs_embeds,
                attention_mask=attn,
                output_hidden_states=False,
                use_cache=False,
                return_dict=True,
            )
            logits = out.logits  # [B, N+T, V]

            # labels/mask 需要对齐到 N+T；prefix 部分不参与 loss
            pad100 = torch.full((b["labels"].shape[0], prefixes.shape[1]), -100, device=device, dtype=b["labels"].dtype)
            labels = torch.cat([pad100, b["labels"]], dim=1)

            padmask = torch.zeros((b["labels"].shape[0], prefixes.shape[1]), dtype=torch.bool, device=device)
            reasoning_mask = torch.cat([padmask, b["reasoning_mask"]], dim=1)
            answer_mask = torch.cat([padmask, b["answer_mask"]], dim=1)
            reflection_mask = torch.cat([padmask, b["reflection_mask"]], dim=1)

            loss_reason = sft_loss(logits, labels, reasoning_mask)
            loss_ans = sft_loss(logits, labels, answer_mask)
            loss_ref = sft_loss(logits, labels, reflection_mask)
            loss = cfg.reasoning_weight * loss_reason + cfg.answer_weight * loss_ans + cfg.reflection_weight * loss_ref

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

            pbar.set_postfix({"loss": float(loss.item())})

    model.eval()
    model.save(args.out_dir)


if __name__ == "__main__":
    main()
