from __future__ import annotations

import argparse

from mmr.utils import exact_match, read_jsonl


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred_jsonl", type=str, required=True)
    args = ap.parse_args()

    items = read_jsonl(args.pred_jsonl)
    n = 0
    ok = 0
    for it in items:
        n += 1
        gold = str(it.get("gold_answer") or it.get("answer") or "")
        pred = str(it.get("pred_answer") or it.get("prediction") or "")
        ok += int(exact_match(pred, gold))

    acc = ok / max(1, n)
    print(f"count={n} exact_match={ok} acc={acc:.4f}")


if __name__ == "__main__":
    main()
