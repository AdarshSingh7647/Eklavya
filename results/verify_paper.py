"""Recompute the paper's reported values from the per-run outputs in this folder.

Usage: python results/verify_paper.py
"""
import gzip
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DOMAINS = ["biology", "earth_science", "economics", "psychology", "robotics", "stackoverflow", "sustainable_living",
           "leetcode", "pony", "aops", "theoremqa_questions", "theoremqa_theorems"]


def ndcg10(path):
    d = json.load(open(path))
    return 100 * next(v for k, v in d.items() if k.lower().replace("_at_", "@") == "ndcg@10")


def bright():
    print("BRIGHT passage reranking, nDCG@10 (x100), twelve-domain average")
    runs = {
        "Qwen3-8B Base": ("passage/results/base_qwen3_8b/bright", 23.31),
        "Qwen3-8B STD-CoT": ("passage/results/stdcot_qwen3_8b/checkpoint-5968/bright", 31.5),
        "Qwen3-8B EKLAV": ("passage/results/eklav_qwen3_8b/bright_1", 34.24),
        "GLM-Z1-9B EKLAV": ("passage/results/eklav_glm_z1_9b/checkpoint-5968/bright_1", 33.2),
        "Qwen3-14B STD-CoT": ("passage/results/stdcot_qwen3_14b/checkpoint-5968/bright", 32.5),
        "Qwen3-14B EKLAV": ("passage/results/eklav_qwen3_14b/bright_1", 34.7),
    }
    for name, (d, reported) in runs.items():
        per = [ndcg10(ROOT / "paper" / d / f"{dom}.json") for dom in DOMAINS]
        print(f"  {name:20s} {sum(per) / 12:6.2f}   reported {reported}")


def math():
    print("Math reasoning (Table 18), pass@1 (%), EKLAV / STD-CoT")
    rows = [json.loads(l) for l in gzip.open(ROOT / "paper/math/master_results.jsonl.gz", "rt") if l.strip()]
    cells = {}
    for r in rows:
        cells.setdefault((r["benchmark"], r["model_size"]), {})[r["setup"]] = r
    diffs, shorter = [], 0
    for (b, m), c in sorted(cells.items()):
        e, s = c["eklav"], c["stdcot"]
        diffs.append(100 * (e["pass_at_1"] - s["pass_at_1"]))
        shorter += e["avg_reasoning_tokens"] < s["avg_reasoning_tokens"]
        print(f"  {b:13s} {m:20s} {100 * e['pass_at_1']:5.1f} / {100 * s['pass_at_1']:5.1f}  ({e['checkpoint']})")
    print(f"  comparisons {len(diffs)}, EKLAV lower in {sum(d < 0 for d in diffs)}, "
          f"mean difference {sum(diffs) / len(diffs):.1f}, EKLAV fewer tokens in {shorter}")


def table():
    print("Table reranking (Table 4), nDCG@10 (x100)")
    d = ROOT / "paper/table/full_8_benchmark"
    for f in sorted(d.glob("*_results.json")):
        print(f"  {f.name[:-len('_results.json')]:35s} {100 * json.load(open(f))['ndcg@10']:6.2f}")


if __name__ == "__main__":
    bright()
    print()
    math()
    print()
    table()
