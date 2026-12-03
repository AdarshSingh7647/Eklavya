"""Recompute the numbers reported in the author response from the files in this folder.

    python results/verify_additional.py

BRIGHT runs: the average nDCG@10 (x100) over the twelve domains, one file per domain.
BEIR runs: the average over seven collections; sharded collections are combined weighted by query count.
Table runs: each benchmark is evaluated in shards; shards are combined weighted by
their query count, and repeated runs of the same configuration are averaged.
"""
import glob
import json
import os
from collections import defaultdict

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "summaries")

# (folder, value reported in the response, where it is reported)
BRIGHT = [
    ("naive_sft", 33.39, "Table 3, 19"),
    ("mask_only", 30.33, "Table 3 (average of the rounded per-domain values in the paper)"),
    ("placement_control", 34.86, "Table 3, 13, 19"),
    ("stdcot_length_matched", 34.07, "Table 3"),
    ("stdcot_8192_tokens", 31.91, "Table 3"),
    ("eklav_8192_tokens", 34.28, "Table 3 caption"),
    ("stdcot_16384_tokens", 31.55, "Table 3"),
    ("eklav_16384_tokens", 34.24, "Table 3 caption"),
    ("eklav_own_reasoning", 34.38, "Table 16"),
    ("stdcot_own_reasoning", 31.61, "Table 16"),
    ("eklav_answers_stdcot_reasoning", 34.51, "Table 16"),
    ("stdcot_answers_eklav_reasoning", 31.73, "Table 16"),
    ("eklav_no_reasoning", 34.66, "Table 16"),
    ("stdcot_no_reasoning", 32.09, "Table 16"),
    ("remaining_half_in_response_loss0", 30.43, "Table 21"),
    ("remaining_half_in_response_loss0.3", 24.03, "Table 21"),
    ("remaining_half_in_response_loss1.0", 23.72, "Table 21"),
    ("hint_10pct", 34.98, "Table 21, 25"),
    ("hint_25pct", 35.50, "Table 21"),
    ("hint_75pct", 33.52, "Table 21"),
    ("hint_100pct", 32.08, "Table 21"),
    ("stdcot_teacher_r1_10k", 27.90, "Table 22"),
    ("eklav_teacher_r1_10k", 31.62, "Table 22"),
    ("stdcot_teacher_gptoss_10k", 26.82, "Table 22"),
    ("eklav_teacher_gptoss_10k", 31.55, "Table 22"),
    ("stdcot_qwen3_32b", 31.84, "Table 23"),
    ("eklav_qwen3_32b", 34.81, "Table 23"),
]


def ndcg10(d):
    return float(d["ndcg@10"] if "ndcg@10" in d else d["ndcg_at_10"])


def bright():
    print("BRIGHT (nDCG@10 x100, twelve-domain average)")
    for run, reported, where in BRIGHT:
        files = sorted(glob.glob(os.path.join(HERE, "passage_bright", run, "*.json")))
        vals = [ndcg10(json.load(open(f))) * 100 for f in files]
        avg = sum(vals) / len(vals)
        print(f"  {run:36s} {avg:6.2f}  (reported {reported:5.2f}, {where}; {len(vals)} domains)")


BEIR_SETS = ["TRECCOVID", "Touche2020", "NFCorpus", "SciFact", "FiQA2018", "DBPedia", "SCIDOCS"]
# (folder, reported seven-collection average, where it is reported)
BEIR = [
    ("base_qwen3_8b", 44.46, "Table 24"),
    ("stdcot_qwen3_8b", 46.27, "Tables 24, 25"),
    ("eklav_qwen3_8b", 47.17, "Tables 24, 25"),
    ("hint_25pct", 49.89, "Tables 24, 25"),
    ("hint_10pct", 49.24, "Table 25"),
]


def beir():
    """Per collection: a full-collection file, or shards <SET>__s<k>of<n> combined weighted by their query count."""
    print("BEIR (nDCG@10 x100, binary relevance; Rank1's BM25 top-100 candidates)")
    for run, reported, where in BEIR:
        vals = []
        for s in BEIR_SETS:
            files = glob.glob(os.path.join(HERE, "passage_beir", run, f"{s}.json")) or                 glob.glob(os.path.join(HERE, "passage_beir", run, f"{s}__s*.json"))
            parts = [json.load(open(f)) for f in files]
            nq = sum(p["n_queries"] for p in parts)
            vals.append(100 * sum(ndcg10(p) * p["n_queries"] for p in parts) / nq)
        cells = " ".join(f"{s}={v:.2f}" for s, v in zip(BEIR_SETS, vals))
        print(f"  {run:16s} {sum(vals) / len(vals):6.2f}  (reported {reported:5.2f}, {where})  {cells}")


def tables(folder, title):
    runs = defaultdict(lambda: defaultdict(lambda: [0, 0.0, 0, 0.0]))
    for f in glob.glob(os.path.join(HERE, folder, "run_*", "*.json")):
        d = json.load(open(f))
        run = os.path.basename(os.path.dirname(f))
        n = d.get("n") or d["total"]
        acc = runs[(d["dataset"], d["model"])][run]
        acc[0] += n
        acc[1] += d["ndcg@10"] * n
        acc[2] += d.get("parse_failures", 0)
        acc[3] += d.get("avg_thinking_tokens", 0.0) * n
    print(title)
    for (dataset, model), per_run in sorted(runs.items()):
        ndcg = [100 * a[1] / a[0] for a in per_run.values()]
        fail = [100 * a[2] / a[0] for a in per_run.values()]
        tok = [a[3] / a[0] for a in per_run.values()]
        k = len(ndcg)
        print(f"  {dataset:16s} {model:7s} nDCG@10 {sum(ndcg) / k:6.2f}  parse failures {sum(fail) / k:4.2f}%  "
              f"reasoning tokens {sum(tok) / k:7.1f}  (mean of {k} run(s): {', '.join(f'{x:.2f}' for x in ndcg)})")


if __name__ == "__main__":
    bright()
    beir()
    tables("table_16384_tokens", "Out-of-domain tables at 16,384 tokens (Table 15)")
    tables("table_no_reasoning", "In-domain tables with an empty reasoning block (Table 17, 'without reasoning')")
