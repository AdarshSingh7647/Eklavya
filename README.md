# EKLAV: Elicited Key CoT Learning via Answer-Only Supervision

[![arXiv](https://img.shields.io/badge/arXiv-2607.25182-b31b1b)](https://arxiv.org/abs/2607.25182)
[![Models](https://img.shields.io/badge/🤗_Models-Hugging_Face-yellow)](https://huggingface.co/AdarshSingh7647)
![Python](https://img.shields.io/badge/python-3.9%2B-informational)

Code, released checkpoints and per-query results for **Eklav**, a reranking method that
uses the teacher's reasoning trace as training context and supervises only the final task answer.

## Abstract

Reasoning distillation usually trains a student to imitate a teacher's chain-of-thought trace and final answer.
We introduce Eklav, a reranking method that uses the teacher trace as training context and supervises only the final task answer.
For pointwise passage reranking, Eklav places a filtered prefix of the trace in the prompt.
For listwise table reranking, it places the complete trace in the prompt.
The teacher trace is removed at inference, so the student produces the final ranking from the original task input.
On BRIGHT passage reranking, Eklav improves the twelve-domain average for every checkpoint from 4B to 14B across two model families.
It wins 41 of 48 model and domain comparisons, reduces estimated training compute by 23.8 to 31.6%, and reduces inference time by 15.4 to 32.7%.
The method also transfers without retraining to seven held-out BEIR collections.
On eight table-reranking benchmarks, Eklav is best on seven at the standard 8,192-token budget.
It produces valid rankings more reliably than full-trace distillation.
Generated-trace analysis shows that Eklav students state verdicts later and reverse fewer decisions.
These results establish Eklav as an answer-focused method for passage and table reranking.
The recipe uses a fixed teacher corpus and requires no student rollouts or iterative teacher feedback.

## Method

Each training example is a triple $(x, r, a)$: task input, teacher reasoning trace, final answer.
Standard distillation (std-CoT) trains on the trace and the answer. Eklav keeps the trace in the training sequence as context and applies the loss only to the answer:

| Method | Student context for answer prediction | Supervision |
|---|---|---|
| std-CoT | Task input and teacher trace | Teacher reasoning and answer tokens |
| Naive-SFT | Task input | Answer tokens only |
| Masked Distillation (Kalwar et al., 2026) | Question and teacher reasoning informs feedback | Solution tokens |
| **Eklav** | Task input and teacher trace, with task-dependent placement | Answer tokens only |

**Pointwise passage reranking.** The trace is split into sentences $r = (r_1, \ldots, r_m)$ at $k = \operatorname{round}(m/2)$.
A lexical filter removes sentences that explicitly state the verdict from the first half. The filtered prefix becomes the prompt-side hint:

$$\Phi_{\mathrm{point}}(r) = \big(F(r_{1:k}), \varnothing\big).$$

Only the final verdict is supervised. The remainder of the trace is discarded.

**Listwise table reranking.** The complete teacher trace is placed in the prompt and only the ranking is supervised:

$$\Phi_{\mathrm{list}}(r) = (r, \varnothing).$$

Training sequences are $y^{\mathrm{STD}} = [x \parallel r \parallel a]$, $y^{\mathrm{EK}} = [x \parallel h_\tau(r) \parallel a]$ and $y^{\mathrm{Naive}} = [x \parallel a]$.
The Mask-only control keeps the complete trace in the assistant context with the answer-only loss:
$y^{\mathrm{Mask}} = [x \parallel r \parallel a]$ with $\mathcal{M}_{\mathrm{Mask}} = \mathrm{pos}(a)$.

At evaluation the teacher context is removed. The student receives $x$ only, generates its own reasoning, and then answers.
For passages the score is $s(q,d) = p_\theta(\texttt{true} \mid q, d, \hat r)$.

## Released models

Checkpoints are on the Hugging Face Hub under `AdarshSingh7647`. Base models are the Qwen3 and GLM-Z1 checkpoints named in the paper.

| Task | Student | std-CoT | Eklav |
|---|---|---|---|
| Passage reranking | Qwen3-0.6B | [Std-SFT-Passage-0.6B](https://huggingface.co/AdarshSingh7647/Std-SFT-Passage-0.6B) | [Eklav-Passage-0.6B](https://huggingface.co/AdarshSingh7647/Eklav-Passage-0.6B) |
| Passage reranking | Qwen3-4B | [Std-SFT-Passage-4B](https://huggingface.co/AdarshSingh7647/Std-SFT-Passage-4B) | [Eklav-Passage-4B](https://huggingface.co/AdarshSingh7647/Eklav-Passage-4B) |
| Passage reranking | Qwen3-8B | [Std-SFT-Passage-8B](https://huggingface.co/AdarshSingh7647/Std-SFT-Passage-8B) | [Eklav-Passage-8B](https://huggingface.co/AdarshSingh7647/Eklav-Passage-8B) |
| Passage reranking | GLM-Z1-9B | [Std-SFT-Passage-9B](https://huggingface.co/AdarshSingh7647/Std-SFT-Passage-9B) | [Eklav-Passage-9B](https://huggingface.co/AdarshSingh7647/Eklav-Passage-9B) |
| Passage reranking | Qwen3-14B | [Std-SFT-Passage-14B](https://huggingface.co/AdarshSingh7647/Std-SFT-Passage-14B) | [Eklav-Passage-14B](https://huggingface.co/AdarshSingh7647/Eklav-Passage-14B) |
| Passage reranking | Qwen3-32B | [Std-SFT-Passage-32B](https://huggingface.co/AdarshSingh7647/Std-SFT-Passage-32B) | [Eklav-Passage-32B](https://huggingface.co/AdarshSingh7647/Eklav-Passage-32B) |
| Table reranking | Qwen3-8B | [Std-SFT-Table-8B](https://huggingface.co/AdarshSingh7647/Std-SFT-Table-8B) | [Eklav-Table-8B](https://huggingface.co/AdarshSingh7647/Eklav-Table-8B) |

Naive-SFT table checkpoint (Qwen3-8B): [Naive-SFT-Table-8B](https://huggingface.co/AdarshSingh7647/Naive-SFT-Table-8B).

Ablation checkpoints (Qwen3-8B passage reranking; each model card lists its exact paper scores and links to the others):

| Checkpoint | What differs |
|---|---|
| [Naive-SFT-Passage-8B](https://huggingface.co/AdarshSingh7647/Naive-SFT-Passage-8B) | answer only, no teacher context (0% prefix) |
| [Eklav-Passage-8B-Hint10](https://huggingface.co/AdarshSingh7647/Eklav-Passage-8B-Hint10) | Eklav with a 10% prefix |
| [Eklav-Passage-8B-Hint25](https://huggingface.co/AdarshSingh7647/Eklav-Passage-8B-Hint25) | Eklav with a 25% prefix (best on BRIGHT and BEIR) |
| [Eklav-Passage-8B-Hint75](https://huggingface.co/AdarshSingh7647/Eklav-Passage-8B-Hint75) | Eklav with a 75% prefix |
| [Eklav-Passage-8B-Hint100](https://huggingface.co/AdarshSingh7647/Eklav-Passage-8B-Hint100) | Eklav with the full filtered trace in the prompt |
| [Placement-Control-Passage-8B](https://huggingface.co/AdarshSingh7647/Placement-Control-Passage-8B) | the same 50% prefix placed in the response with no loss on it |
| [Std-SFT-LenMatched-Passage-8B](https://huggingface.co/AdarshSingh7647/Std-SFT-LenMatched-Passage-8B) | std-CoT on the 50% prefix and the verdict only (length matched) |
| [Remain-W1-Passage-8B](https://huggingface.co/AdarshSingh7647/Remain-W1-Passage-8B) | Eklav plus the remaining half of the trace in the response, loss weight 1.0 |
| [Remain-W03-Passage-8B](https://huggingface.co/AdarshSingh7647/Remain-W03-Passage-8B) | Eklav plus the remaining half of the trace in the response, loss weight 0.3 |
| [Eklav-Passage-8B-R1-10k](https://huggingface.co/AdarshSingh7647/Eklav-Passage-8B-R1-10k) | Eklav with 10k DeepSeek-R1 traces |
| [Std-SFT-Passage-8B-R1-10k](https://huggingface.co/AdarshSingh7647/Std-SFT-Passage-8B-R1-10k) | std-CoT with 10k DeepSeek-R1 traces |
| [Eklav-Passage-8B-GPTOSS-10k](https://huggingface.co/AdarshSingh7647/Eklav-Passage-8B-GPTOSS-10k) | Eklav with 10k gpt-oss-120b traces |
| [Std-SFT-Passage-8B-GPTOSS-10k](https://huggingface.co/AdarshSingh7647/Std-SFT-Passage-8B-GPTOSS-10k) | std-CoT with 10k gpt-oss-120b traces |

## Results

All scores are nDCG@10 scaled by 100. Passage results are BRIGHT averages over twelve domains with Rank1's BM25 top-100 candidates.

### Passage reranking (BRIGHT)

**Table 2.** BRIGHT average nDCG@10 across model families and scales. Eklav improves over std-CoT at every scale and across both families.

| Student | std-CoT | Eklav | Gain | Wins |
|---|---|---|---|---|
| Qwen3-4B | 29.3 | **31.5** | +2.2 | 9/12 |
| Qwen3-8B | 31.5 | **34.2** | +2.7 | 11/12 |
| GLM-Z1-9B | 30.1 | **33.2** | +3.1 | 11/12 |
| Qwen3-14B | 32.5 | **34.7** | +2.2 | 10/12 |
| Qwen3-32B | 31.8 | **34.8** | +3.0 | 10/12 |

**Table 3.** BRIGHT, all twelve domains, Qwen3-8B (nDCG@10 × 100). Mask-only keeps the full trace in the assistant context and masks its loss. Δ is Eklav minus std-CoT in points.

| Domain | std-CoT | Mask-only | Eklav | Δ |
|---|---|---|---|---|
| Biology | 45.25 | 44.95 | **50.00** | +4.75 |
| Earth Science | 43.13 | 41.46 | **49.25** | +6.12 |
| Economics | 29.27 | 26.63 | **30.88** | +1.61 |
| Psychology | 35.77 | 35.06 | **42.42** | +6.65 |
| Robotics | 24.18 | 25.26 | **27.87** | +3.69 |
| StackOverflow | 30.53 | 29.15 | **32.41** | +1.88 |
| Sustainable Living | 34.92 | 31.92 | **35.59** | +0.67 |
| Pony | 33.45 | 34.83 | **37.60** | +4.15 |
| LeetCode | 21.59 | 19.92 | **25.70** | +4.11 |
| AoPS | 9.66 | 8.28 | **9.70** | +0.04 |
| TheoremQA-Theorems | **43.37** | 41.44 | 40.95 | −2.42 |
| TheoremQA-Questions | 26.96 | 25.02 | **28.46** | +1.50 |
| **Average** | 31.51 | 30.33 | **34.24** | +2.73 |

**Controls (Table 3, bottom).** Twelve-domain averages for Qwen3-8B. Δ% is (Eklav − row) / row × 100.

| Condition | Prompt | Response | Loss | nDCG@10 | Δ% |
|---|---|---|---|---|---|
| Base (untrained) | – | – | – | 23.31 | +46.89 |
| Naive-SFT | input | verdict | – | 33.39 | +2.55 |
| std-CoT | input | full trace, verdict | 1.0 | 31.51 | +8.66 |
| Mask-only | input | full trace, verdict | 0 | 30.33 | +12.89 |
| Placement control | input | prefix, verdict | 0 | 34.86 | −1.78 |
| std-CoT (length-matched) | input | prefix, verdict | 1.0 | 34.07 | +0.50 |
| std-CoT (extended, 8,192 tokens) | input | full trace, verdict | 1.0 | 31.91 | +7.43 |
| std-CoT (extended, 16,384 tokens) | input | full trace, verdict | 1.0 | 31.55 | +8.53 |
| **Eklav** | input, prefix (50%) | verdict | – | **34.24** | 0 |

**Table 21.** Adding the remaining reasoning back and changing the hint size on BRIGHT (Qwen3-8B). Δ is the row minus Eklav in points.

| Condition | Loss on remaining half | nDCG@10 | Δ |
|---|---|---|---|
| Eklav (50% hint in the prompt, rest not used) | – | **34.24** | 0 |
| Remaining half in the response | 0 | 30.43 | −3.81 |
| Remaining half in the response | 0.3 | 24.03 | −10.21 |
| Remaining half in the response | 1.0 | 23.72 | −10.52 |
| Hint 10% (rest not used) | – | 34.98 | +0.74 |
| Hint 25% (rest not used) | – | 35.50 | +1.26 |
| Hint 75% (rest not used) | – | 33.52 | −0.72 |
| Hint 100% (whole filtered trace in the prompt) | – | 32.08 | −2.16 |

**Table 25.** Hint size on BRIGHT and on the held-out BEIR collections (Qwen3-8B). Only the size of the filtered hint changes. BEIR values average the seven collections of Table 24.

| Benchmark | 10% | 25% | 50% | 75% | 100% | std-CoT |
|---|---|---|---|---|---|---|
| BRIGHT (12 domains) | 34.98 | 35.50 | 34.24 | 33.52 | 32.08 | 31.51 |
| BEIR (7 collections, held out) | 49.24 | **49.89** | 47.17 | – | – | 46.27 |

**Table 24.** Held-out passage collections (BEIR nDCG@10, binary relevance), Qwen3-8B, Rank1's BM25 top-100 candidates, no retraining. Queries are the evaluated queries with at least one relevant passage.

| Collection | Queries | Base | std-CoT | Eklav (50%) | Eklav (25%) |
|---|---|---|---|---|---|
| TREC-COVID | 50 | 85.61 | 88.96 | 86.50 | 89.98 |
| Touché-2020 | 49 | 29.29 | 24.99 | 29.82 | 31.60 |
| NFCorpus | 323 | 34.95 | 36.02 | 36.14 | 37.75 |
| SciFact | 300 | 72.22 | 74.60 | 73.82 | 79.01 |
| FiQA-2018 | 648 | 35.30 | 38.43 | 41.05 | 43.26 |
| DBPedia | 400 | 38.09 | 43.07 | 44.85 | 47.59 |
| SCIDOCS | 1,000 | 15.74 | 17.85 | 18.00 | 20.06 |
| **Average** | | 44.46 | 46.27 | 47.17 | 49.89 |

**Table 22.** Second teacher (BRIGHT nDCG@10 × 100). Qwen3-8B trained on the same 10,000 rows with DeepSeek-R1 or gpt-oss-120b traces.

| Condition | Bio | Earth | Econ | Psych | Rob | StackOv | Sus | Leet | Pony | AoPS | TheoQ | TheoT | Avg |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Base (untrained) | 23.87 | 31.82 | 23.03 | 25.31 | 19.75 | 25.57 | 21.56 | 16.78 | 20.61 | 10.16 | 22.83 | 38.40 | 23.31 |
| std-CoT, R1 | 41.30 | 39.96 | 24.89 | 32.75 | 19.57 | 27.15 | 29.16 | 14.17 | 34.56 | 8.94 | 23.86 | 38.49 | 27.90 |
| std-CoT, gpt-oss | 41.81 | 31.97 | 25.18 | 33.94 | 20.96 | 28.06 | 29.10 | 14.01 | 32.32 | 7.05 | 20.96 | 36.47 | 26.82 |
| Eklav, R1 | 42.11 | 44.71 | 29.96 | 39.01 | 23.57 | 29.39 | 33.85 | 24.39 | 32.02 | 9.63 | 28.68 | 42.08 | 31.62 |
| Eklav, gpt-oss | 42.23 | 44.78 | 28.64 | 39.12 | 26.17 | 29.95 | 32.76 | 22.01 | 37.22 | 8.68 | 27.19 | 39.89 | 31.55 |
| Δ% Eklav vs std-CoT, R1 | +2.0 | +11.9 | +20.4 | +19.1 | +20.4 | +8.3 | +16.1 | +72.1 | −7.3 | +7.7 | +20.2 | +9.3 | +13.3 |
| Δ% Eklav vs std-CoT, gpt-oss | +1.0 | +40.1 | +13.7 | +15.3 | +24.9 | +6.7 | +12.6 | +57.1 | +15.2 | +23.1 | +29.7 | +9.4 | +17.6 |

**Table 23.** Qwen3-32B student (BRIGHT nDCG@10 × 100), full training set, DeepSeek-R1 teacher, recipe of the paper. Δ% is (Eklav − std-CoT) / std-CoT × 100.

| Method | Bio | Earth | Econ | Psych | Rob | StackOv | Sus | Leet | Pony | AoPS | TheoQ | TheoT | Avg |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| std-CoT | 48.8 | 42.4 | 26.5 | 37.1 | 25.2 | 32.2 | 35.4 | 19.1 | 38.4 | 10.2 | 25.0 | 41.9 | 31.8 |
| Eklav | 50.7 | 47.4 | 33.2 | 46.1 | 26.3 | 35.6 | 36.6 | 27.2 | 34.5 | 8.6 | 28.1 | 43.4 | 34.8 |
| Δ% | +3.8 | +12.0 | +25.5 | +24.2 | +4.4 | +10.6 | +3.3 | +42.3 | −10.0 | −15.4 | +12.4 | +3.7 | +9.3 |

### Passage cost and speed

**Table 6.** Training FLOPs and inference time, passage reranking. Training values are 6ND estimates (×10¹⁸ FLOPs). Inference is wall-clock minutes on a single A100 with vLLM, greedy decoding, batch size 1.

| Student | std-CoT FLOPs | Eklav FLOPs | Reduction | std-CoT (min) | Eklav (min) | Reduction |
|---|---|---|---|---|---|---|
| Qwen3-4B | 10.93 | 7.55 | 30.9% | 118.5 | 79.8 | 32.7% |
| Qwen3-8B | 21.50 | 14.70 | 31.6% | 132.0 | 95.5 | 27.7% |
| GLM-Z1-9B | 23.70 | 16.61 | 29.9% | 104.4 | 88.3 | 15.4% |
| Qwen3-14B | 35.29 | 26.89 | 23.8% | 176.1 | 139.0 | 21.1% |

**Table 7.** Verdict timing and reversals for Qwen3-8B on 899 matched passage-reranking pairs. Position is the fraction of the reasoning trace elapsed at the first detected relevance verdict (0 = start, 1 = end).

| Method | Detection (% traces) | Mean first position | Median first position | Q1 | ≥1 reversal (% traces) | Avg. mentions |
|---|---|---|---|---|---|---|
| std-CoT | 98.6 | 0.44 | 0.37 | 0.05 | 16.0 | 2.3 |
| Eklav | 89.4 | 0.76 | 0.85 | 0.66 | 5.2 | 1.4 |

**Table 13.** Placement control vs. Eklav on BRIGHT (twelve-domain averages). For Eklav, nDCG@10 is its Table 3 value and the other metrics come from a separate evaluation of the same checkpoint. Δ% is (Eklav − placement) / placement × 100.

| Metric | Placement control | Eklav | Δ% |
|---|---|---|---|
| nDCG@10 | 34.86 | 34.24 | −1.78 |
| P@5 | 19.69 | 19.73 | +0.20 |
| P@10 | 13.88 | 13.91 | +0.22 |
| R@5 | 31.32 | 30.69 | −2.01 |
| R@10 | 38.13 | 37.61 | −1.36 |

**Table 16.** Test-time reasoning interventions on BRIGHT (average nDCG@10 × 100). The last three rows come from the same evaluation pipeline and are compared with the second row. Δ% is (Eklav − std-CoT) / std-CoT × 100.

| Reasoning at test time | Eklav answers | std-CoT answers | Δ% |
|---|---|---|---|
| Own generated reasoning, Table 3 | 34.24 | 31.51 | +8.66 |
| Own generated reasoning, re-run in the same pipeline | 34.38 | 31.61 | +8.76 |
| Reasoning generated by the other model | 34.51 | 31.73 | +8.76 |
| No reasoning (empty reasoning block) | 34.66 | 32.09 | +8.01 |

**Table 8.** Trace and answer association for Qwen3-8B table reranking over 132k candidate-level observations. Each cell is I(·, target) / H(target).

| Condition | Trace → model's choice Ŷ: Mentions | Recency | Both (F) | Trace → gold Y: Both (F) |
|---|---|---|---|---|
| Base | 0.313 | 0.311 | 0.373 | 0.140 |
| Naive-SFT | 0.278 | 0.163 | 0.317 | 0.097 |
| Eklav | 0.214 | 0.167 | 0.264 | 0.100 |
| std-CoT | 0.111 | 0.101 | 0.144 | 0.049 |

### Table reranking

**Table 4.** Table reranking results (nDCG@10, scaled to 0–100) on in-domain and out-of-domain (OOD) benchmarks, Qwen3-8B. Each table is counted once in a ranking. Unp. is the percentage of queries without a parseable ranking. The original scoring is in Table 20.

| | Benchmark | Base | Naive-SFT | std-CoT | Eklav | Δ | Unp. std-CoT | Unp. Eklav |
|---|---|---|---|---|---|---|---|---|
| In-domain | SQA | 69.51 | 71.41 | 72.05 | **73.81** | +1.76 | 0.0 | 0.0 |
| In-domain | TAT-QA | 50.45 | 49.59 | 52.03 | **54.59** | +2.56 | 6.4 | 0.0 |
| In-domain | TabFact | 59.89 | 62.16 | 66.55 | **68.86** | +2.31 | 3.9 | 0.3 |
| In-domain | NQ-Tables | 71.97 | 67.78 | **73.29** | 71.60 | −1.69 | 2.8 | 2.3 |
| OOD | AITQA | 71.89 | 61.25 | 72.27 | **72.57** | +0.30 | 2.3 | 2.5 |
| OOD | FeTaQA | 89.63 | 91.42 | 88.06 | **91.95** | +3.89 | 8.3 | 0.0 |
| OOD | OTT-QA (small) | 81.27 | 88.25 | 83.20 | **90.27** | +7.07 | 14.5 | 0.1 |
| OOD | OpenWikiTables | 88.68 | 91.98 | 90.29 | **93.78** | +3.49 | 8.6 | 0.1 |

**Table 5.** Truncation-budget ablation (in-domain, nDCG@10). All rows use the original scoring of Table 20. The 16,384-token row is available only under that scoring.

| Condition | SQA | TAT-QA | TabFact | NQ-Tables |
|---|---|---|---|---|
| std-CoT (8,192 tokens) | 72.05 | 52.03 | 66.61 | 74.73 |
| std-CoT (extended, 16,384 tokens) | **75.00** | 53.50 | 65.90 | **77.30** |
| Eklav | 73.80 | **54.60** | **68.90** | 72.20 |
| Δ (Eklav − extended) | −1.20 | +1.10 | +3.00 | −5.10 |

**Table 14.** Out-of-domain tables on jointly valid queries (nDCG@10 × 100), with paired bootstrap 95% intervals. Differences are Eklav − std-CoT. "All queries" is the Table 4 difference. Both methods fail on 1 OpenWikiTables query and 6 AITQA queries.

| Benchmark | Valid for both | std-CoT | Eklav | Difference [95% CI] | Only std-CoT failed | Only Eklav failed | All queries |
|---|---|---|---|---|---|---|---|
| FeTaQA | 1,837 of 2,003 | 93.96 | 93.88 | −0.08 [−0.62, +0.46] | 166 | 0 | +3.89 |
| OTT-QA (small) | 1,890 of 2,214 | 93.89 | 92.20 | −1.69 [−2.41, −0.97] | 322 | 2 | +7.07 |
| OpenWikiTables | 6,032 of 6,602 | 96.61 | 94.53 | −2.08 [−2.49, −1.66] | 565 | 4 | +3.49 |
| AITQA | 496 of 515 | 73.85 | 74.52 | +0.67 [−1.01, +2.37] | 6 | 7 | +0.30 |

**Table 15.** Out-of-domain tables with a 16,384-token budget (nDCG@10 × 100). The Table 4 columns are the standard-budget values. The 16,384-token columns are additional evaluations of the table checkpoints under the same settings for both methods. Δ% is (Eklav − std-CoT) / std-CoT × 100 at 16,384 tokens.

| Benchmark | Table 4 std-CoT | Table 4 Eklav | 16,384 std-CoT | 16,384 Eklav | Δ% | Parse failures (std-CoT / Eklav) |
|---|---|---|---|---|---|---|
| FeTaQA | 88.06 | 91.95 | 92.60 | 92.49 | −0.12 | 0.1% / 0.0% |
| OTT-QA (small) | 83.20 | 90.27 | 91.00 | 90.99 | −0.01 | 0.4% / 0.0% |
| OpenWikiTables | 90.29 | 93.78 | 95.11 | 94.68 | −0.45 | 0.3% / 0.1% |

**Table 17.** Table reranking with and without the student's own reasoning (nDCG@10 × 100), for the table checkpoints behind the in-domain rows of Table 4. "With reasoning" is the Table 4 output under the original scoring (Table 20). "Without reasoning" runs the same checkpoints with an empty reasoning block. Δ% is (with − without) / without × 100.

| Benchmark | Eklav with | Eklav without | std-CoT with | std-CoT without | Δ% Eklav | Δ% std-CoT |
|---|---|---|---|---|---|---|
| SQA | 73.81 | 70.26 | 72.05 | 67.16 | +5.05 | +7.28 |
| TAT-QA | 54.59 | 51.81 | 52.03 | 50.52 | +5.37 | +2.99 |
| TabFact | 68.90 | 64.04 | 66.61 | 64.74 | +7.59 | +2.89 |

**Table 19.** BRIGHT per domain: answer-only training, placement control and Eklav (nDCG@10 × 100). Pony, LeetCode, AoPS and the two TheoremQA splits are the coding and math domains. The other seven are StackExchange domains. Δ% is (Eklav − column) / column × 100.

| Domain | Naive-SFT | Placement | Eklav | Δ% vs Naive-SFT | Δ% vs placement |
|---|---|---|---|---|---|
| Biology | 53.06 | 50.32 | 50.00 | −5.77 | −0.64 |
| Earth Science | 56.26 | 51.91 | 49.25 | −12.46 | −5.12 |
| Economics | 31.18 | 30.70 | 30.88 | −0.96 | +0.59 |
| Psychology | 41.77 | 43.07 | 42.42 | +1.56 | −1.51 |
| Robotics | 26.76 | 26.24 | 27.87 | +4.15 | +6.21 |
| StackOverflow | 34.56 | 33.71 | 32.41 | −6.22 | −3.86 |
| Sustainable Living | 37.18 | 37.74 | 35.59 | −4.28 | −5.70 |
| Pony | 27.96 | 35.21 | 37.60 | +34.48 | +6.79 |
| LeetCode | 23.55 | 28.18 | 25.70 | +9.13 | −8.80 |
| AoPS | 8.55 | 9.49 | 9.70 | +13.45 | +2.21 |
| TheoremQA-Theorems | 36.92 | 43.34 | 40.95 | +10.92 | −5.51 |
| TheoremQA-Questions | 22.87 | 28.42 | 28.46 | +24.44 | +0.14 |
| **Average** | 33.39 | 34.86 | **34.24** | +2.55 | −1.78 |

**Table 20.** Table reranking with and without counting repeated tables (nDCG@10 × 100). "orig." is the original scoring, which counts a relevant table every time the model lists it. "dedup." counts each table once at its first position. Table 4 gives the dedup. values. FeTaQA, OTT-QA and OpenWikiTables already count each table once, so both columns coincide there. Δ is Eklav − std-CoT.

| Benchmark | Base orig. | Base dedup. | Naive-SFT orig. | Naive-SFT dedup. | std-CoT orig. | std-CoT dedup. | Eklav orig. | Eklav dedup. | Δ orig. | Δ dedup. |
|---|---|---|---|---|---|---|---|---|---|---|
| SQA | 69.51 | 69.51 | 71.41 | 71.41 | 72.05 | 72.05 | 73.81 | 73.81 | +1.76 | +1.76 |
| TAT-QA | 50.51 | 50.45 | 49.59 | 49.59 | 52.03 | 52.03 | 54.59 | 54.59 | +2.56 | +2.56 |
| TabFact | 60.03 | 59.89 | 62.20 | 62.16 | 66.61 | 66.55 | 68.90 | 68.86 | +2.29 | +2.31 |
| NQ-Tables | 72.10 | 71.97 | 68.88 | 67.78 | 74.73 | 73.29 | 72.20 | 71.60 | −2.53 | −1.69 |
| AITQA | 77.04 | 71.89 | 68.23 | 61.25 | 88.25 | 72.27 | 85.99 | 72.57 | −2.26 | +0.30 |
| FeTaQA | 89.63 | 89.63 | 91.42 | 91.42 | 88.06 | 88.06 | 91.95 | 91.95 | +3.89 | +3.89 |
| OTT-QA (small) | 81.27 | 81.27 | 88.25 | 88.25 | 83.20 | 83.20 | 90.27 | 90.27 | +7.07 | +7.07 |
| OpenWikiTables | 88.68 | 88.68 | 91.98 | 91.98 | 90.29 | 90.29 | 93.78 | 93.78 | +3.49 | +3.49 |

**Table 18.** Math reasoning: a negative result. Pass@1 (%), Eklav / std-CoT, final checkpoint (Eklav: best checkpoint in five cells without a final one). n/a: no paired comparison.

| Benchmark | Qwen3-0.6B | Qwen3-4B | Qwen3-8B | Qwen3-14B | GLM-Z1-9B | Phi-4-mini |
|---|---|---|---|---|---|---|
| GSM8K | 71.2 / 76.6 | 94.1 / 94.2 | 95.5 / 95.1 | 93.3 / 96.1 | 96.0 / 95.5 | 87.9 / 90.8 |
| MATH-500 | 58.0 / 69.4 | 91.0 / 94.0 | 85.8 / 94.6 | 91.4 / 96.0 | 94.6 / 95.8 | 80.6 / 86.0 |
| GPQA Diamond | 27.3 / 28.8 | 48.5 / 51.5 | 51.5 / 53.0 | 56.6 / 58.6 | 53.0 / 55.1 | 47.5 / 46.0 |
| AIME 2024 | n/a | 42.9 / 64.3 | 21.4 / 64.3 | n/a | 78.6 / 71.4 | 28.6 / 14.3 |
| AIME 2025 | 3.3 / 13.3 | 40.0 / 50.0 | 13.3 / 43.3 | 50.0 / 43.3 | 43.3 / 60.0 | 16.7 / 30.0 |
| MMLU | n/a | 77.4 / 78.5 | n/a | n/a | n/a | n/a |

**Table 9–12** (published baselines, per-domain breakdowns and consolidated costs) are in the paper's appendix.

## Reproducing the results

Install and inspect the released checkpoints:

```bash
pip install -e ".[train,eval]"
eklav models                                                        # list the released checkpoints
eklav download --task passage_reranking --method eklav --size 8b    # fetch one
```

Evaluate a released checkpoint on BRIGHT:

```bash
eklav eval --task passage_reranking --benchmark bright --method eklav --size 8b
```

Train a passage checkpoint from the Rank1 corpus (`--method std-sft` is the paper's std-CoT, `--method naive-sft` is Naive-SFT, `--method mask-only` is Mask-only):

```bash
eklav train --task passage_reranking --method eklav --base_model Qwen/Qwen3-8B \
    --raw_path rank1_training_data.arrow --output_dir runs/eklav
```

Check the reported values against the released per-run outputs (CPU only):

```bash
python results/verify_paper.py       # Tables 2 and 3 (BRIGHT), 4 (SQA, TAT-QA), 6 cost, 18 (math)
python results/verify_additional.py  # Tables 13–17, 21–25
```

## Repository layout

```
eklav/             package: training data builders, LoRA training, evaluation, model registry
results/
  paper/           per-query outputs of the main runs (BRIGHT, table reranking, math)
  additional/      per-query outputs of the controls, budget, second-teacher, 32B and BEIR runs
  summaries/       per-run summaries of the controls and additional experiments
  verify_paper.py  recomputes the main reported values
  verify_additional.py  recomputes the additional reported values
```

Per-query files keep scores, labels, identifiers and lengths. Query, passage and generated texts are replaced by word counts; the texts come from the public benchmarks.

## Data

- Passage training: the public Rank1 training corpus, `jhu-clsp/rank1-training-data`.
- Table training: 15,674 DeepSeek-R1 traces, evaluated on AITQA, FeTaQA, OTT-QA and OpenWikiTables (out of domain) and SQA, TAT-QA, TabFact and NQ-Tables (in domain).

## Citation

```bibtex
@misc{singh2026eklav,
  title         = {EKLAV: Elicited Key CoT Learning via Answer-Only Supervision},
  author        = {Bhandari, Kushal Raj and Dan, Soham and Gupta, Vivek and Kumar, Anoop and Singh, Adarsh and Singh, Aman},
  year          = {2026},
  eprint        = {2607.25182},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2607.25182}
}
```
