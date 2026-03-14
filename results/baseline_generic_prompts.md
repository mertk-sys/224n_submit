# MoSA Baseline Results — Generic System Prompts + Software Heuristics

**Date:** 2025-03-13
**Model:** meta-llama/Llama-3.2-3B-Instruct (4-bit QLoRA)
**N_samples:** 3 (MinionS voting)
**Configuration:** DeepSeek MoSA (DeepSeek V3 orchestrator + synthesizer, SLM specialists)

---

## Full Results Comparison

| System | FinanceBench | LongHealth | QASPER (F1) | Macro Avg |
|--------|-------------|-----------|------------|-----------|
| **Baselines** | | | | |
| Single SLM (Llama-3.2-3B, ours) | 36.0% | 42.0% | 21.9% | 33.3% |
| Kimi K2.5 frontier (ours) | 79.3% | 84.8% | 29.7% | 64.6% |
| **MinionS Paper (Llama-3.2-3B + GPT-4o)** | | | | |
| Local Only (Llama-3.2-3B) | 13.0% | 34.5% | 16.4% | 21.3% |
| Remote Only (GPT-4o) | 82.6% | 74.8% | 59.8% | 72.4% |
| Minion (chat protocol) | 69.8% | 48.2% | 37.2% | 51.8% |
| MinionS (decompose protocol) | 72.6% | 70.3% | 55.8% | 66.2% |
| **MoSA (ours, generic prompts)** | | | | |
| MoSA DeepSeek (DS orch+synth) | 58.0% | 67.0% | 29.5% | 51.5% |
| DeepSeek Traces (synth scored) | 81.4% | 88.8% | 37.0% | 69.1% |

---

## Detailed Metrics (MoSA runs)

### FinanceBench (n=50)

| Metric | DeepSeek MoSA |
|--------|---------------|
| Accuracy | 58.0% |
| Avg time/query | 70.0s |
| Avg input tokens | 18,015 |
| Avg output tokens | 2,408 |
| Cost/query | $0.059 |
| Total cost | $2.97 |
| Samples generated | 157 |
| Abstention rate | 1.1% |

### LongHealth (n=100)

| Metric | DeepSeek MoSA |
|--------|---------------|
| Accuracy | 67.0% |
| Avg time/query | 62.7s |
| Avg input tokens | 58,589 |
| Avg output tokens | 1,497 |
| Cost/query | $0.053 |
| Total cost | $5.31 |
| Samples generated | 127 |
| Abstention rate | 3.3% |

### QASPER (n=100)

| Metric | DeepSeek MoSA |
|--------|---------------|
| Answer F1 | 29.5% |
| Avg time/query | 45.6s |
| Avg input tokens | 25,500 |
| Avg output tokens | 986 |
| Cost/query | $0.039 |
| Total cost | $3.86 |
| Samples generated | 114 |
| Abstention rate | 5.0% |

---

## DeepSeek Trace Stats (training data)

| Agent | FinanceBench | LongHealth | QASPER | Total |
|-------|-------------|-----------|--------|-------|
| Orchestrator | 89 | 228 | 1,007 | 1,324 |
| Extractor | 248 | 490 | 2,754 | 3,492 |
| Reasoner | 37 | 208 | 385 | 630 |
| Calculator | 68 | 8 | 60 | 136 |
| Synthesizer | 86 | 225 | 958 | 1,269 |

---

## Key Observations

1. **DeepSeek traces beat Kimi frontier** on FinanceBench (81.4% vs 79.3%) and LongHealth (88.8% vs 84.8%)
2. **MoSA DeepSeek ~ Minion protocol** in macro avg (51.5% vs 51.8%) but uses cheaper DeepSeek V3
3. **QASPER is our weakest benchmark** — MinionS gets 55.8% F1 vs our 29.5%
4. **Calculator traces are sparse** — only 136 total, may be undertrained
5. **Total compute cost:** DeepSeek $12.14

---

## Prompt Characteristics (Generic)
- Single shared extractor/reasoner/synthesizer system prompt across all benchmarks
- Software heuristics: MinionS voting (n=3), JSON repair, confidence thresholding
- No benchmark-specific instructions or few-shot examples

## MinionS Paper Reference
- Paper: Narayan et al., "Minions: Cost-efficient Collaboration Between On-device and Cloud Language Models" (Feb 2025)
- Their setup: Llama-3.2-3B (local) + GPT-4o (remote), same 3 benchmarks
- Key result: MinionS recovers 93.4% of GPT-4o performance at 16.6% of cost with 3B local model
