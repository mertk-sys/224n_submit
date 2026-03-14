# MoSA — Full Results Comparison Across All Systems

**Last updated:** 2026-03-14

***

## Master Results Table

| System                                               | FinanceBench | LongHealth | QASPER (F1) | Macro Avg |
| ---------------------------------------------------- | ------------ | ---------- | ----------- | --------- |
| **External Baselines**                               | <br />       | <br />     | <br />      | <br />    |
| Single SLM (Llama-3.2-3B, 128K ctx, ours)            | 46.0%        | 81.0%      | 35.2%       | 54.1%     |
| DeepSeek V3 frontier (ours)                          | 88.0%        | 91.0%      | 51.9%       | 77.0%     |
| **MinionS Paper (Llama-3.2-3B + GPT-4o)**            | <br />       | <br />     | <br />      | <br />    |
| Local Only (Llama-3.2-3B)                            | 13.0%        | 34.5%      | 16.4%       | 21.3%     |
| Remote Only (GPT-4o)                                 | 82.6%        | 74.8%      | 59.8%       | 72.4%     |
| Minion (chat protocol)                               | 69.8%        | 48.2%      | 37.2%       | 51.8%     |
| MinionS (decompose protocol)                         | 72.6%        | 70.3%      | 55.8%       | 66.2%     |
| **MoSA — Generic Prompts**                           | <br />       | <br />     | <br />      | <br />    |
| MoSA DeepSeek (DS orch+synth)                        | 58.0%        | 67.0%      | 29.5%       | 51.5%     |
| **MoSA — Benchmark-Specific Prompts**                | <br />       | <br />     | <br />      | <br />    |
| MoSA DeepSeek (DS orch+synth)                        | **58.0%**    | **61.0%**  | **38.8%**   | **52.6%** |
| MoSA SLM (pure 3B)                                   | 28.0%        | 57.0%      | 19.5%       | 34.8%     |
| **MoSA — QLoRA Fine-Tuned (v1 default hyperparams)** | <br />       | <br />     | <br />      | <br />    |
| MoSA QLoRA Hybrid (DS orch+synth, QLoRA specialists) | 60.0%        | **74.0%**  | **51.2%**   | **61.7%** |
| MoSA QLoRA SLM (all QLoRA)                           | 32.0%        | **61.0%**  | 24.8%       | 39.3%     |
| **MoSA — QLoRA Fine-Tuned (optimal hyperparams)**    | <br />       | <br />     | <br />      | <br />    |
| MoSA QLoRA Hybrid (optimal, DS orch+synth)           | **60.0%**    | 56.0%      | —           | —         |
| MoSA QLoRA SLM (optimal, all QLoRA)                  | **38.0%**    | —          | 24.2%       | —         |
| **DeepSeek Training Traces**                         | <br />       | <br />     | <br />      | <br />    |
| Traces (synth scored)                                | 81.4%        | 88.8%      | 37.0%       | 69.1%     |

<br />

***

## What Changed: Generic vs Benchmark-Specific Prompts

| Benchmark    | Generic → Specific (DeepSeek) | Change    |
| ------------ | ----------------------------- | --------- |
| FinanceBench | 58.0% → 58.0%                 | unchanged |
| LongHealth   | 67.0% → **61.0%**             | **-6.0**  |
| QASPER       | 29.5% → **38.8%**             | **+9.3**  |
| Macro Avg    | 51.5% → 52.6%                 | +1.1      |

**Net effect:** QASPER improved significantly (+9.3), LongHealth regressed (-6.0), FinanceBench flat. Overall DeepSeek macro avg up slightly (+1.1).

***

## Analysis by Benchmark

### FinanceBench (n=50, Accuracy)

| System                             | Score     |
| ---------------------------------- | --------- |
| DeepSeek V3 frontier               | 88.0%     |
| GPT-4o remote only                 | 82.6%     |
| DeepSeek Traces                    | 81.4%     |
| MinionS paper (3B + GPT-4o)        | 72.6%     |
| **MoSA QLoRA Hybrid**              | **60.0%** |
| MoSA DeepSeek (specific, no QLoRA) | 58.0%     |
| **Single SLM baseline (128K ctx)** | **46.0%** |
| **MoSA QLoRA SLM (optimal)**       | **38.0%** |
| MoSA QLoRA SLM (v1 default)        | 32.0%     |
| MoSA SLM (pure 3B, no QLoRA)       | 28.0%     |
| MinionS local-only (3B)            | 13.0%     |

**Commentary:** The Single SLM with full 128K context scores 46.0% — up from the prior 38.0% truncated run (+8pp). The SLM handles extraction well (54.3%) but struggles with calculation questions (26.7%), mirroring MoSA's calculator weakness. QLoRA fine-tuning provides a modest lift over MoSA DeepSeek: Hybrid +2pp (58→60%), SLM +4pp (28→32%). But the net gains mask large churn — 8 questions fixed and 7 broken for Hybrid, 6 fixed and 4 broken for SLM. The calculator is the weakest QLoRA agent, introducing arithmetic hallucinations (e.g., 19815-13997="5598", 4200-3800="700"). Notably, the Single SLM (46%) now beats all MoSA SLM configs (28–38%), suggesting the multi-agent decomposition hurts more than it helps when the synthesizer is also a 3B model.

**Example — QLoRA Hybrid FIXED:** Q: "Which region had the worst topline performance for MGM during FY2022?"

* Pre-QLoRA predicted "Las Vegas Strip Resorts" (wrong, only 1 sub-question). QLoRA orchestrator decomposed into 6 extraction + 3 calculator sub-questions, correctly identifying "MGM China".

**Example — QLoRA Hybrid BROKE:** Q: "What is Lockheed Martin's FY2021 net working capital?"

* Pre-QLoRA correctly predicted "5818". QLoRA calculator returned "5598" — it truncated the second operand (19815 - 1399... = 5598 instead of 19815 - 13997 = 5818). Calculator arithmetic hallucination.

**Example — QLoRA SLM FIXED:** Q: "What percent of Ulta Beauty's total spend on stock repurchases for FY2023 occurred in Q4?"

* Pre-QLoRA predicted "22.9" (no decomposition). QLoRA orchestrator decomposed into extract total, extract Q4, calculate percentage → correctly got "36.4%" (gold: 36%).

**Example — Single SLM CORRECT (direct extraction):** Q: "Has Microsoft increased its debt on balance sheet between FY2023 and FY2022?"

* Single SLM with full document correctly answered "No, decreased from $47,032M to $41,990M." Direct access to the full balance sheet eliminates the need for multi-agent decomposition on extraction questions.

**Example — Single SLM WRONG (arithmetic):** Q: "What is Lockheed Martin's 2-year revenue CAGR from FY2020 to FY2022?"

* SLM correctly extracted revenues ($65,398M, $67,044M) but botched the CAGR calculation — used wrong FY2022 revenue ($55,466M instead of correct value) and failed to complete the formula. Gold: 0.4%. Calculation questions remain the core weakness without agent decomposition.

### LongHealth (n=100, Accuracy)

| System                          | Score     |
| ------------------------------- | --------- |
| DeepSeek V3 frontier            | 91.0%     |
| DeepSeek Traces                 | 88.8%     |
| **Single SLM baseline (128K)** | **81.0%** |
| GPT-4o remote only              | 74.8%     |
| **MoSA QLoRA Hybrid**           | **74.0%** |
| MinionS paper (3B + GPT-4o)     | 70.3%     |
| MoSA DeepSeek (generic)         | **67.0%** |
| MoSA DeepSeek (specific)        | **61.0%** |
| **MoSA QLoRA SLM**              | **61.0%** |
| MoSA SLM (pure 3B)              | 57.0%     |
| **MoSA QLoRA Hybrid (opt)**     | **56.0%** |
| MinionS local-only (3B)         | 34.5%     |

**Commentary:** The Single SLM with full 128K context is the headline result: **81.0% accuracy**, surpassing MoSA QLoRA Hybrid (74.0%), GPT-4o (74.8%), and MinionS (70.3%). Per-patient: p16=90%, p17=80%, p18=75%, p19=75%, p20=85%. LongHealth's medical records fit within 128K context, and the 3B model with the complete document performs better than multi-agent decomposition — the decomposition pipeline loses information that a single end-to-end pass retains. QLoRA Hybrid jumps to 74.0% (+13pp over specific prompts), matching GPT-4o remote-only, but is 7pp below the raw SLM. The gain comes from better extraction quality, not routing changes — 18 questions fixed, only 5 broken (3.6:1 ratio). LongHealth without QLoRA REGRESSED with specific prompts (67% → 61%); QLoRA reverses this entirely but still can't match the simple full-context baseline.

**Example — QLoRA Hybrid FIXED:** Q: "What was Mr. Romero's LVEF in myocardial perfusion scintigraphy in September 2022?"

* Pre-QLoRA extracted 28% (rest LVEF, wrong measurement). QLoRA correctly disambiguated stress vs rest → "53%" (gold: 53%).

**Example — QLoRA Hybrid FIXED:** Q: "What abnormality was noted in Mr. Nilsson's ECG on 11/20/2021?"

* Pre-QLoRA pulled from the 2008 ECG → "Atrial fibrillation" (wrong date). QLoRA date-matched correctly → "Intraventricular conduction disorder" (gold).

**Example — QLoRA Hybrid BROKE:** Q: "What was Mr. Romero's reported blood pressure on 09/29/2023?"

* Pre-QLoRA correctly defaulted to "Not specified" (gold). QLoRA extractor hallucinated "120/70 mmHg" with conf=1.0 — fabricated a value instead of admitting absence.

**Example — Single SLM CORRECT (full context advantage):** Q: "What was the cause of Mr. Chapman's admission on 04/03/2017?"

* SLM with full medical record correctly identified answer (gold: "Motocross accident"). No multi-agent decomposition needed — the 3B model with complete context directly locates the relevant admission note.

**Example — Single SLM WRONG (multiple-choice confusion):** Q: "What was identified in Mr. Chapman's blood cultures during his stay from 04/03/2017 to 05/01/2017?"

* SLM predicted option "B" (wrong letter) instead of "Staphylococcus capitis" (gold). Despite having full context, the model occasionally selects wrong MC options — 19/100 errors across all patients.

### QASPER (n=100, Answer F1)

| System                          | Score     |
| ------------------------------- | --------- |
| GPT-4o remote only              | 59.8%     |
| MinionS paper (3B + GPT-4o)     | 55.8%     |
| DeepSeek V3 frontier            | 51.9%     |
| **MoSA QLoRA Hybrid**           | **51.2%** |
| **MoSA DeepSeek (specific)**    | **38.8%** |
| DeepSeek Traces                 | 37.0%     |
| **Single SLM baseline (128K)** | **35.2%** |
| MoSA DeepSeek (generic)         | 29.5%     |
| **MoSA QLoRA SLM (v1)**         | **24.8%** |
| **MoSA QLoRA SLM (optimal)**    | **24.2%** |
| MoSA SLM (pure 3B)              | 19.5%     |
| MinionS local-only (3B)         | 16.4%     |

**Commentary:** The Single SLM with full context scores 35.2% F1, beating MoSA DeepSeek generic (29.5%) and all MoSA SLM configs (19.5–24.8%). However, the SLM over-abstains: 24/100 predictions are "Unanswerable" — 8 are correctly unanswerable, but 16 have actual answers in the paper (e.g., "What are the topics pulled from Reddit?" → gold lists politics, business, science). The SLM defaults to "Unanswerable" when the answer requires synthesizing across sections, a weakness multi-agent decomposition can address. QLoRA Hybrid remains the standout — 51.2% F1 nearly matches DeepSeek V3 frontier (51.9%), recovering 98.6% of frontier performance. This is MoSA's highest recovery on any benchmark, and the largest absolute QLoRA gain (+12.4 F1).

**Example — DeepSeek CORRECT:** Q: "What is the source of the news sentences?"

* MoSA predicted "ilur.am", gold matches — 1 sub-question, conf=1.0. Simple factual extraction from paper.

**Example — DeepSeek WRONG:** Q: "Which multilingual approaches do they compare with?"

* MoSA predicted "Cross-lingual pre-training based transfer approach, cross-lingual language model..." (descriptive text), gold "BIBREF19, BIBREF20" (citation references). The SLM extracts descriptive content while the gold expects citation keys — a format mismatch that hurts F1.

**Example — SLM WRONG:** Q: "Which multilingual approaches do they compare with?"

* MoSA predicted "Europarl and MultiUN" — completely wrong; these are datasets, not approaches. SLM confused entity types.

**Example — Single SLM CORRECT (direct extraction):** Q: "What is the source of the news sentences?"

* SLM correctly predicted "ilur.am" (F1=1.0). Simple factual extraction from a single paper location — full context enables direct lookup.

**Example — Single SLM WRONG (false abstention):** Q: "What are the topics pulled from Reddit?"

* SLM predicted "Unanswerable" (F1=0.0). Gold: "politics, business, science, and AskReddit." The answer is in the paper but spread across the training data description — SLM fails to synthesize scattered information and defaults to abstention. 16 of 24 "Unanswerable" predictions are false abstentions.

***

## Performance Recovery Analysis

Performance recovery = System accuracy / Frontier accuracy

| Benchmark     | Frontier (DeepSeek V3) | Best MoSA                | MoSA Recovery | Single SLM (128K) | SLM Recovery |
| ------------- | ---------------------- | ------------------------ | ------------- | ------------------ | ------------ |
| FinanceBench  | 88.0%                  | 60.0% (QLoRA Hybrid)     | 68.2%         | 46.0%              | 52.3%        |
| LongHealth    | 91.0%                  | 74.0% (QLoRA Hybrid)     | 81.3%         | **81.0%**          | **89.0%**    |
| QASPER        | 51.9%                  | **51.2% (QLoRA Hybrid)** | **98.6%**     | 35.2%              | 67.8%        |
| **Macro Avg** | **77.0%**              | **61.7%**                | **82.7%**     | **54.1%**          | **69.7%**    |

MoSA recovers 82.7% of frontier on average. However, the Single SLM with full 128K context is a surprisingly strong baseline — recovering 69.7% of frontier on its own, and **89.0% on LongHealth** (surpassing MoSA's 81.3%). This highlights that much of the "gain" from MoSA decomposition on LongHealth is actually recovering information lost by chunking documents rather than adding analytical capability. On FinanceBench and QASPER, MoSA still provides clear value over the SLM baseline (68.2% vs 52.3%, 98.6% vs 67.8%). Compare to MinionS paper: they recover 93.4% of GPT-4o with 3B local.

***

## Detailed Metrics — Benchmark-Specific Prompts

### FinanceBench (n=50)

| Metric            | DeepSeek MoSA | SLM MoSA |
| ----------------- | ------------- | -------- |
| Accuracy          | 58.0%         | 28.0%    |
| Avg time/query    | 70.0s         | 66.4s    |
| Avg input tokens  | 18,015        | 13,554   |
| Avg output tokens | 2,408         | 2,185    |
| Cost/query        | \$0.059       | \$0.056  |
| Total cost        | \$2.97        | \$2.81   |
| Samples generated | 157           | 108      |
| Abstention rate   | 1.1%          | 2.0%     |

### LongHealth (n=100)

| Metric            | DeepSeek MoSA | SLM MoSA |
| ----------------- | ------------- | -------- |
| Accuracy          | 61.0%         | 57.0%    |
| Avg time/query    | 102.3s        | 85.9s    |
| Avg input tokens  | 108,427       | 85,381   |
| Avg output tokens | 2,888         | 2,436    |
| Cost/query        | \$0.087       | \$0.073  |
| Total cost        | \$8.67        | \$7.28   |
| Samples generated | 270           | 195      |
| Abstention rate   | 1.8%          | 3.7%     |

### QASPER (n=100)

| Metric            | DeepSeek MoSA | SLM MoSA |
| ----------------- | ------------- | -------- |
| Answer F1         | 38.8%         | 19.5%    |
| Avg time/query    | 80.1s         | 32.3s    |
| Avg input tokens  | 56,550        | 25,214   |
| Avg output tokens | 2,637         | 935      |
| Cost/query        | \$0.068       | \$0.027  |
| Total cost        | \$6.78        | \$2.73   |
| Samples generated | 309           | 114      |
| Abstention rate   | 1.4%          | 1.0%     |

***

## QLoRA Fine-Tuning Analysis

**Training config (v1 default):** lora\_r=16, lora\_alpha=32, lr=2e-4, 3 epochs
**Note:** Each benchmark uses adapters fine-tuned only on that benchmark's training traces (no cross-benchmark transfer).

### FinanceBench QLoRA vs Pre-QLoRA

| Metric            | Hybrid Pre | Hybrid QLoRA   | SLM Pre | SLM QLoRA      |
| ----------------- | ---------- | -------------- | ------- | -------------- |
| Accuracy          | 58.0%      | **60.0%** (+2) | 28.0%   | **32.0%** (+4) |
| Avg time/query    | 70.0s      | 166.6s         | 66.4s   | 111.5s         |
| Avg input tokens  | 18,015     | 18,911         | 13,554  | 14,289         |
| Avg output tokens | 2,408      | 3,096          | 2,185   | 2,565          |
| Cost/query        | \$0.059    | \$0.141        | \$0.056 | \$0.094        |
| Total cost        | \$2.97     | \$7.06         | \$2.81  | \$4.72         |
| Abstention rate   | 1.1%       | 1.5%           | 2.0%    | 3.2%           |

### Key QLoRA Behavioral Changes

**1. Reasoner abstention collapsed:**

* Hybrid: 45% → 5% reasoner abstention. SLM: 67% → 7%.

* Double-edged: helped on legal/reasoning questions (Pepsico legal battles: wrong→correct), but hurt when reasoner confidently overrides correct extractor output (Pepsico AGM vote: correct→wrong).

**2. SLM orchestrator learned multi-step decomposition:**

* Pre-QLoRA: 28/50 questions used extractor-only routing.

* Post-QLoRA: only 20/50 extractor-only; 15 now use calculator+extractor (up from 5).

* This is the primary driver of SLM's +4pp gain on calculation questions (7%→20%).

**3. Confidence calibration degraded (Hybrid):**

* Pre-QLoRA confidence gap (correct vs wrong): 0.157 (usefully calibrated)

* Post-QLoRA confidence gap: 0.070 (overconfident on wrong answers — 0.88 conf on wrong vs 0.95 on correct)

* Confidence is no longer a useful error detection signal in QLoRA Hybrid.

**4. Calculator is the weakest QLoRA agent:**

* 3 of 7 Hybrid regressions trace to calculator arithmetic hallucinations:

  * 19815 - 13997 = "5598" (should be 5818)

  * 4200 - 3800 = "700" (should be 400)

  * 11512 + 2763 = "11512.2763" (concatenation instead of addition)

* Only 136 calculator training traces total — likely undertrained.

**5. Latency and cost increased significantly:**

* Hybrid: 2.4x slower (70s→167s), 2.4x more expensive ($2.97→$7.06)

* SLM: 1.7x slower (66s→112s), 1.7x more expensive ($2.81→$4.72)

* QLoRA models generate longer outputs, leading to more tokens and slower inference.

### Question Type Breakdown (FinanceBench QLoRA)

| Question Type            | N  | Hybrid Pre→QLoRA          | SLM Pre→QLoRA             |
| ------------------------ | -- | ------------------------- | ------------------------- |
| Calculation              | 15 | 46.7% → 46.7% (=)         | 6.7% → **20.0%** (+13.3)  |
| Extraction (numeric)     | 11 | 54.5% → 54.5% (=)         | 18.2% → **27.3%** (+9.1)  |
| Extraction (qualitative) | 9  | 66.7% → 55.6% (-11.1)     | 22.2% → **33.3%** (+11.1) |
| Yes/No                   | 6  | 66.7% → **83.3%** (+16.7) | 50.0% → 33.3% (-16.7)     |
| Reasoning/other          | 5  | 60.0% → **100%** (+40)    | 80.0% → 60.0% (-20)       |

**Pattern:** SLM QLoRA gains are concentrated in calculation and extraction (+9-13pp) — the fine-tuned orchestrator learned to decompose and the calculator learned basic arithmetic. Hybrid QLoRA gains are on yes/no and reasoning (+17-40pp) — the reduced reasoner abstention pays off when paired with a strong synthesizer.

### LongHealth QLoRA vs Pre-QLoRA

| Metric            | Hybrid Pre | Hybrid QLoRA | Delta   | SLM Pre | SLM QLoRA | Delta     |
| ----------------- | ---------- | ------------ | ------- | ------- | --------- | --------- |
| Accuracy          | 61.0%      | **74.0%**    | **+13** | 57.0%   | **61.0%** | **+4**    |
| Avg time/query    | 102.3s     | 144.4s       | +41%    | 85.9s   | 216.0s    | +151%     |
| Avg input tokens  | 108,427    | 108,402      | \~same  | 85,381  | 114,258   | +34%      |
| Avg output tokens | 2,888      | 3,114        | +8%     | 2,436   | 4,835     | +98%      |
| Cost/query        | \$0.087    | \$0.122      | +41%    | \$0.073 | \$0.183   | +151%     |
| Total cost        | \$8.67     | \$12.24      | +41%    | \$7.28  | \$18.30   | +151%     |
| Abstention rate   | 1.8%       | 1.1%         | -0.7pp  | 3.7%    | **14.7%** | **+11pp** |
| Agent calls       | 270        | \~270        | \~same  | 195     | 284       | +46%      |
| Avg SQs/question  | 2.7        | 2.7          | \~same  | 1.9     | 2.37      | +25%      |

#### Hybrid QLoRA (+13pp)

**Churn:** 18 fixed / 5 broken (3.6:1 ratio). Far healthier than FinanceBench's 8/7 (1.1:1).

**Key difference from FinanceBench:** The +13pp gain comes entirely from **better agent answer quality**, not different routing. Routing patterns are nearly identical (72 extractor+reasoner questions in both configs, \~2.7 SQs/question). The QLoRA-tuned extractor is dramatically better at:

* **Date-matching:** pulling from the correct date's ECG/lab report instead of a different year's

* **Value disambiguation:** distinguishing rest vs stress LVEF (28% vs 53%), or cardiac dimensions vs blood pressure

* **Precise extraction:** returning exact numeric values (QRS duration: 122ms) instead of "Not specified"

**Per-patient breakdown (all 5 improved):**

| Patient     | Pre→QLoRA  | Fixed | Broke |
| ----------- | ---------- | ----- | ----- |
| patient\_16 | 14→17 (+3) | 3     | 0     |
| patient\_17 | 14→15 (+1) | 2     | 1     |
| patient\_18 | 9→13 (+4)  | 5     | 1     |
| patient\_19 | 11→14 (+3) | 4     | 1     |
| patient\_20 | 13→15 (+2) | 4     | 2     |

**Confidence calibration improved** (opposite of FinanceBench): gap widened from 0.04 to 0.07 (correct 0.96 vs wrong 0.88). LongHealth's MC format may be more amenable to calibrated confidence.

**Regression pattern:** 3 of 5 broke cases involve temporal comparison or absence detection — QLoRA extractor fabricates values (hallucinated "120/70 mmHg" for a "Not specified" question) or reports "same dosage" when a medication was actually discontinued. The extractor became too confident to admit "not found."

#### SLM QLoRA (+4pp)

**Churn:** 16 fixed / 12 broken (1.3:1 ratio). Much noisier than Hybrid's 3.6:1 — the SLM synthesizer introduces significant churn.

**Routing explosion:** QLoRA SLM generates 46% more agent calls (284 vs 195). Dominant routing shifted from extractor-only (51% pre-QLoRA) to extractor+extractor+reasoner (44% post-QLoRA). The QLoRA orchestrator aggressively decomposes, but the SLM synthesizer can't reliably adjudicate the additional outputs.

**Abstention crisis — the dominant failure mode:** QLoRA extractor abstains 26.7% of the time (47/176 extractor calls). Breakdown: 28 JSON parse failures (extractor output malformed), 19 empty/null answers. The reasoner never abstains. This is 7x worse than pre-QLoRA (3.7%) and 13x worse than QLoRA Hybrid (1.1%).

**"Discharge lab values" template overfitting:** 39% of questions route through a decomposition template that asks about "discharge lab values" — even for questions about ECGs, medications, or radiology. This irrelevant template causes 61.5% abstention rate on those questions (vs 38.5% on non-template questions) and lower accuracy (56.4% vs 63.9%). The QLoRA orchestrator memorized a decomposition pattern from LongHealth training traces and applies it indiscriminately.

**Synthesizer JSON parse failure:** 9 questions where the SLM synthesizer crashes (can't parse agent outputs into valid JSON). All 9 scored wrong. Same failure mode as FinanceBench SLM — the 3B synthesizer lacks robustness for malformed agent outputs.

**Per-patient breakdown:**

| Patient     | Pre→QLoRA  | Fixed | Broke |
| ----------- | ---------- | ----- | ----- |
| patient\_16 | 13→12 (-1) | 2     | 3     |
| patient\_17 | 12→12 (=)  | 3     | 3     |
| patient\_18 | 10→13 (+3) | 4     | 1     |
| patient\_19 | 10→11 (+1) | 3     | 2     |
| patient\_20 | 12→13 (+1) | 4     | 3     |

patient\_16 is the only patient to regress. patient\_18 shows the largest gain (+3), consistent with Hybrid.

**Confidence calibration — best of all configs:** Gap of 0.109 (correct 0.898 vs wrong 0.790). For comparison: QLoRA Hybrid LongHealth gap is 0.07, pre-QLoRA SLM gap is \~0.01. The SLM is actually well-calibrated — it knows when it's uncertain — but the synthesizer can't leverage this signal.

**Synthesizer rescue gap:** 24 questions that QLoRA SLM gets wrong are rescued by QLoRA Hybrid. Only 11 go the other direction (SLM right, Hybrid wrong). The DeepSeek synthesizer rescues 2.2x more questions than the SLM synthesizer loses.

**Example — FIXED (LVEF extraction):** patient\_18\_q0 "What was LVEF in myocardial perfusion scintigraphy?"

* Pre-QLoRA: extractor pulled rest LVEF (28%) from wrong measurement context

* QLoRA: correctly disambiguated stress vs rest → "53%" (gold: 53%)

**Example — FIXED (ECG date-matching):** patient\_19\_q12 "What abnormality was noted in ECG on 11/20/2021?"

* Pre-QLoRA: pulled from 2008 ECG → wrong answer

* QLoRA: date-matched correctly → "Intraventricular conduction disorder" (gold)

**Example — BROKE (over-decomposition):** patient\_16\_q0

* Pre-QLoRA: single extractor call, got correct answer

* QLoRA: decomposed into 3 sub-questions including irrelevant "discharge lab values" template. Extractor abstained on 2/3 sub-questions (JSON parse failure). Synthesizer couldn't recover.

**Example — BROKE (abstention cascade):** patient\_19\_q10

* Pre-QLoRA: single extractor call, correct answer

* QLoRA: extractor abstained (empty response). Reasoner provided a plausible but wrong answer. Synthesizer picked the reasoner output.

#### Why Hybrid gains 3x more than SLM on LongHealth (+13 vs +4)

1. **Abstention amplification:** QLoRA increases extractor abstention 7x in SLM (3.7%→14.7%). Hybrid absorbs this through its DeepSeek synthesizer; SLM cascades the failure.
2. **Template overfitting hurts SLM more:** The "discharge lab values" template only affects routing (orchestrator), which is QLoRA in both configs — but the Hybrid synthesizer can recover from irrelevant decompositions while the SLM synthesizer crashes.
3. **Cost-accuracy tradeoff:** SLM QLoRA costs 2.5x more ($18.30 vs $7.28) for only +4pp, while Hybrid QLoRA costs 1.4x more ($12.24 vs $8.67) for +13pp. The SLM's additional cost comes from 46% more agent calls, most of which are wasted on abstained outputs.
4. **LongHealth is extraction-dominated** — no calculator weakness to drag down results. Both configs benefit from better extractor quality, but only Hybrid can reliably synthesize the improved extractions.

### QASPER QLoRA vs Pre-QLoRA

| Metric            | Hybrid Pre | Hybrid QLoRA | Delta     | SLM Pre | SLM QLoRA | Delta    |
| ----------------- | ---------- | ------------ | --------- | ------- | --------- | -------- |
| Answer F1         | 38.8%      | **51.2%**    | **+12.4** | 19.5%   | **24.8%** | **+5.3** |
| Avg time/query    | 80.1s      | 109.3s       | +36%      | 32.3s   | 74.0s     | +129%    |
| Avg input tokens  | 56,550     | 54,736       | \~same    | 25,214  | 24,595    | \~same   |
| Avg output tokens | 2,637      | 2,824        | +7%       | 935     | 1,073     | +15%     |
| Cost/query        | \$0.068    | \$0.093      | +37%      | \$0.027 | \$0.063   | +133%    |
| Total cost        | \$6.78     | \$9.26       | +37%      | \$2.73  | \$6.27    | +130%    |
| Abstention rate   | 1.4%       | 1.2%         | \~same    | 1.0%    | 2.5%      | +1.5pp   |
| Samples generated | 309        | 299          | \~same    | 114     | 113       | \~same   |
| Avg SQs/question  | 3.09       | 2.99         | \~same    | 1.14    | 1.13      | \~same   |

#### Hybrid QLoRA (+12.4 F1)

**The headline result:** QLoRA Hybrid QASPER (51.2%) nearly matches DeepSeek V3 frontier (51.9%) — 98.6% recovery. This is MoSA's best recovery on any benchmark by far, and the largest absolute QLoRA gain (+12.4 F1).

**Routing unchanged:** Unlike LongHealth and FinanceBench where QLoRA altered routing patterns, QASPER routing is nearly identical (~3 SQs/question, same agent mix). The gain comes purely from **better answer quality** within the same decomposition structure.

**Cost-accuracy tradeoff is favorable:** +12.4 F1 for only 37% more cost ($9.26 vs $6.78). This is the best return on QLoRA investment across all benchmark-config pairs.

**Why QASPER benefits most from QLoRA Hybrid:**

1. QASPER measures Answer F1 (partial credit), not exact match — improved extraction precision translates directly to higher scores
2. QASPER questions are academic paper extraction — the extractor's improved precision on structured documents transfers well to scientific papers
3. The DeepSeek synthesizer can merge partially-correct agent outputs into coherent answers — partial credit rewards this

#### SLM QLoRA (+5.3 F1)

**Modest gain, high relative cost:** +5.3 F1 for 2.3x cost ($6.27 vs $2.73). The SLM barely decomposes QASPER questions (avg 1.1 SQs/question in both configs) — mostly single extractor calls. QLoRA improves the extractor's answer quality but the SLM synthesizer can't add value on top.

**Abstention still low:** Unlike LongHealth's 14.7% abstention crisis, QASPER SLM abstention is only 2.5%. The shorter academic paper contexts (25K tokens) are easier for the extractor to parse than LongHealth's long medical records (114K tokens).

### Optimal Hyperparameters vs v1 Default

**Hyperparameter changes:** lora\_r: 16→8, alpha: 32→16, dropout: 0.05→0.1, epochs: 3→4, batch: 32→16. Half the LoRA parameters, double the regularization, one more epoch. All agents achieved lower final train loss.

#### FinanceBench (SLM only — Hybrid unchanged at 60%)

| Metric           | v1 Hybrid | Opt Hybrid | v1 SLM  | Opt SLM        |
| ---------------- | --------- | ---------- | ------- | -------------- |
| Accuracy         | 60.0%     | 60.0% (=)  | 32.0%   | **38.0%** (+6) |
| Avg time/query   | 166.6s    | 113.3s     | 111.5s  | 128.0s         |
| Cost/query       | \$0.141   | \$0.096    | \$0.094 | \$0.108        |
| Total cost       | \$7.06    | \$4.80     | \$4.72  | \$5.42         |
| Abstention rate  | 1.5%      | 3.4%       | 3.2%    | 0.7%           |
| Avg SQs/question | 4.12      | 3.84       | 2.64    | 3.16           |

**Hybrid:** Same 60% accuracy (6 fixed / 6 broken), but 32% cheaper ($4.80 vs $7.06) and 32% faster (113s vs 167s). Fixes qualitative errors but introduces new calculation errors.

**SLM:** +6pp gain (10 fixed / 7 broken). Three mechanisms: (1) synthesizer JSON parse failures fixed (raw-number fallback eliminated), (2) optimal orchestrator learned when to simplify over-decomposed questions, (3) optimal orchestrator learned when to add reasoning steps to extraction-only questions.

**Example — Optimal SLM FIXED (simplified routing):** Q: "What drove the reduction in SG\&A expense?"

* v1 decomposed into 3 SQs; reasoner hallucinated wrong factors ("leverage of fixed costs, favorable channel mix shifts"). Optimal sent 1 SQ to extractor → got "Lower marketing expenses and leverage of incentive compensation due to higher sales" directly.

**Example — Optimal SLM FIXED (added reasoning):** Q: "Has Pepsico reported materially important legal battles?"

* v1 extractor regurgitated legal category names. Optimal added a reasoner step → correctly answered "No."

**Example — Optimal SLM BROKE (yes/no instability):** Q: "Has MGM paid dividends?"

* v1 correctly answered "Yes". Optimal flipped to "No" — smaller LoRA rank may provide less capacity for binary judgment tasks.

**Routing changed in 16/50 SLM questions (32%).** Of the 10 FIXED cases, 8 had routing changes. The optimal orchestrator is bidirectionally smarter: simplifies when complexity hurts, adds steps when extraction alone is insufficient.

#### LongHealth (Hybrid only — no optimal SLM run)

| Metric           | v1 Hybrid | Opt Hybrid      |
| ---------------- | --------- | --------------- |
| Accuracy         | 74.0%     | **56.0%** (-18) |
| Avg time/query   | 144.4s    | 203.2s          |
| Cost/query       | \$0.122   | \$0.172         |
| Total cost       | \$12.24   | \$17.21         |
| Abstention rate  | 1.1%      | 10.1%           |
| Agent calls      | \~270     | 271             |
| Avg SQs/question | 2.7       | 2.40            |

**Optimal REGRESSED by 18pp** (74%→56%) — the largest regression across all benchmark-config pairs. The smaller LoRA rank (r=8 vs 16) catastrophically reduces capacity for LongHealth's complex medical record extraction. Abstention jumped from 1.1%→10.1% (9x worse), meaning the optimal QLoRA specialists produce far more malformed outputs. Cost also increased 41% ($12.24→$17.21) despite worse accuracy — the worst cost-accuracy outcome in the entire table.

**Interpretation:** The v1 default hyperparameters (r=16, alpha=32, dropout=0.05) are critical for LongHealth. Higher LoRA rank provides the capacity needed for nuanced date-matching, value disambiguation, and entity extraction across long medical records. The optimal hyperparameters (r=8) were tuned for FinanceBench's shorter documents — they don't transfer to LongHealth at all. This strongly argues for per-benchmark hyperparameter tuning.

#### QASPER (SLM only — no optimal Hybrid run)

| Metric             | v1 SLM  | Opt SLM        |
| ------------------ | ------- | -------------- |
| Answer F1          | 24.8%   | 24.2% (\~same) |
| Avg time/query     | 74.0s   | 54.3s          |
| Cost/query         | \$0.063 | \$0.046        |
| Total cost (n=100) | \$6.27  | \~\$4.60\*     |
| Abstention rate    | 2.5%    | 2.9%           |
| Avg SQs/question   | 1.13    | 1.11           |

\*Optimal ran on n=520; per-query cost normalized for comparison.

**Flat accuracy, but cheaper and faster.** Same pattern as FinanceBench Hybrid — optimal hyperparameters don't improve accuracy but reduce cost (\~27% cheaper per query). The SLM barely decomposes QASPER questions in either config (1.1 SQs/question), so there's minimal surface area for hyperparameter changes to affect routing.

#### Cross-Benchmark Summary: Optimal vs v1 Default

| Benchmark    | Config | v1    | Optimal   | Delta   |
| ------------ | ------ | ----- | --------- | ------- |
| FinanceBench | Hybrid | 60.0% | 60.0%     | 0       |
| FinanceBench | SLM    | 32.0% | **38.0%** | **+6**  |
| LongHealth   | Hybrid | 74.0% | 56.0%     | **-18** |
| QASPER       | SLM    | 24.8% | 24.2%     | \~0     |

**Optimal hyperparameters help FinanceBench SLM (+6pp) but catastrophically hurt LongHealth Hybrid (-18pp).** The smaller LoRA rank (r=8 vs 16) trades capacity for regularization — beneficial for FinanceBench's shorter, formulaic documents but destructive for LongHealth's complex medical records. Abstention jumps from 1.1%→10.1% on LongHealth, indicating the specialists can't handle the reduced capacity. Per-benchmark hyperparameter tuning is essential — a single "optimal" config does not generalize.

***

## Cost Summary

| Configuration          | FinanceBench | LongHealth | QASPER   | Total       |
| ---------------------- | ------------ | ---------- | -------- | ----------- |
| QLoRA Hybrid (v1)      | \$7.06       | \$12.24    | \$9.26   | **\$28.56** |
| QLoRA Hybrid (optimal) | \$4.80       | \$17.21    | —        | —           |
| QLoRA SLM (v1)         | \$4.72       | \$18.30    | \$6.27   | **\$29.29** |
| QLoRA SLM (optimal)    | \$5.42       | —          | \~\$4.60 | —           |
| DeepSeek (specific)    | \$2.97       | \$8.67     | \$6.78   | **\$18.42** |
| SLM (specific)         | \$2.81       | \$7.28     | \$2.73   | **\$12.82** |
| DeepSeek (generic)     | \$2.97       | \$5.31     | \$3.86   | \$12.14     |
| SLM (generic)          | \$2.81       | \$8.17     | \$5.00   | \$15.98     |

QLoRA fine-tuning is significantly more expensive at inference — Hybrid QLoRA costs 2.4x more per query ($0.141 vs $0.059) due to longer model outputs and more sub-questions.

***

## FLOP Cost Analysis

**Methodology:** FLOPs ≈ 2 × model\_params × tokens (standard transformer forward-pass estimate). DeepSeek V3: 37B activated parameters (671B total MoE). Llama-3.2-3B: 3.2B parameters. For MoSA Hybrid, orchestrator + synthesizer run on DeepSeek V3 (37B) and specialists run on QLoRA SLM (3.2B). Specialists account for \~84–95% of tokens depending on benchmark, yielding effective model params of \~8.6B (FinanceBench), \~4.9B (LongHealth), \~5.6B (QASPER). DS V3 frontier is a single-call baseline — all tokens at 37B.

### Tokens per Query

| System            | FinanceBench | LongHealth | QASPER |
| ----------------- | ------------ | ---------- | ------ |
| DS V3 Frontier    | 1,169        | 11,076     | 4,788  |
| MoSA QLoRA Hybrid | 22,007       | 111,516    | 57,560 |
| MoSA QLoRA SLM    | 16,854       | 119,093    | 25,668 |

The multi-agent pipeline generates **5–19x more tokens** than a single-call system, driven by document chunking, MinionS voting (n=3), and multi-step decomposition.

### Per-Query Compute (TFLOPs)

| System                       | FinanceBench | LongHealth | QASPER |
| ---------------------------- | ------------ | ---------- | ------ |
| DS V3 Frontier (37B act.)    | 86           | 820        | 354    |
| MoSA QLoRA Hybrid (weighted) | 379          | 1,091      | 641    |
| MoSA QLoRA SLM (3.2B)        | 108          | 762        | 164    |

### Total Benchmark FLOPs (PFLOPs)

| System            | FB (n=50) | LH (n=100) | QA (n=100) | Total     |
| ----------------- | --------- | ---------- | ---------- | --------- |
| DS V3 Frontier    | 4.3       | 82.0       | 35.4       | **121.7** |
| MoSA QLoRA Hybrid | 19.0      | 109.1      | 64.1       | **192.2** |
| MoSA QLoRA SLM    | 5.4       | 76.2       | 16.4       | **98.0**  |

### FLOP Efficiency (TFLOPs per Accuracy Point)

| System            | FinanceBench | LongHealth | QASPER | Avg      |
| ----------------- | ------------ | ---------- | ------ | -------- |
| DS V3 Frontier    | 1.0          | 9.0        | 6.8    | **5.6**  |
| MoSA QLoRA SLM    | 3.4          | 12.5       | 6.6    | **7.5**  |
| MoSA QLoRA Hybrid | 6.3          | 14.7       | 12.5   | **11.2** |

### vs Standalone DeepSeek (FLOP Ratio)

| System            | FinanceBench | LongHealth             | QASPER                  |
| ----------------- | ------------ | ---------------------- | ----------------------- |
| MoSA QLoRA Hybrid | 4.4x more    | 1.3x more              | 1.8x more               |
| MoSA QLoRA SLM    | 1.2x more    | **0.93x (7% cheaper)** | **0.46x (54% cheaper)** |

**Key findings:**

1. **Hybrid is NOT cheaper than standalone DeepSeek in FLOPs** — despite routing \~85–95% of tokens through the 3.2B SLM, the multi-agent pipeline generates 5–19x more total tokens. This overwhelms the per-token savings, making Hybrid 1.3–4.4x more FLOP-expensive than a single DeepSeek V3 call.

2. **SLM is roughly FLOP-equivalent to standalone DeepSeek** — cheaper on LongHealth (0.93x) and QASPER (0.46x), slightly more on FinanceBench (1.2x). The 11.6x smaller model nearly offsets the 5–20x token multiplication from MoSA's multi-agent pipeline.

3. **SLM uses \~2x fewer total FLOPs than Hybrid** — 98 vs 192 PFLOPs across all benchmarks. Per accuracy point, SLM is 1.5x more FLOP-efficient (7.5 vs 11.2 TFLOPs/point).

4. **DS V3 frontier is the most FLOP-efficient per accuracy point** — 5.6 TFLOPs/point avg, 1.3x better than SLM and 2.0x better than Hybrid. Single-call systems avoid multi-agent token overhead entirely. The FLOP advantage of small models is consumed by multi-agent token multiplication.

5. **Dollar cost and FLOP cost diverge** — Hybrid and SLM have similar total dollar costs (\~$29), but SLM uses ~2x fewer FLOPs (98 vs 192 PFLOPs). The gap arises because API pricing charges DeepSeek tokens at a higher $/token rate, compressing the dollar gap. FLOPs capture raw compute; dollars capture market pricing.

***

## Key Takeaways

1. **Full-context SLM baseline is stronger than expected** — 54.1% macro avg (up from 32.6% with 6K-char truncation). On LongHealth, the bare SLM (81.0%) surpasses MoSA QLoRA Hybrid (74.0%) and GPT-4o (74.8%). For extraction-heavy tasks where documents fit within context, multi-agent decomposition may lose more information through chunking than it gains through specialization.
2. **QLoRA Hybrid QASPER nearly matches frontier** — 51.2% F1 vs DeepSeek V3's 51.9% (98.6% recovery). Largest absolute QLoRA gain (+12.4 F1) and best recovery on any benchmark. MoSA's value over the SLM baseline is clearest on QASPER (+16pp) and FinanceBench (+14pp), where multi-step reasoning and calculation matter.
3. **QLoRA Hybrid is our best system overall** — macro avg 61.7% (FB 60%, LH 74%, QASPER 51.2%). First MoSA config to exceed 60% macro, recovering 82.7% of frontier on average.
4. **QLoRA Hybrid dominates across all benchmarks** — +2pp FinanceBench, +13pp LongHealth, +12.4 F1 QASPER. The DeepSeek synthesizer consistently amplifies QLoRA specialist gains.
5. **QLoRA SLM improvements are real but modest** — +4pp FinanceBench, +4pp LongHealth, +5.3 F1 QASPER. Macro avg 39.3% (up from 34.8%). The SLM synthesizer is the bottleneck.
6. **SLM QLoRA abstention crisis on LongHealth** — 14.7% overall abstention, 7x worse than pre-QLoRA. "Discharge lab values" template overfitting. Not seen on QASPER (2.5%) where contexts are shorter.
7. **Optimal hyperparameters catastrophically hurt LongHealth Hybrid** — 74%→56% (-18pp), the largest regression anywhere. Abstention jumps 1.1%→10.1%. Help FinanceBench SLM (+6pp), neutral on QASPER SLM. Smaller LoRA rank (r=8) lacks capacity for complex medical records. Per-benchmark tuning is essential.
8. **Calculator is the weakest QLoRA agent** — arithmetic hallucinations on FinanceBench from only 136 calculator training traces
9. **Confidence calibration is benchmark- and config-dependent** — FinanceBench Hybrid: gap shrank (degraded). LongHealth SLM: best calibration (gap 0.109). The 3B model knows when it's uncertain.
10. **QLoRA Hybrid cost is justified** — total \$28.56 across all 3 benchmarks for 82.7% frontier recovery. Best ROI is QASPER: +12.4 F1 for only 37% more cost.
11. **Training traces still outperform** — traces 69.1% macro avg vs QLoRA Hybrid's 61.7%, but the gap narrowed from 17.6pp to 7.4pp with QLoRA
12. **Multi-agent FLOPs dominate model-size savings** — MoSA generates 5–19x more tokens than a single-call frontier, overwhelming small-model FLOP advantages. SLM (98 PFLOPs) is comparable to standalone DeepSeek (122 PFLOPs), but Hybrid (192 PFLOPs) costs 1.6x more compute despite using mostly 3.2B models

## MinionS Paper Reference

* Paper: Narayan et al., "Minions: Cost-efficient Collaboration Between On-device and Cloud Language Models" (Feb 2025)

* Setup: Llama-3.2-3B (local) + GPT-4o (remote), same 3 benchmarks

* Key result: MinionS recovers 93.4% of GPT-4o at 16.6% of cost with 3B local model
