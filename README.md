# MoSA: Mixture-of-Specialized-Agents

A multi-agent system for long-document QA built on Llama-3.2-3B-Instruct. Five QLoRA-fine-tuned specialist agents (orchestrator, extractor, calculator, reasoner, synthesizer) collaborate through a LangGraph DAG with self-consistency voting and confidence-gated refinement.

## Setup

```bash
pip install -e .
```

Create a `.env` in the project root with:
```
HF_TOKEN=...
DEEPSEEK_API_KEY=...
GEMINI_API_KEY=...
MOONSHOT_API_KEY=...
```

> **Note:** References to "gemini" in filenames and trace generation code are remnants from before we switched to DeepSeek as the judge/API model. The labels don't reflect current usage.

## Project Structure

```
mosa/
├── agents/          # Specialist agent classes (orchestrator, extractor, calculator, reasoner, synthesizer)
├── pipeline/        # LangGraph DAG, state definitions, execution tracing
├── config/          # MoSAConfig (model, LoRA, training, eval hyperparameters)
├── training/        # QLoRA fine-tuning with SFTTrainer
├── data_pipeline/   # Trace generation and instruction formatting
├── evaluation/      # Per-benchmark evaluators (LLM-judge, exact match, F1)
├── baseline/        # Single SLM and frontier model baselines
├── scripts/         # Modal GPU entry points and data download
├── data/            # FinanceBench, LongHealth, QASPER datasets
├── adapters/        # Trained QLoRA adapter checkpoints
└── results/         # Evaluation outputs and traces
```

## Benchmarks

| Benchmark | Domain | Metric |
|-----------|--------|--------|
| FinanceBench | Financial document QA | LLM-as-judge accuracy |
| LongHealth | Clinical case QA | Multiple-choice accuracy |
| QASPER | Academic paper QA | Token-level F1 |

## Running

All compute runs on [Modal](https://modal.com) with A100/A10G GPUs.

**Download data:**
```bash
python -m mosa.scripts.download_data
```

**Train adapters:**
```bash
python -m mosa.scripts.run_training_modal --agent_type orchestrator --benchmark financebench
```

**Run MoSA inference:**
```bash
python -m mosa.scripts.run_mosa_modal --benchmark financebench --num_examples 50
```

**Run baselines:**
```bash
python -m mosa.scripts.run_baseline_modal --benchmark financebench
```

## How It Works

1. **Orchestrator** decomposes a question into typed sub-tasks
2. **Specialists** (extractor, calculator, reasoner) execute sub-tasks in parallel with majority-vote aggregation over multiple samples
3. **Synthesizer** critically evaluates and combines agent outputs into a final answer
4. If confidence is below threshold, the pipeline loops back for refinement

All agents share a Llama-3.2-3B-Instruct backbone (4-bit quantized) with per-agent QLoRA adapters trained on DeepSeek-generated traces.

## Key Dependencies

transformers, peft, trl, bitsandbytes, vllm, langgraph, pydantic, google-genai, openai

See [pyproject.toml](pyproject.toml) for full list.
