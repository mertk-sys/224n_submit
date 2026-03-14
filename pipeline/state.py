from __future__ import annotations
from typing import Any, TypedDict
from typing_extensions import Annotated
import operator


HYPERPARAMS = {
    "base_model": {
        "value": "meta-llama/Llama-3.2-3B-Instruct",
        "source": "MinionS Table 1 -- Llama-3B achieves 93.4% recovery of GPT-4o",
    },
    "quantization": {
        "value": "4-bit (BitsAndBytes)",
        "source": "QLoRA (Dettmers et al. 2023)",
    },
    "max_rounds": {
        "value": 2,
        "source": "Minions S5.2 -- cap sequential rounds",
    },
    "confidence_threshold": {
        "value": 0.7,
        "source": "FrugalGPT-inspired",
    },
    "orchestrator_temperature": {"value": 0.05, "source": "MinionS uses 0.0; CoA uses 0.0"},
    "extractor_temperature":    {"value": 0.05, "source": "MinionS uses 0.0-0.2 for local"},
    "calculator_temperature":   {"value": 0.05, "source": "MinionS uses 0.0-0.2 for local"},
    "reasoner_temperature":     {"value": 0.05, "source": "MinionS uses 0.0-0.2 for local"},
    "synthesizer_temperature":  {"value": 0.05, "source": "MinionS uses 0.0-0.2 for local"},
    "max_new_tokens_agent":     {"value": 512, "source": "Tuned: 2048→512 to prevent hallucination loops"},
    "max_new_tokens_synthesis": {"value": 512, "source": "Tuned: 1024→512 for concise synthesis"},
    "n_samples": {
        "value": 3,
        "source": "MinionS S6.3 -- repeated sampling with odd N to avoid ties. "
                  "N=3 reduces GPU contention with full-doc CoA.",
    },
    "sample_temperature": {
        "value": 0.3,
        "source": "MinionS uses 0.2 for FinanceBench. Slightly higher for 3B model diversity.",
    },
    "gpu_cost_per_hour": {
        "value": 3.05,
        "source": "Modal A100 40GB on-demand pricing",
    },
    "synthesizer_min_confidence_filter": {
        "value": 0.15,
        "source": "Filter out agent results below this confidence before synthesis",
    },
    "synthesizer_rerun_threshold": {
        "value": 0.75,
        "source": "Raised bar: full-doc CoA + two-pass orchestrator should yield higher confidence.",
    },
    "calculator_min_prior_confidence": {
        "value": 0.2,
        "source": "Ignore prior agent results below this confidence in calculator",
    },
}

class SubQuestion(TypedDict):
    id: str
    text: str
    agent: str
    context_hint: str


class AgentResult(TypedDict):
    sub_question_id: str
    agent: str
    answer: str
    confidence: float
    evidence: str


def _list_add(existing: list, new: list) -> list:
    return existing + new


def _replace_list(existing: list, new: list | None) -> list:
    if new is None:
        return existing
    if len(new) == 0:
        return []
    return existing + new


class MoSAState(TypedDict):
    document: str
    question: str
    benchmark: str
    question_id: str
    gold_answer: Any

    sub_questions: list[SubQuestion]
    agent_results: Annotated[list[AgentResult], _replace_list]
    synthesis: str
    confidence: float
    decision: str
    round_num: int
    max_rounds: int
    n_samples: int                      # MinionS repeated sampling
    sample_temperature: float
    scratchpad: str
    history: Annotated[list[str], _list_add]

    total_input_tokens:  Annotated[int, operator.add]
    total_output_tokens: Annotated[int, operator.add]
    total_time_seconds:  float