import json
import random
import re
import logging
from pathlib import Path
from typing import Optional

from datasets import Dataset

logger = logging.getLogger(__name__)

BENCHMARKS = ["financebench", "longhealth", "qasper"]

MAX_DOC_CHARS = 12_000


def _get_agent_config(agent_type: str, benchmark: str = "financebench") -> dict:
    if agent_type == "extractor":
        from mosa.agents.extractor import _get_system_prompt, build_user_message
        return {
            "system_prompt": _get_system_prompt(benchmark),
            "build_user_message": build_user_message,
            "has_document": True,
            "msg_format": "extractor",
        }

    elif agent_type == "orchestrator":
        from mosa.agents.orchestrator import _get_system_prompt, build_user_message
        prompt, _ = _get_system_prompt(benchmark)
        return {
            "system_prompt": prompt,
            "build_user_message": build_user_message,
            "has_document": True,
            "msg_format": "orchestrator",
        }

    elif agent_type == "calculator":
        from mosa.agents.calculator import _get_system_prompt, build_user_message
        return {
            "system_prompt": _get_system_prompt(benchmark),
            "build_user_message": build_user_message,
            "has_document": True,
            "msg_format": "calculator",
        }

    elif agent_type == "reasoner":
        from mosa.agents.reasoner import _get_system_prompt, build_user_message
        return {
            "system_prompt": _get_system_prompt(benchmark),
            "build_user_message": build_user_message,
            "has_document": True,
            "msg_format": "reasoner",
        }

    elif agent_type == "synthesizer":
        from mosa.agents.synthesizer import _get_synth_prompt
        return {
            "system_prompt": _get_synth_prompt(benchmark),
            "build_user_message": None,
            "has_document": False,
            "msg_format": "synthesizer",
        }

    else:
        raise ValueError(f"Unknown agent type: {agent_type}")


def _parse_extractor_message(user_message: str) -> tuple[str, str, str]:
    m = re.match(
        r"INSTRUCTION:\s*(.*?)\nCONTEXT HINT:\s*(.*?)\n\nDOCUMENT:\n(.*)",
        user_message, re.DOTALL,
    )
    if m:
        return m.group(1).strip(), m.group(2).strip(), m.group(3)
    return _parse_generic_doc_message(user_message)


def _parse_orchestrator_message(user_message: str) -> tuple[str, str, str]:
    m = re.match(
        r"QUESTION:\s*(.*?)\n+DOCUMENT:\n(.*)",
        user_message, re.DOTALL,
    )
    if m:
        return m.group(1).strip(), "", m.group(2)
    return _parse_generic_doc_message(user_message)


def _parse_calculator_message(user_message: str) -> tuple[str, str, str, str]:
    inst_match = re.match(r"INSTRUCTION:\s*(.*?)\n", user_message)
    instruction = inst_match.group(1).strip() if inst_match else ""

    hint_match = re.search(r"CONTEXT HINT:\s*(.*?)\n", user_message)
    hint = hint_match.group(1).strip() if hint_match else ""

    prior_match = re.search(
        r"PRIOR AGENT RESULTS.*?:\n(.*?)(?=\nDOCUMENT SECTION|\Z)",
        user_message, re.DOTALL,
    )
    prior_text = prior_match.group(1).strip() if prior_match else ""

    doc_match = re.search(r"DOCUMENT SECTION.*?:\n(.*)", user_message, re.DOTALL)
    doc = doc_match.group(1) if doc_match else ""

    return instruction, hint, prior_text, doc


def _parse_reasoner_message(user_message: str) -> tuple[str, str, str]:
    m = re.match(
        r"QUESTION:\s*(.*?)\nCONTEXT HINT:\s*(.*?)\n\nDOCUMENT:\n(.*)",
        user_message, re.DOTALL,
    )
    if m:
        return m.group(1).strip(), m.group(2).strip(), m.group(3)
    m2 = re.match(r"QUESTION:\s*(.*?)\n+DOCUMENT:\n(.*)", user_message, re.DOTALL)
    if m2:
        return m2.group(1).strip(), "", m2.group(2)
    return _parse_generic_doc_message(user_message)


def _parse_generic_doc_message(user_message: str) -> tuple[str, str, str]:
    doc_idx = user_message.find("DOCUMENT:\n")
    if doc_idx >= 0:
        header = user_message[:doc_idx].strip()
        document = user_message[doc_idx + len("DOCUMENT:\n"):]
        return header, "", document
    return user_message, "", ""


def find_answer_position(doc: str, parsed_output: dict) -> Optional[int]:
    for field in ("extracted_text", "answer", "response"):
        value = str(parsed_output.get(field, "") or "")
        if len(value) >= 8:
            anchor = value[:min(80, len(value))]
            pos = doc.find(anchor)
            if pos >= 0:
                return pos
        elif 2 <= len(value) < 8:
            pos = doc.find(value)
            if pos >= 0:
                return pos
    return None


def truncate_document(
    doc: str,
    hint: str,
    parsed_output: dict,
    max_chars: int = MAX_DOC_CHARS,
) -> str:
    if len(doc) <= max_chars:
        return doc

    pos = find_answer_position(doc, parsed_output)
    if pos is not None:
        half = max_chars // 2
        start = max(0, pos - half)
        end = min(len(doc), start + max_chars)
        start = max(0, end - max_chars)
        return doc[start:end]

    try:
        from mosa.agents.utils import get_relevant_chunk
        return get_relevant_chunk(doc, hint or "", max_chars=max_chars)
    except Exception:
        return doc[:max_chars]


def _build_extractor_example(
    trace: dict, agent_cfg: dict, parsed: dict, max_doc_chars: int,
) -> tuple[str, str]:
    instruction, hint, doc = _parse_extractor_message(trace["user_message"])
    if not instruction:
        return None, None

    relevant = parsed.get("relevant", True) is not False
    truncated = truncate_document(doc, hint or instruction, parsed, max_doc_chars) \
        if relevant else truncate_document(doc, hint or instruction, {}, max_doc_chars)

    user_msg = agent_cfg["build_user_message"](instruction, hint, truncated)
    assistant_msg = json.dumps(parsed, ensure_ascii=False)
    return user_msg, assistant_msg


def _build_orchestrator_example(
    trace: dict, agent_cfg: dict, parsed: dict, max_doc_chars: int,
) -> tuple[str, str]:
    question, _, doc = _parse_orchestrator_message(trace["user_message"])
    if not question:
        return None, None

    truncated = truncate_document(doc, question, parsed, max_doc_chars)
    user_msg = agent_cfg["build_user_message"](question, truncated)
    assistant_msg = json.dumps(parsed, ensure_ascii=False)
    return user_msg, assistant_msg


def _build_calculator_example(
    trace: dict, agent_cfg: dict, parsed: dict, max_doc_chars: int,
) -> tuple[str, str]:
    instruction, hint, prior_text, doc = _parse_calculator_message(trace["user_message"])
    if not instruction:
        return None, None

    truncated_doc = truncate_document(doc, hint or instruction, parsed, max_doc_chars)

    user_msg = f"INSTRUCTION: {instruction}\n"
    user_msg += f"CONTEXT HINT: {hint}\n\n"
    if prior_text:
        user_msg += f"PRIOR AGENT RESULTS (use these values first):\n{prior_text}\n\n"
    user_msg += f"DOCUMENT SECTION (fallback only):\n{truncated_doc}"

    assistant_msg = json.dumps(parsed, ensure_ascii=False)
    return user_msg, assistant_msg


def _build_reasoner_example(
    trace: dict, agent_cfg: dict, parsed: dict, max_doc_chars: int,
) -> tuple[str, str]:
    question, hint, doc = _parse_reasoner_message(trace["user_message"])
    if not question:
        return None, None

    truncated = truncate_document(doc, hint or question, parsed, max_doc_chars)
    user_msg = agent_cfg["build_user_message"](question, hint, truncated)
    assistant_msg = json.dumps(parsed, ensure_ascii=False)
    return user_msg, assistant_msg


def _build_synthesizer_example(
    trace: dict, agent_cfg: dict, parsed: dict, max_doc_chars: int,
) -> tuple[str, str]:
    user_msg = trace["user_message"]
    assistant_msg = json.dumps(parsed, ensure_ascii=False)
    return user_msg, assistant_msg


_EXAMPLE_BUILDERS = {
    "extractor":    _build_extractor_example,
    "orchestrator": _build_orchestrator_example,
    "calculator":   _build_calculator_example,
    "reasoner":     _build_reasoner_example,
    "synthesizer":  _build_synthesizer_example,
}


def build_training_example(
    trace: dict,
    tokenizer,
    agent_cfg: dict,
    max_seq_length: int = 4096,
    max_doc_chars: int = MAX_DOC_CHARS,
) -> Optional[dict]:
    parsed = trace.get("parsed_output")
    if not parsed:
        return None

    agent_type = trace.get("agent_type", "extractor")
    builder = _EXAMPLE_BUILDERS.get(agent_type)
    if builder is None:
        logger.warning("No builder for agent_type=%s", agent_type)
        return None

    user_msg, assistant_msg = builder(trace, agent_cfg, parsed, max_doc_chars)
    if user_msg is None:
        return None

    messages = [
        {"role": "system",    "content": agent_cfg["system_prompt"]},
        {"role": "user",      "content": user_msg},
        {"role": "assistant", "content": assistant_msg},
    ]

    text = tokenizer.apply_chat_template(messages, tokenize=False)

    for _attempt in range(5):
        token_count = len(tokenizer.encode(text))
        if token_count <= max_seq_length:
            break
        ratio = (max_seq_length - 100) / token_count
        new_len = int(len(user_msg) * ratio * 0.9)
        user_msg = user_msg[:max(200, new_len)]
        messages[1]["content"] = user_msg
        text = tokenizer.apply_chat_template(messages, tokenize=False)

    final_tokens = len(tokenizer.encode(text))
    if final_tokens > max_seq_length:
        logger.warning(
            "Skipping %s: %d tokens (too long after truncation)",
            trace.get("example_id", "?"), final_tokens,
        )
        return None

    prompt_text = tokenizer.apply_chat_template(
        [messages[0], messages[1]],  # system + user only
        tokenize=False,
        add_generation_prompt=True,  # adds assistant header
    )
    completion_text = messages[2]["content"]  # raw assistant response

    return {
        "text": text,
        "prompt": prompt_text,
        "completion": completion_text,
        "benchmark": trace.get("benchmark", "unknown"),
        "example_id": trace.get("example_id", ""),
    }


def _stratified_split(
    examples: list[dict],
    test_size: float = 0.1,
    seed: int = 42,
) -> tuple[list[dict], list[dict]]:
    rng = random.Random(seed)

    by_benchmark: dict[str, list[dict]] = {}
    for ex in examples:
        by_benchmark.setdefault(ex["benchmark"], []).append(ex)

    train, eval_ = [], []
    for _bm, bm_examples in sorted(by_benchmark.items()):
        rng.shuffle(bm_examples)
        n_eval = max(1, int(len(bm_examples) * test_size))
        eval_.extend(bm_examples[:n_eval])
        train.extend(bm_examples[n_eval:])

    rng.shuffle(train)
    rng.shuffle(eval_)
    return train, eval_


def _find_trace_files(
    base_dir: str, agent_type: str, benchmark: str | None = None,
) -> list[tuple[str, Path]]:
    trace_dir = Path(base_dir) / "results" / "traces"
    benchmarks = [benchmark] if benchmark else BENCHMARKS
    files = []
    for bm in benchmarks:
        path = trace_dir / bm / f"{agent_type}_traces.jsonl"
        if path.exists():
            files.append((bm, path))
        else:
            logger.info("No trace file for %s/%s", bm, agent_type)
    return files


def prepare_dataset(
    base_dir: str = ".",
    max_seq_length: int = 4096,
    test_size: float = 0.1,
    seed: int = 42,
    agent_type: str = "extractor",
    benchmark: str | None = None,
    tokenizer=None,
) -> tuple[Dataset, Dataset]:
    if tokenizer is None:
        from transformers import AutoTokenizer
        from mosa.config.config import MoSAConfig
        cfg = MoSAConfig()
        tokenizer = AutoTokenizer.from_pretrained(cfg.base_model)

    trace_files = _find_trace_files(base_dir, agent_type, benchmark=benchmark)
    if not trace_files:
        raise FileNotFoundError(
            f"No trace files found for agent_type={agent_type} "
            f"in {Path(base_dir) / 'mosa' / 'results' / 'traces'}"
        )

    print(f"\nPreparing {agent_type} training data from {len(trace_files)} benchmarks...")

    all_examples: list[dict] = []
    skipped = 0

    for benchmark, path in trace_files:
        agent_cfg = _get_agent_config(agent_type, benchmark=benchmark)

        count = 0
        with open(path) as f:
            for line in f:
                trace = json.loads(line)
                if trace.get("agent_type") != agent_type:
                    continue

                example = build_training_example(
                    trace, tokenizer, agent_cfg,
                    max_seq_length=max_seq_length,
                )
                if example is not None:
                    all_examples.append(example)
                    count += 1
                else:
                    skipped += 1

        print(f"  {benchmark}: {count} examples loaded")

    print(f"\nTotal: {len(all_examples)} examples ({skipped} skipped)")

    token_lengths = [
        len(tokenizer.encode(ex["text"])) for ex in all_examples
    ]
    if token_lengths:
        print(f"Token lengths: min={min(token_lengths)}, "
              f"max={max(token_lengths)}, "
              f"avg={sum(token_lengths) // len(token_lengths)}, "
              f"over {max_seq_length}: "
              f"{sum(1 for t in token_lengths if t > max_seq_length)}")

    if not all_examples:
        raise ValueError(f"No valid training examples for {agent_type}")

    random.Random(seed).shuffle(all_examples)
    train_ds = Dataset.from_list(all_examples)

    print(f"Train: {len(train_ds)} examples (eval disabled — use benchmark pipeline)")

    counts: dict[str, int] = {}
    for ex in all_examples:
        counts[ex["benchmark"]] = counts.get(ex["benchmark"], 0) + 1
    print(f"  {dict(sorted(counts.items()))}")

    return train_ds, None


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Prepare MoSA agent training data")
    parser.add_argument("--base-dir", default=".", help="Project root directory")
    parser.add_argument("--agent-type", default="extractor",
                        choices=["extractor", "orchestrator", "calculator",
                                 "reasoner", "synthesizer"],
                        help="Which agent to prepare data for")
    parser.add_argument("--benchmark", default=None,
                        choices=["financebench", "longhealth", "qasper"],
                        help="Train on a single benchmark (default: all)")
    parser.add_argument("--max-seq-length", type=int, default=4096)
    parser.add_argument("--test-size", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train_ds, eval_ds = prepare_dataset(
        base_dir=args.base_dir,
        agent_type=args.agent_type,
        benchmark=args.benchmark,
        max_seq_length=args.max_seq_length,
        test_size=args.test_size,
        seed=args.seed,
    )

    print(f"\n--- Sample {args.agent_type} training example (first 500 chars) ---")
    print(train_ds[0]["text"][:500])
