import argparse
import json
import os
import traceback
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv

from mosa.config.config import MoSAConfig
from mosa.data_pipeline.generate_traces import TraceExample, TracePipeline
from mosa.data_pipeline.trace_scheduler import (
    parse_shard_spec, shard_examples,
    chunk_examples, get_num_chunks,
)
from mosa.data_pipeline.load_training_data import (
    load_financebench_train,
    load_qasper_train,
    load_longhealth_train,
)
from mosa.data_pipeline.gemini_trace_client import CostTracker


def _make_trace_sink(pipeline: TracePipeline, benchmark: str, source_id: str,
                     cost_tracker: CostTracker,
                     gold_answer: str = "", gold_answers: list = None,
                     options_map: dict = None):
    call_counter = {"n": 0}

    def sink(system_prompt: str, user_message: str, raw_text: str,
             parsed: dict | None, in_tok: int, out_tok: int):
        call_counter["n"] += 1

        sp_lower = system_prompt.lower()
        if "task decomposition" in sp_lower:
            agent_type = "orchestrator"
        elif "document reader" in sp_lower:
            agent_type = "extractor"
        elif "calculator" in sp_lower:
            agent_type = "calculator"
        elif "reasoning agent" in sp_lower:
            agent_type = "reasoner"
        elif "synthesis agent" in sp_lower:
            agent_type = "synthesizer"
        else:
            agent_type = "unknown"

        cost = cost_tracker.add(in_tok, out_tok)

        example_id = TracePipeline.generate_example_id(
            benchmark, agent_type, source_id, index=call_counter["n"]
        )

        trace_gold_match = None
        trace_gold_score = None

        if agent_type == "synthesizer" and parsed and gold_answer:
            response = parsed.get("response", "")
            if response:
                from mosa.baseline.single_slm import check_longhealth, check_qasper
                from mosa.baseline.scoring_utils import check_financebench

                if benchmark == "financebench":
                    score, _ = check_financebench(response, gold_answer)
                    trace_gold_score = float(score)
                    trace_gold_match = score == 1
                elif benchmark == "longhealth" and options_map is not None:
                    score = check_longhealth(response, gold_answer, options_map)
                    trace_gold_score = float(score)
                    trace_gold_match = score == 1
                elif benchmark == "qasper" and gold_answers:
                    score = check_qasper(response, gold_answers)
                    trace_gold_score = float(score)
                    trace_gold_match = score > 0

        trace = TraceExample(
            example_id=example_id,
            source_question_id=source_id,
            benchmark=benchmark,
            agent_type=agent_type,
            system_prompt=system_prompt,
            user_message=user_message,
            model_output=raw_text,
            parsed_output=parsed,
            tokens_used={"input": in_tok, "output": out_tok},
            cost_usd=cost,
            gold_answer=gold_answer,
            gold_match=trace_gold_match,
            gold_score=trace_gold_score,
        )
        pipeline.save_trace(trace)

        print(f"    [{agent_type}] in={in_tok} out={out_tok} cost=${cost:.4f}")

    return sink


def _build_api_client():
    load_dotenv()
    from openai import OpenAI

    api_key = os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        raise RuntimeError("DEEPSEEK_API_KEY not found. Add it to .env")
    return OpenAI(api_key=api_key, base_url="https://api.deepseek.com")


def _build_graph_with_api(api_client, trace_sink=None):
    from mosa.pipeline.graph import build_graph
    return build_graph(
        tokenizer=None,
        model=None,
        api_client=api_client,
        api_model="deepseek-chat",
        trace_sink=trace_sink,
    )


def run_benchmark(
    api_client,
    pipeline: TracePipeline,
    cost_tracker: CostTracker,
    examples: List[Dict[str, Any]],
    benchmark: str,
    n_samples: int = 1,
):
    from mosa.pipeline.graph import run_mosa

    done_ids = pipeline.load_existing_ids(benchmark, "synthesizer")
    remaining = [ex for ex in examples if ex["id"] not in done_ids]

    print(f"\n{'='*65}")
    print(f"  Trace Generation: {benchmark}")
    print(f"  Total: {len(examples)}, Already done: {len(done_ids)}, "
          f"Remaining: {len(remaining)}")
    print(f"{'='*65}\n")

    successes = 0
    failures = 0

    for i, example in enumerate(remaining, start=1):
        source_id = example["id"]
        print(f"  [{source_id}] Starting trace generation...")

        gold = example.get("gold_answers", example.get("gold_answer", ""))
        gold_answers = example.get("gold_answers", [gold] if gold else [])
        gold_str = str(gold) if not isinstance(gold, str) else gold
        options_map = example.get("options_map", {})

        sink = _make_trace_sink(
            pipeline, benchmark, source_id, cost_tracker,
            gold_answer=gold_str,
            gold_answers=gold_answers,
            options_map=options_map,
        )

        graph = _build_graph_with_api(api_client, trace_sink=sink)

        question = example["question"]
        if benchmark == "longhealth" and "options_map" in example:
            opts = example["options_map"]
            question += "\n\nOptions:\n" + "\n".join(
                f"{k}: {v}" for k, v in sorted(opts.items())
            )

        try:
            state = run_mosa(
                graph=graph,
                question=question,
                document=example["document"],
                benchmark=benchmark,
                question_id=source_id,
                gold_answer=gold,
                n_samples=n_samples,
                sample_temperature=0.3,
            )

            predicted = state.get("synthesis", "") or ""
            confidence = state.get("confidence", 0.0)

            from mosa.baseline.scoring_utils import check_financebench
            from mosa.baseline.single_slm import check_longhealth, check_qasper

            if benchmark == "financebench":
                score, reasoning = check_financebench(predicted, gold, question)
            elif benchmark == "longhealth":
                options_map = example.get("options_map", {})
                score = check_longhealth(predicted, gold, options_map)
                reasoning = f"score={score}"
            elif benchmark == "qasper":
                gold_answers = example.get("gold_answers", [gold])
                score = check_qasper(predicted, gold_answers)
                reasoning = f"F1={score:.2f}"
            else:
                score = 0
                reasoning = ""

            verdict = "CORRECT" if score else "WRONG"
            print(f"    [judge] {verdict} | {reasoning[:80]}")
            print(f"    predicted={predicted[:100]}")

            successes += 1

        except Exception as e:
            print(f"  [{source_id}] ERROR: {e}")
            traceback.print_exc()
            failures += 1

        if i % 10 == 0:
            summary = cost_tracker.summary()
            print(f"\n  --- Progress: {i}/{len(remaining)} | "
                  f"Success: {successes} | Failures: {failures} | "
                  f"Cost: ${summary['total_cost_usd']:.2f} ---\n")

    summary = cost_tracker.summary()
    print(f"\n{'='*65}")
    print(f"  Trace Generation Complete: {benchmark}")
    print(f"  Successes: {successes}, Failures: {failures}")
    print(f"  Total cost: ${summary['total_cost_usd']:.2f}")
    print(f"{'='*65}\n")


def _maybe_shard(examples, shard_spec):
    if not shard_spec:
        return examples
    shard_index, total_shards = parse_shard_spec(shard_spec)
    result = shard_examples(examples, shard_index, total_shards)
    print(f"  Shard {shard_index}/{total_shards}: {len(result)} of {len(examples)} examples")
    return result


def _maybe_chunk(examples, chunk_index, chunk_size):
    if chunk_index is None:
        return examples
    total = get_num_chunks(len(examples), chunk_size)
    result = chunk_examples(examples, chunk_index, chunk_size)
    print(f"  Chunk {chunk_index}/{total}: {len(result)} of {len(examples)} examples "
          f"(questions {chunk_index * chunk_size} - {chunk_index * chunk_size + len(result) - 1})")
    return result


def main():
    parser = argparse.ArgumentParser(description="MoSA Trace Generation (DeepSeek V3)")
    parser.add_argument("--benchmark",
                        choices=["financebench", "qasper", "longhealth", "all"],
                        default="all")
    parser.add_argument("--max-examples", type=int, default=None)
    parser.add_argument("--budget", type=float, default=0,
                        help="Budget limit in USD (0 = unlimited)")
    parser.add_argument("--n-samples", type=int, default=1,
                        help="Number of repeated samples per sub-question (MinionS-style)")

    group = parser.add_mutually_exclusive_group()
    group.add_argument("--shard", type=str, default=None,
                       help="Shard spec (e.g. 1/4)")
    group.add_argument("--chunk", type=int, default=None,
                       help="0-based chunk index (each chunk = --chunk-size questions)")
    parser.add_argument("--chunk-size", type=int, default=50,
                        help="Questions per chunk (default 50)")

    args = parser.parse_args()

    config = MoSAConfig()
    api_client = _build_api_client()
    pipeline = TracePipeline(results_dir=config.results_dir)
    cost_tracker = CostTracker(
        budget_limit_usd=args.budget,
        cost_per_input_token=config.trace_cost_per_input_token,
        cost_per_output_token=config.trace_cost_per_output_token,
    )

    benchmarks = []
    if args.benchmark in ("financebench", "all"):
        benchmarks.append("financebench")
    if args.benchmark in ("qasper", "all"):
        benchmarks.append("qasper")
    if args.benchmark in ("longhealth", "all"):
        benchmarks.append("longhealth")

    for bm in benchmarks:
        if bm == "financebench":
            examples, _ = load_financebench_train(max_examples=args.max_examples)
            examples = _maybe_shard(examples, args.shard)
            examples = _maybe_chunk(examples, args.chunk, args.chunk_size)
            run_benchmark(api_client, pipeline, cost_tracker,
                          examples, benchmark="financebench",
                          n_samples=args.n_samples)

        elif bm == "qasper":
            examples = load_qasper_train(max_examples=args.max_examples)
            examples = _maybe_shard(examples, args.shard)
            examples = _maybe_chunk(examples, args.chunk, args.chunk_size)
            run_benchmark(api_client, pipeline, cost_tracker,
                          examples, benchmark="qasper",
                          n_samples=args.n_samples)

        elif bm == "longhealth":
            train_examples, _ = load_longhealth_train()
            if args.max_examples:
                train_examples = train_examples[:args.max_examples]
            train_examples = _maybe_shard(train_examples, args.shard)
            train_examples = _maybe_chunk(train_examples, args.chunk, args.chunk_size)
            run_benchmark(api_client, pipeline, cost_tracker,
                          train_examples, benchmark="longhealth",
                          n_samples=args.n_samples)

    summary = cost_tracker.summary()
    print(f"\n{'='*65}")
    print(f"  ALL BENCHMARKS COMPLETE")
    print(f"  Total API calls: {summary['total_calls']}")
    print(f"  Total cost: ${summary['total_cost_usd']:.2f}")
    print(f"{'='*65}\n")


if __name__ == "__main__":
    main()
