import json
import time
from pathlib import Path

import mosa.baseline.single_slm as slm
from mosa.pipeline.graph import run_mosa
from mosa.pipeline.state import HYPERPARAMS
def process_single_example(graph, benchmark, example, n_samples=1, sample_temperature=0.3):
    if benchmark == "qasper":
        gold = example["gold_answers"]
    else:
        gold = example["gold"]

    question = example["question"]
    if benchmark == "longhealth" and "options_map" in example:
        opts = example["options_map"]
        question += "\n\nOptions:\n" + "\n".join(
            f"{k}: {v}" for k, v in sorted(opts.items())
        )

    state = run_mosa(
        graph=graph,
        question=question,
        document=example["document"],
        benchmark=benchmark,
        question_id=example["id"],
        gold_answer=gold,
        n_samples=n_samples,
        sample_temperature=sample_temperature,
    )
    predicted = state.get("synthesis", "") or ""

    if benchmark == "financebench":
        score, judge_reasoning = slm.check_financebench(predicted, gold, question=question)
    elif benchmark == "longhealth":
        score = slm.check_longhealth(predicted, gold, example["options_map"])
    elif benchmark == "qasper":
        score = slm.check_qasper(predicted, gold)

    agent_results = state.get("agent_results", [])
    samples_generated = sum(1 for r in agent_results if "sample_idx" in r)
    samples_abstained = sum(1 for r in agent_results if r.get("abstained", False))
    samples_used = samples_generated - samples_abstained

    from collections import defaultdict
    answers_by_sq = defaultdict(set)
    for r in agent_results:
        if not r.get("abstained", False) and r.get("answer"):
            answers_by_sq[r["sub_question_id"]].add(str(r["answer"]).strip())
    unique_answers_per_sq = {sq_id: len(ans) for sq_id, ans in answers_by_sq.items()}

    return {
        "id": example["id"],
        "benchmark": benchmark,
        "question": example["question"],
        "gold": gold,
        "predicted": predicted,
        "score": round(score, 4),
        "judge_reasoning": judge_reasoning if benchmark == "financebench" else "",
        "sub_questions": state.get("sub_questions", []),
        "agent_results": agent_results,
        "confidence": state.get("confidence", 0.0),
        "decision": state.get("decision"),
        "round_num": state.get("round_num", 0),
        "n_samples": n_samples,
        "samples_generated": samples_generated,
        "samples_abstained": samples_abstained,
        "samples_used": samples_used,
        "unique_answers_per_sq": unique_answers_per_sq,
        "scratchpad": state.get("scratchpad", ""),
        "history": state.get("history", []),
        "time_seconds": state.get("total_time_seconds", 0.0),
        "input_tokens": state.get("total_input_tokens", 0),
        "output_tokens": state.get("total_output_tokens", 0),
    }




def aggregate_results(benchmark, results, output_prefix="mosa", results_dir=None):
    n = len(results)
    scores = [r["score"] for r in results]

    metric_name = "Answer F1" if benchmark == "qasper" else "Accuracy"
    metric_value = round(sum(scores) / n, 4) if n else 0

    total_time = sum(r["time_seconds"] for r in results)
    total_input_tokens = sum(r["input_tokens"] for r in results)
    total_output_tokens = sum(r["output_tokens"] for r in results)

    avg_input_tokens = round(total_input_tokens / n) if n else 0
    avg_output_tokens = round(total_output_tokens / n) if n else 0
    avg_time = round(total_time / n, 2) if n else 0

    gpu_cost_per_hour = HYPERPARAMS["gpu_cost_per_hour"]["value"]
    gpu_cost_per_second = gpu_cost_per_hour / 3600
    total_cost_usd = round(total_time * gpu_cost_per_second, 4)
    cost_per_query = round(total_cost_usd / n, 6) if n else 0

    total_generated = sum(r.get("samples_generated", 0) for r in results)
    total_abstained = sum(r.get("samples_abstained", 0) for r in results)
    avg_samples_used = round(
        sum(r.get("samples_used", 0) for r in results) / n, 2
    ) if n else 0
    avg_abstention_rate = round(
        sum(
            r["samples_abstained"] / r["samples_generated"]
            for r in results
            if r.get("samples_generated", 0) > 0
        ) / n, 4
    ) if n else 0

    summary = {
        "model": slm.MODEL_NAME,
        "system": "mosa",
        "benchmark": benchmark,
        "num_examples": n,
        "metric_name": metric_name,
        "metric_value": metric_value,
        "metric_value_percent": round(metric_value * 100, 2),
        "avg_time_seconds": avg_time,
        "total_time_seconds": round(total_time, 2),
        "avg_input_tokens": avg_input_tokens,
        "avg_output_tokens": avg_output_tokens,
        "total_cost_usd": total_cost_usd,
        "cost_per_query_usd": cost_per_query,
        "n_samples": results[0].get("n_samples", 1) if results else 1,
        "total_samples_generated": total_generated,
        "total_samples_abstained": total_abstained,
        "avg_samples_used_per_query": avg_samples_used,
        "avg_abstention_rate": avg_abstention_rate,
    }

    if results_dir:
        results_dir = Path(results_dir)
        results_dir.mkdir(exist_ok=True)

        with open(results_dir / f"{output_prefix}_{benchmark}.json", "w") as f:
            json.dump(results, f, indent=2)
        with open(results_dir / f"{output_prefix}_{benchmark}_summary.json", "w") as f:
            json.dump(summary, f, indent=2)

    return summary

def run_mosa_benchmark(benchmark, graph, num_examples=None, results_dir=None,
                       output_prefix="mosa", n_samples=1, sample_temperature=0.3):
    if benchmark == "financebench":
        examples = slm.load_financebench()
    elif benchmark == "longhealth":
        examples = slm.load_longhealth()
    elif benchmark == "qasper":
        examples = slm.load_qasper()
    else:
        raise ValueError(f"Unknown benchmark: {benchmark}")

    if num_examples:
        examples = examples[:num_examples]

    print(f"\n{'=' * 65}")
    print(f"  MoSA Pipeline: {benchmark} ({len(examples)} examples)")
    print(f"{'=' * 65}\n")

    results = []
    scores = []
    total_time = 0
    total_input_tokens = 0
    total_output_tokens = 0

    for i, ex in enumerate(examples, start=1):
        if benchmark == "qasper":
            gold = ex["gold_answers"]
        else:
            gold = ex["gold"]

        question = ex["question"]
        if benchmark == "longhealth" and "options_map" in ex:
            opts = ex["options_map"]
            question += "\n\nOptions:\n" + "\n".join(
                f"{k}: {v}" for k, v in sorted(opts.items())
            )

        state = run_mosa(
            graph=graph,
            question=question,
            document=ex["document"],
            benchmark=benchmark,
            question_id=ex["id"],
            gold_answer=gold,
            n_samples=n_samples,
            sample_temperature=sample_temperature,
        )
        predicted = state.get("synthesis", "") or ""

        if benchmark == "financebench":
            score, _ = slm.check_financebench(predicted, gold, question=question)
        elif benchmark == "longhealth":
            score = slm.check_longhealth(predicted, gold, ex["options_map"])
        elif benchmark == "qasper":
            score = slm.check_qasper(predicted, gold)

        elapsed = state.get("total_time_seconds", 0.0)
        in_tokens = state.get("total_input_tokens", 0)
        out_tokens = state.get("total_output_tokens", 0)

        result = {
            "id": ex["id"],
            "benchmark": benchmark,
            "question": ex["question"],
            "gold": gold,
            "predicted": predicted,
            "score": round(score, 4),
            "sub_questions": state.get("sub_questions", []),
            "agent_results": state.get("agent_results", []),
            "confidence": state.get("confidence", 0.0),
            "decision": state.get("decision"),
            "round_num": state.get("round_num", 0),
            "scratchpad": state.get("scratchpad", ""),
            "history": state.get("history", []),
            "time_seconds": elapsed,
            "input_tokens": in_tokens,
            "output_tokens": out_tokens,
        }

        results.append(result)
        scores.append(score)
        total_time += elapsed
        total_input_tokens += in_tokens
        total_output_tokens += out_tokens

        score_str = f"F1={score:.2f}" if benchmark == "qasper" else ("CORRECT" if score else "WRONG")
        q_short = ex["question"][:50] + "..." if len(ex["question"]) > 50 else ex["question"]
        print(f"  [{i}/{len(examples)}] {score_str:<12} "
              f"conf={state.get('confidence', 0.0):.2f}  "
              f"rounds={state.get('round_num', 0)}  "
              f"{elapsed:.1f}s  {q_short}")


    n = len(examples)
    metric_name = "Answer F1" if benchmark == "qasper" else "Accuracy"
    metric_value = round(sum(scores) / n, 4) if n else 0

    avg_input_tokens = round(total_input_tokens / n) if n else 0
    avg_output_tokens = round(total_output_tokens / n) if n else 0
    avg_time = round(total_time / n, 2) if n else 0

    gpu_cost_per_hour = HYPERPARAMS["gpu_cost_per_hour"]["value"]
    gpu_cost_per_second = gpu_cost_per_hour / 3600
    total_cost_usd = round(total_time * gpu_cost_per_second, 4)
    cost_per_query = round(total_cost_usd / n, 6) if n else 0

    summary = {
        "model": slm.MODEL_NAME,
        "system": "mosa",
        "benchmark": benchmark,
        "num_examples": n,
        "metric_name": metric_name,
        "metric_value": metric_value,
        "metric_value_percent": round(metric_value * 100, 2),
        "avg_time_seconds": avg_time,
        "total_time_seconds": round(total_time, 2),
        "avg_input_tokens": avg_input_tokens,
        "avg_output_tokens": avg_output_tokens,
        "total_cost_usd": total_cost_usd,
        "cost_per_query_usd": cost_per_query,
    }

    if results_dir:
        results_dir = Path(results_dir)
        results_dir.mkdir(exist_ok=True)

        with open(results_dir / f"{output_prefix}_{benchmark}.json", "w") as f:
            json.dump(results, f, indent=2)
        with open(results_dir / f"{output_prefix}_{benchmark}_summary.json", "w") as f:
            json.dump(summary, f, indent=2)

    print(f"\n{'=' * 65}")
    print(f"  RESULTS: {benchmark} (MoSA)")
    print(f"{'=' * 65}")
    print(f"  {metric_name}:          {summary['metric_value_percent']}%")
    print(f"  Examples:          {n}")
    print(f"  Avg time/query:    {avg_time}s")
    print(f"  Avg tokens/query:  {avg_input_tokens} in, {avg_output_tokens} out")
    print(f"  Total cost:        ${total_cost_usd}")
    print(f"  Cost/query:        ${cost_per_query}")
    print(f"{'=' * 65}\n")

    return summary


def run_all_benchmarks(graph, benchmark="all", num_examples=None, results_dir=None,
                       output_prefix="mosa", n_samples=1, sample_temperature=0.3):
    if benchmark == "all":
        benchmarks = ["financebench", "longhealth", "qasper"]
    else:
        benchmarks = [benchmark]

    all_summaries = {}
    all_results = {}

    for bm in benchmarks:
        summary = run_mosa_benchmark(bm, graph, num_examples, results_dir,
                                     output_prefix=output_prefix,
                                     n_samples=n_samples,
                                     sample_temperature=sample_temperature)
        all_summaries[bm] = summary

        if results_dir:
            rpath = Path(results_dir) / f"{output_prefix}_{bm}.json"
            if rpath.exists():
                with open(rpath) as f:
                    all_results[bm] = json.load(f)

    if len(benchmarks) > 1:
        print(f"\n{'=' * 65}")
        print("  MoSA COMBINED RESULTS")
        print(f"{'=' * 65}")
        for bm, s in all_summaries.items():
            print(f"  {bm:15s}  {s['metric_name']}: {s['metric_value_percent']}%  "
                  f"  cost: ${s['total_cost_usd']}")
        print(f"{'=' * 65}\n")

    if results_dir:
        with open(Path(results_dir) / f"{output_prefix}_hyperparams.json", "w") as f:
            json.dump(HYPERPARAMS, f, indent=2)

    return {"summaries": all_summaries, "results": all_results}


def generate_comparison(results_dir):
    results_dir = Path(results_dir)
    benchmarks = ["financebench", "longhealth", "qasper"]

    baseline = {}
    mosa = {}
    for bm in benchmarks:
        bp = results_dir / f"baseline_{bm}_summary.json"
        mp = results_dir / f"mosa_{bm}_summary.json"
        if bp.exists():
            with open(bp) as f:
                baseline[bm] = json.load(f)
        if mp.exists():
            with open(mp) as f:
                mosa[bm] = json.load(f)

    if not mosa:
        print("  No MoSA results found. Skipping comparison.")
        return

    print(f"\n{'=' * 75}")
    print("  COMPARISON: Single SLM Baseline vs MoSA Pipeline")
    print(f"{'=' * 75}")
    print(f"  {'Benchmark':<15} {'Metric':<12} {'Baseline':>10} {'MoSA':>10} {'Delta':>10}")
    print(f"  {'-' * 60}")

    for bm in benchmarks:
        if bm not in mosa:
            continue
        ms = mosa[bm]
        metric = ms["metric_name"]
        mosa_val = ms["metric_value_percent"]

        if bm in baseline:
            base_val = baseline[bm]["metric_value_percent"]
            delta = round(mosa_val - base_val, 2)
            delta_str = f"{'+' if delta >= 0 else ''}{delta}%"
        else:
            base_val = "N/A"
            delta_str = "N/A"

        print(f"  {bm:<15} {metric:<12} {str(base_val):>10} {mosa_val:>10} {delta_str:>10}")

    print(f"{'=' * 75}")

    if any(bm in mosa for bm in benchmarks):
        print(f"\n  COST ANALYSIS (Modal T4 @ $0.59/hr):")
        for bm in benchmarks:
            if bm in mosa:
                ms = mosa[bm]
                print(f"    {bm:<15}  time: {ms['total_time_seconds']}s  "
                      f"cost: ${ms['total_cost_usd']}  "
                      f"per-query: ${ms['cost_per_query_usd']}")

    try:
        _generate_plots(baseline, mosa, results_dir)
    except Exception as e:
        print(f"\n  [Warning] Could not generate plots: {e}")


def _generate_plots(baseline, mosa, results_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    benchmarks = [bm for bm in ["financebench", "longhealth", "qasper"] if bm in mosa]
    if not benchmarks:
        return

    fig, ax = plt.subplots(figsize=(8, 5))

    x_labels = []
    base_vals = []
    mosa_vals = []

    for bm in benchmarks:
        x_labels.append(bm)
        mosa_vals.append(mosa[bm]["metric_value_percent"])
        base_vals.append(baseline[bm]["metric_value_percent"] if bm in baseline else 0)

    x = range(len(benchmarks))
    width = 0.35

    bars1 = ax.bar([i - width/2 for i in x], base_vals, width, label="Single SLM", color="#4A90D9")
    bars2 = ax.bar([i + width/2 for i in x], mosa_vals, width, label="MoSA Pipeline", color="#E85D75")

    ax.set_ylabel("Score (%)")
    ax.set_title("MoSA vs Single SLM Baseline")
    ax.set_xticks(list(x))
    ax.set_xticklabels(x_labels)
    ax.legend()
    ax.set_ylim(0, 100)

    for bar in bars1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., h + 1, f"{h:.1f}%", ha="center", va="bottom", fontsize=9)
    for bar in bars2:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., h + 1, f"{h:.1f}%", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    plt.savefig(results_dir / "comparison_accuracy.png", dpi=150)
    plt.close()
    print(f"  Saved: {results_dir / 'comparison_accuracy.png'}")

    fig, ax = plt.subplots(figsize=(8, 5))

    base_times = []
    mosa_times = []
    for bm in benchmarks:
        mosa_times.append(mosa[bm]["avg_time_seconds"])
        base_times.append(baseline[bm]["avg_time_seconds"] if bm in baseline else 0)

    bars1 = ax.bar([i - width/2 for i in x], base_times, width, label="Single SLM", color="#4A90D9")
    bars2 = ax.bar([i + width/2 for i in x], mosa_times, width, label="MoSA Pipeline", color="#E85D75")

    ax.set_ylabel("Seconds per query")
    ax.set_title("Average Inference Time per Query")
    ax.set_xticks(list(x))
    ax.set_xticklabels(x_labels)
    ax.legend()

    for bar in bars1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., h + 0.5, f"{h:.1f}s", ha="center", va="bottom", fontsize=9)
    for bar in bars2:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., h + 0.5, f"{h:.1f}s", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    plt.savefig(results_dir / "comparison_time.png", dpi=150)
    plt.close()
    print(f"  Saved: {results_dir / 'comparison_time.png'}")

    fig, ax = plt.subplots(figsize=(8, 5))

    costs = [mosa[bm]["cost_per_query_usd"] * 1000 for bm in benchmarks]  # in millicents
    bars = ax.bar(benchmarks, costs, color=["#4A90D9", "#50C878", "#E85D75"])

    ax.set_ylabel("Cost per query (milli-USD)")
    ax.set_title("MoSA Inference Cost (Modal T4 @ $0.59/hr)")

    for bar, cost in zip(bars, costs):
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.01,
                f"${cost:.2f}m", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    plt.savefig(results_dir / "mosa_cost.png", dpi=150)
    plt.close()
    print(f"  Saved: {results_dir / 'mosa_cost.png'}")


def print_hyperparams():
    print(f"\n{'=' * 75}")
    print("  HYPERPARAMETER TABLE")
    print(f"{'=' * 75}")
    print(f"  {'Parameter':<30} {'Value':<25} {'Source'}")
    print(f"  {'-' * 70}")
    for name, info in HYPERPARAMS.items():
        print(f"  {name:<30} {str(info['value']):<25} {info['source']}")
    print(f"{'=' * 75}\n")
