import json
import os
from pathlib import Path

import modal

app = modal.App("mosa-pipeline")
checkpoint_vol = modal.Volume.from_name("mosa-checkpoints", create_if_missing=True)

LOCAL_MOSA_DIR = Path(__file__).resolve().parent.parent

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install_from_requirements(str(LOCAL_MOSA_DIR / "requirements.txt"))
    .run_commands("pip list | grep -i dotenv")
    .add_local_dir(LOCAL_MOSA_DIR, remote_path="/root/mosa",
                   ignore=["results/traces/"])
)

@app.function(
    image=image,
    gpu="A100",
    secrets=[
        modal.Secret.from_name("huggingface"),
        modal.Secret.from_name("gcp-credentials"),
        modal.Secret.from_name("deepseek"),
    ],
    timeout=28800,
    volumes={"/checkpoints": checkpoint_vol},
)

def run_mosa_pipeline(benchmark: str, num_examples: int = None,
                      gemini_orchestrator: bool = False,
                      output_prefix: str = "mosa",
                      n_samples: int = 3,
                      sample_temperature: float = 0.3,
                      parallel: int = 1,
                      eval_only: bool = False,
                      results_subdir: str = ""):
    import sys
    import time
    sys.path.insert(0, "/root")

    creds_json = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS_JSON")
    if creds_json:
        creds_path = "/tmp/gcp_creds.json"
        with open(creds_path, "w") as f:
            f.write(creds_json)
        os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = creds_path

    import huggingface_hub
    token = os.environ.get("HF_TOKEN")
    if token:
        huggingface_hub.login(token=token)

    import mosa.baseline.single_slm as slm
    slm.BASE_DIR = Path("/root/mosa")
    slm.DATA_DIR = Path("/root/mosa/data")
    slm.FINANCEBENCH_PATH = slm.DATA_DIR / "financebench" / "data" / "financebench_open_source.jsonl"
    slm.LONGHEALTH_PATH   = slm.DATA_DIR / "longhealth" / "data" / "benchmark_v5.json"
    slm.QASPER_PATH       = slm.DATA_DIR / "qasper" / "qasper-dev-v0.3.json"

    slm.verify_judge()

    for attempt in range(3):
        try:
            tokenizer, model = slm.load_model()
            break
        except (ValueError, RuntimeError) as e:
            if attempt < 2:
                print(f"  Model load failed (attempt {attempt+1}/3): {e}")
                import torch
                torch.cuda.empty_cache()
                time.sleep(5)
            else:
                print(f"  Model load failed after 3 attempts — returning empty")
                return {"benchmark": benchmark, "results": [], "summary": None}

    model = slm.load_adapters(model, benchmark)

    if parallel > 1:
        print("  WARNING: parallel > 1 not supported with adapters, forcing parallel=1")
        parallel = 1

    from mosa.pipeline.graph import build_graph
    graph = build_graph(tokenizer, model, use_gemini_orchestrator=gemini_orchestrator,
                        use_adapters=True)

    if eval_only:
        from mosa.data_pipeline.load_training_data import (
            load_financebench_train, load_longhealth_train,
        )
        if benchmark == "financebench":
            _, examples = load_financebench_train()
        elif benchmark == "longhealth":
            _, examples = load_longhealth_train()
        elif benchmark == "qasper":
            examples = slm.load_qasper()
        else:
            raise ValueError(f"Unknown benchmark: {benchmark}")
        for ex in examples:
            if "gold_answer" in ex and "gold" not in ex:
                ex["gold"] = ex.pop("gold_answer")
    else:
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

    print(f"\n  [{benchmark}] Processing {len(examples)} examples\n")

    from mosa.evaluation.evaluate import process_single_example, aggregate_results

    checkpoint_path = Path(f"/checkpoints/{output_prefix}_{benchmark}.json")
    completed_ids = set()
    results = []

    checkpoint_vol.reload()
    if checkpoint_path.exists():
        with open(checkpoint_path) as f:
            results = json.load(f)  
            completed_ids = {r["id"] for r in results} 
            print(f"  Resuming: {len(completed_ids)} done, "
                f"{len(examples) - len(completed_ids)} remaining")
    import textwrap
    import threading
    from concurrent.futures import ThreadPoolExecutor, as_completed

    a100_cost_per_second = 3.05 / 3600

    results_lock = threading.Lock()
    correct_count = 0
    t0 = time.time()

    remaining = [ex for ex in examples if ex["id"] not in completed_ids]

    print(f"  Processing {len(remaining)} questions with {parallel} "
          f"concurrent workers on A100\n")

    W = 70

    def wrap(label, text):
        prefix = f"  {label}: "
        subsequent = " " * len(prefix)
        return textwrap.fill(
            str(text),
            width=W + len(prefix),
            initial_indent=prefix,
            subsequent_indent=subsequent,
        )

    def _process_one(ex):
        return process_single_example(graph, benchmark, ex,
                                      n_samples=n_samples,
                                      sample_temperature=sample_temperature)

    with ThreadPoolExecutor(max_workers=parallel) as pool:

        future_to_ex = {
            pool.submit(_process_one, ex): ex for ex in remaining
        }

        for future in as_completed(future_to_ex):
            ex = future_to_ex[future]

            try:
                result = future.result()
            except Exception as e:
                print(f"\n  ERROR on {ex['id']}: {e}")
                continue

            with results_lock:
                results.append(result)
                correct_count += result["score"]
                done = len(results)
                running_pct = (correct_count / done) * 100

                if done % 10 == 0 or done == len(examples):
                    with open(checkpoint_path, "w") as f:
                        json.dump(results, f, indent=2)
                    checkpoint_vol.commit()

            elapsed = time.time() - t0
            score_str = (f"F1={result['score']:.2f}" if benchmark == "qasper"
                         else ("CORRECT" if result['score'] else "WRONG"))

            agents_used = []
            for sq in result.get("sub_questions", []):
                agent = sq.get("agent", "unknown")
                if agent not in agents_used:
                    agents_used.append(agent)
            flow = " -> ".join(["orchestrator"] + agents_used + ["synthesizer"])

            model_parts = ["orch=qlora"]
            for agent in agents_used:
                model_parts.append(f"{agent[:4]}=qlora")
            model_parts.append("synth=qlora")
            adapters_line = " | ".join(model_parts)

            gold = ex.get("answer", ex.get("gold", "N/A"))

            print(f"\n  {'─' * 60}")
            print(f"  [{done}/{len(examples)}]  {score_str}  |  "
                  f"{running_pct:.1f}% correct  |  "
                  f"{result['time_seconds']:.1f}s  |  elapsed: {elapsed:.0f}s")
            print()
            print(wrap("Question", ex["question"]))
            print()
            print(wrap("Gold", gold))
            print()
            print(wrap("MoSA", result.get("predicted", "")))
            print()
            print(f"  Confidence:  {result['confidence']:.2f}")
            q_cost = result['time_seconds'] * a100_cost_per_second
            print(f"  Cost:        ${q_cost:.4f}")
            print(f"  Flow:        {flow}")
            print(f"  Adapters:    {adapters_line}")

            if benchmark == "financebench" and result.get("judge_reasoning"):
                print()
                print(wrap("Judge", result["judge_reasoning"]))

            if n_samples > 1:
                ar = result.get("agent_results", [])
                for r in ar:
                    sq_id = r.get("sub_question_id", "?")
                    agent_name = r.get("agent", "?")
                    ans = str(r.get("answer", ""))[:40]
                    conf = r.get("confidence", 0.0)
                    vc = r.get("vote_count", "?")
                    vt = r.get("vote_total", "?")
                    print(f"\n  Vote ({sq_id}/{agent_name}):  "
                          f"\"{ans}\"  conf={conf:.2f}  "
                          f"({vc}/{vt} samples agreed)")
            print(f"  {'─' * 60}")

    with open(checkpoint_path, "w") as f:
        json.dump(results, f, indent=2)
    checkpoint_vol.commit()



    results_dir = "/root/mosa/results"
    if results_subdir:
        results_dir = f"{results_dir}/{results_subdir}"
    summary = aggregate_results(
        benchmark=benchmark,
        results=results,
        output_prefix=output_prefix,
        results_dir=results_dir,
    )
    if checkpoint_path.exists():
        checkpoint_path.unlink()     
        checkpoint_vol.commit()      

    from mosa.pipeline.state import HYPERPARAMS
    Path(results_dir).mkdir(exist_ok=True)
    with open(Path(results_dir) / f"{output_prefix}_hyperparams.json", "w") as f:
        json.dump(HYPERPARAMS, f, indent=2)

    total_elapsed = time.time() - t0
    metric = summary["metric_name"]
    value = summary["metric_value_percent"]
    cost = summary["total_cost_usd"]
    print(f"\n{'=' * 55}")
    print(f"  {benchmark}: {metric} = {value}%  ({len(results)} examples)")
    print(f"  Cost: ${cost}  |  Wall clock: {total_elapsed:.0f}s")
    print(f"  Saved to: {results_dir}/")
    print(f"{'=' * 55}\n")

    return {"benchmark": benchmark, "results": results, "summary": summary}


@app.local_entrypoint()
def main(
    benchmark: str = "financebench",
    num_examples: int = None,
    gemini_orchestrator: bool = False,
    output_prefix: str = "",
    n_samples: int = 3,
    sample_temperature: float = 0.3,
    parallel: int = 1,
    eval_only: bool = False,
    results_dir: str = "",
):
    if not output_prefix:
        output_prefix = "mosa_gemini" if gemini_orchestrator else "mosa_slm"

    print(f"\n  MoSA — {benchmark} | n={num_examples or 'all'} | "
          f"N_samples={n_samples} | parallel={parallel} | "
          f"prefix={output_prefix}\n")

    output = run_mosa_pipeline.remote(
        benchmark=benchmark,
        num_examples=num_examples,
        gemini_orchestrator=gemini_orchestrator,
        output_prefix=output_prefix,
        n_samples=n_samples,
        sample_temperature=sample_temperature,
        parallel=parallel,
        eval_only=eval_only,
        results_subdir=results_dir,
    )

    local_results_dir = Path(__file__).resolve().parent.parent / "results"
    if results_dir:
        local_results_dir = local_results_dir / results_dir
    local_results_dir.mkdir(parents=True, exist_ok=True)

    with open(local_results_dir / f"{output_prefix}_{benchmark}.json", "w") as f:
        json.dump(output["results"], f, indent=2)

    if output["summary"]:
        with open(local_results_dir / f"{output_prefix}_{benchmark}_summary.json", "w") as f:
            json.dump(output["summary"], f, indent=2)

        s = output["summary"]
        print(f"\n  Result: {s['metric_name']} = {s['metric_value_percent']}%")
        print(f"  Saved to: {local_results_dir}/")
    else:
        print(f"\n  No results (model load failed)")
