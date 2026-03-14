import json
import os
from pathlib import Path

import modal

app = modal.App("mosa-slm-baseline")

LOCAL_MOSA_DIR = Path(__file__).resolve().parent.parent

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install_from_requirements(str(LOCAL_MOSA_DIR / "requirements.txt"))
    .run_commands("pip list | grep -i dotenv")
    .add_local_dir(LOCAL_MOSA_DIR, remote_path="/root/mosa")
)

@app.function(
    image=image,
    gpu="A10G",
    secrets=[
        modal.Secret.from_name("huggingface"),
        modal.Secret.from_name("gcp-credentials"),
        modal.Secret.from_name("deepseek"),
    ],
    timeout=14400,  # 4 hours max
)
def run_baseline(benchmark: str = "all", num_examples: int = None, eval_only: bool = False):
    import sys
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
    slm.BENCHMARK = benchmark
    slm.NUM_EXAMPLES = num_examples
    slm.EVAL_ONLY = eval_only
    slm.RESULTS_DIR = "results/baselines"

    slm.BASE_DIR = Path("/root/mosa")
    slm.DATA_DIR = Path("/root/mosa/data")
    slm.FINANCEBENCH_PATH = slm.DATA_DIR / "financebench" / "data" / "financebench_open_source.jsonl"
    slm.LONGHEALTH_PATH   = slm.DATA_DIR / "longhealth" / "data" / "benchmark_v5.json"
    slm.QASPER_PATH       = slm.DATA_DIR / "qasper" / "qasper-dev-v0.3.json"

    slm.verify_judge()

    tokenizer, model = slm.load_model()

    if benchmark == "all":
        benchmarks = ["financebench", "longhealth", "qasper"]
    else:
        benchmarks = [benchmark]

    all_summaries = {}
    all_results = {}

    for bm in benchmarks:
        summary = slm.run_benchmark(bm, tokenizer, model)
        all_summaries[bm] = summary

        results_path = Path("/root/mosa/results/baselines") / f"baseline_{bm}.json"
        if results_path.exists():
            with open(results_path) as f:
                all_results[bm] = json.load(f)

    if len(benchmarks) > 1:
        print("\n" + "=" * 65)
        print("  COMBINED RESULTS")
        print("=" * 65)
        for bm, s in all_summaries.items():
            print(f"  {bm:15s}  {s['metric_name']}: {s['metric_value_percent']}%")
        print("=" * 65 + "\n")

    return {"summaries": all_summaries, "results": all_results}


@app.local_entrypoint()
def main(
    benchmark: str = "all",
    num_examples: int = None,
    eval_only: bool = False,
):
    print(f"\n  Launching Modal A10G GPU...")
    print(f"  Benchmark: {benchmark}")
    print(f"  Eval only: {eval_only}")
    print(f"  Examples:  {num_examples or 'all'}\n")

    output = run_baseline.remote(benchmark=benchmark, num_examples=num_examples, eval_only=eval_only)

    results_dir = LOCAL_MOSA_DIR / "results" / "baselines"
    results_dir.mkdir(parents=True, exist_ok=True)

    for bm, summary in output["summaries"].items():
        summary_path = results_dir / f"baseline_{bm}_summary.json"
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2)
        print(f"  Saved: {summary_path}")

        if bm in output["results"]:
            results_path = results_dir / f"baseline_{bm}.json"
            with open(results_path, "w") as f:
                json.dump(output["results"][bm], f, indent=2)
            print(f"  Saved: {results_path}")

    print("\n" + "=" * 65)
    print("  RESULTS (saved to mosa/results/)")
    print("=" * 65)
    for bm, s in output["summaries"].items():
        print(f"  {bm:15s}  {s['metric_name']}: {s['metric_value_percent']}%")
    print("=" * 65 + "\n")
