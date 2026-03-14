import argparse
import json
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI
from tqdm import tqdm

from mosa.baseline.scoring_utils import check_financebench, token_f1_score

def create_deepseek_client():
    load_dotenv()
    api_key = os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        raise ValueError("DEEPSEEK_API_KEY not found in environment. Check your .env file.")
    return OpenAI(api_key=api_key, base_url="https://api.deepseek.com")


def call_deepseek(client, messages, model="deepseek-chat", temperature=0.0):
    PRICING = {"input": 0.14, "output": 0.28}

    try:
        response = client.chat.completions.create(
            model=model, messages=messages, temperature=temperature,
        )
        text = response.choices[0].message.content
        inp = response.usage.prompt_tokens
        out = response.usage.completion_tokens
        cost = (inp / 1_000_000) * PRICING["input"] + (out / 1_000_000) * PRICING["output"]
        return {"text": text, "input_tokens": inp, "output_tokens": out, "cost": cost}

    except Exception as e:
        print(f"  API error: {e}")
        return {"text": None, "input_tokens": 0, "output_tokens": 0, "cost": 0.0, "error": str(e)}

def score_single(benchmark_name, pred):
    predicted = pred["prediction"]
    gold = pred["gold_answer"]

    if predicted is None:
        return 0, "SKIP"

    if benchmark_name == "financebench":
        score, _ = check_financebench(predicted, gold, question=pred["question"])
        return score, "CORRECT" if score else "WRONG"

    elif benchmark_name == "longhealth":
        match = re.search(r"\b([A-E])\b", predicted.strip().upper())
        if match and match.group(1) == gold.upper():
            return 1, "CORRECT"
        gold_text = pred.get("gold_answer_text", "")
        if gold_text and gold_text.lower() in predicted.lower():
            return 1, "CORRECT"
        return 0, "WRONG"

    elif benchmark_name == "qasper":
        all_golds = pred.get("all_gold_answers", [gold])
        score = max(token_f1_score(predicted, g) for g in all_golds)
        return score, f"F1={score:.2f}"

    return 0, "???"

def load_financebench(data_dir):
    filepath = Path(data_dir) / "data" / "financebench_open_source.jsonl"
    dataset = []
    with open(filepath, "r") as f:
        for line in f:
            record = json.loads(line)
            evidence_pages = [item["evidence_text_full_page"] for item in record["evidence"]]
            dataset.append({
                "id": record["financebench_id"],
                "question": record["question"],
                "context": "\n\n".join(evidence_pages),
                "gold_answer": record["answer"],
                "question_type": record.get("question_type", "unknown"),
            })
    return dataset


def load_longhealth(data_dir):
    filepath = Path(data_dir) / "data" / "benchmark_v5.json"
    with open(filepath, "r") as f:
        raw = json.load(f)

    letter_keys = ["answer_a", "answer_b", "answer_c", "answer_d", "answer_e"]
    letters = ["A", "B", "C", "D", "E"]
    dataset = []

    for patient_id in sorted(raw.keys()):
        patient = raw[patient_id]
        context = "\n\n".join(patient["texts"][k] for k in sorted(patient["texts"].keys()))

        for q in patient["questions"]:
            options = {letters[i]: q[key] for i, key in enumerate(letter_keys)}
            gold_letter = "?"
            for i, key in enumerate(letter_keys):
                if q[key] == q["correct"]:
                    gold_letter = letters[i]
                    break

            dataset.append({
                "id": f"{patient_id}_q{str(q['No']).zfill(2)}",
                "question": q["question"],
                "context": context,
                "options": options,
                "gold_answer": gold_letter,
                "gold_answer_text": q["correct"],
            })
    return dataset


def load_qasper(data_dir):
    filepath = Path(data_dir) / "qasper-dev-v0.3.json"
    with open(filepath, "r") as f:
        raw = json.load(f)

    dataset = []
    for paper_id, paper in raw.items():
        sections = []
        for section in paper["full_text"]:
            paragraphs = "\n".join(section["paragraphs"])
            sections.append(f"## {section['section_name']}\n{paragraphs}")
        context = "\n\n".join(sections)

        for qa in paper["qas"]:
            all_gold_answers = []
            for ann in qa["answers"]:
                ans = ann["answer"]
                if ans["unanswerable"]:
                    all_gold_answers.append("Unanswerable")
                elif ans["yes_no"] is not None:
                    all_gold_answers.append("Yes" if ans["yes_no"] else "No")
                elif ans["extractive_spans"]:
                    all_gold_answers.append(", ".join(ans["extractive_spans"]))
                elif ans["free_form_answer"]:
                    all_gold_answers.append(ans["free_form_answer"])

            first = qa["answers"][0]["answer"]
            if first["unanswerable"]:
                gold_answer, answer_type = "Unanswerable", "unanswerable"
            elif first["yes_no"] is not None:
                gold_answer, answer_type = ("Yes" if first["yes_no"] else "No"), "boolean"
            elif first["extractive_spans"]:
                gold_answer, answer_type = ", ".join(first["extractive_spans"]), "extractive"
            elif first["free_form_answer"]:
                gold_answer, answer_type = first["free_form_answer"], "abstractive"
            else:
                gold_answer, answer_type = "", "unknown"

            dataset.append({
                "id": qa["question_id"],
                "paper_id": paper_id,
                "question": qa["question"],
                "context": context,
                "gold_answer": gold_answer,
                "all_gold_answers": all_gold_answers,
                "answer_type": answer_type,
            })
    return dataset

def format_financebench_prompt(item):
    prompt = f"""Context:
[START OF FILING] {item['context']} [END OF FILING]

Answer this question: {item['question']}""".strip()
    return [{"role": "user", "content": prompt}]


# system prompt from LongHealth benchmark repo
LONGHEALTH_SYSTEM_PROMPT = """You are a highly skilled and detail-oriented assistant, specifically trained to assist medical professionals in interpreting and extracting key information from medical documents. Your primary responsibility will be to analyze discharge letters from hospitals. When you receive one or more of these letters, you will be expected to carefully review the contents and accurately answer multiple-choice questions related to these documents.

Your answers should be:
1. Accurate: Make sure your answers are based on the information provided in the letters.
2. Concise: Provide brief and direct answers without unnecessary elaboration.
3. Contextual: Consider the context and specifics of each question to provide the most relevant information.

Remember, your job is to streamline the physician's decision-making process by providing them with accurate and relevant information from discharge summaries. Efficiency and reliability are key."""


def format_longhealth_prompt(item):
    options_text = "\n".join(
        f"{letter}: {item['options'][letter]}" for letter in ["A", "B", "C", "D", "E"]
    )
    prompt = f"""--------------BEGIN DOCUMENTS--------------

{item['context']}

--------------END DOCUMENTS--------------

{item['question']}
{options_text}

Please answer using the following format:
1. Begin your answer with the phrase "The correct answer is".
2. State the letter of the correct option (e.g., A, B, C, D, E).
3. Follow the letter with a colon and the exact text of the option you chose.
4. Make sure your answer is a single, concise sentence.

For example, if the correct answer to a question is option C, and the text for C is 'Acute Bronchitis', your answer should be:
'The correct answer is C: Acute bronchitis.'""".strip()

    return [
        {"role": "system", "content": LONGHEALTH_SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]


def format_qasper_prompt(item):
    prompt = f"""Based on the following research paper:

{item['context']}

Question: {item['question']}

If the question cannot be answered from the paper, respond with "Unanswerable".
If it is a yes/no question, respond with "Yes" or "No".
Otherwise, provide a concise answer using exact terms and phrases from the paper where possible.
""".strip()
    return [{"role": "user", "content": prompt}]

FORMAT_FNS = {
    "financebench": format_financebench_prompt,
    "longhealth": format_longhealth_prompt,
    "qasper": format_qasper_prompt,
}

EVAL_SIZES = {"financebench": 50, "longhealth": 100, "qasper": 100}

_write_lock = threading.Lock()


def _save_results(output_path, benchmark_name, predictions, total_input, total_output, total_cost):
    output = {
        "model": "deepseek-chat",
        "benchmark": benchmark_name,
        "timestamp": datetime.now().isoformat(),
        "num_questions": len(predictions),
        "total_input_tokens": total_input,
        "total_output_tokens": total_output,
        "total_cost_usd": round(total_cost, 4),
        "predictions": predictions,
    }
    with _write_lock:
        with open(output_path, "w") as f:
            json.dump(output, f, indent=2)


def run_benchmark(client, benchmark_name, dataset, output_dir, max_questions=None):
    format_fn = FORMAT_FNS[benchmark_name]
    output_path = Path(output_dir) / f"frontier_deepseek_{benchmark_name}.json"

    completed_ids = set()
    predictions = []
    if output_path.exists():
        with open(output_path, "r") as f:
            existing = json.load(f)
        predictions = existing["predictions"]
        completed_ids = {p["id"] for p in predictions}
        print(f"  [{benchmark_name}] Resuming: {len(completed_ids)} already done")

    limit = max_questions if max_questions is not None else EVAL_SIZES.get(benchmark_name)
    if limit is not None:
        dataset = dataset[:limit]

    total_cost = sum(p["cost"] for p in predictions)
    total_input = sum(p["input_tokens"] for p in predictions)
    total_output = sum(p["output_tokens"] for p in predictions)

    scores = [p.get("score", 0) for p in predictions]
    scored_count = len(scores)

    remaining = [item for item in dataset if item["id"] not in completed_ids]
    print(f"  [{benchmark_name}] {len(remaining)} to go ({len(dataset)} total)")

    for item in tqdm(remaining, desc=benchmark_name, position=None):
        messages = format_fn(item)
        result = call_deepseek(client, messages)

        prediction = {
            "id": item["id"],
            "question": item["question"],
            "gold_answer": item["gold_answer"],
            "prediction": result["text"],
            "input_tokens": result["input_tokens"],
            "output_tokens": result["output_tokens"],
            "cost": result["cost"],
        }
        if "all_gold_answers" in item:
            prediction["all_gold_answers"] = item["all_gold_answers"]
        if "gold_answer_text" in item:
            prediction["gold_answer_text"] = item["gold_answer_text"]
        if "error" in result:
            prediction["error"] = result["error"]

        score, score_str = score_single(benchmark_name, prediction)
        prediction["score"] = round(score, 4)
        scores.append(score)
        scored_count += 1

        predictions.append(prediction)
        total_cost += result["cost"]
        total_input += result["input_tokens"]
        total_output += result["output_tokens"]

        if benchmark_name == "qasper":
            running_metric = sum(scores) / scored_count
            metric_label = "F1"
        else:
            running_metric = sum(scores) / scored_count
            metric_label = "Acc"

        q_short = item["question"][:45] + "..." if len(item["question"]) > 45 else item["question"]
        tqdm.write(
            f"  [{benchmark_name}] {scored_count}/{len(dataset)} "
            f"{score_str:<10} | {metric_label}={running_metric*100:.1f}% "
            f"| ${total_cost:.3f} | {q_short}"
        )

        _save_results(output_path, benchmark_name, predictions, total_input, total_output, total_cost)

    n = len(scores)
    metric_name = "Answer F1" if benchmark_name == "qasper" else "Accuracy"
    metric_value = sum(scores) / n if n else 0
    correct_count = sum(1 for s in scores if s > 0)

    scored_path = Path(output_dir) / f"frontier_deepseek_{benchmark_name}_scored.json"
    final_data = {
        "model": "deepseek-chat",
        "benchmark": benchmark_name,
        "timestamp": datetime.now().isoformat(),
        "num_questions": n,
        "total_input_tokens": total_input,
        "total_output_tokens": total_output,
        "total_cost_usd": round(total_cost, 4),
        "scores": {
            "metric_name": metric_name,
            "metric_value": round(metric_value, 4),
            "metric_value_percent": round(metric_value * 100, 2),
            "num_correct": correct_count,
            "num_total": n,
        },
        "predictions": predictions,
    }
    with open(scored_path, "w") as f:
        json.dump(final_data, f, indent=2)

    print(f"\n  [{benchmark_name}] DONE — {metric_name}: {metric_value*100:.1f}% "
          f"({correct_count}/{n}) | ${total_cost:.4f}")

    return {
        "benchmark": benchmark_name,
        "metric_name": metric_name,
        "metric_value": metric_value,
        "correct": correct_count,
        "total": n,
        "total_cost": total_cost,
    }

LOADERS = {
    "financebench": lambda data_dir: load_financebench(f"{data_dir}/financebench"),
    "longhealth": lambda data_dir: load_longhealth(f"{data_dir}/longhealth"),
    "qasper": lambda data_dir: load_qasper(f"{data_dir}/qasper"),
}


def main():
    parser = argparse.ArgumentParser(description="DeepSeek V3 frontier baseline (parallel + real-time scoring)")
    parser.add_argument("--benchmarks", nargs="+",
                        default=["financebench", "longhealth", "qasper"],
                        choices=["financebench", "longhealth", "qasper"],
                        help="Which benchmarks to run")
    parser.add_argument("--data-dir", default="mosa/data",
                        help="Root data directory")
    parser.add_argument("--output-dir", default="mosa/results",
                        help="Where to save results")
    parser.add_argument("--max-questions", type=int, default=None,
                        help="Cap per benchmark (for testing)")
    parser.add_argument("--workers", type=int, default=3,
                        help="Number of parallel benchmark threads (default: 3)")
    args = parser.parse_args()

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    def run_one(bench_name):
        client = create_deepseek_client()
        dataset = LOADERS[bench_name](args.data_dir)
        print(f"  [{bench_name}] Loaded {len(dataset)} questions")
        return run_benchmark(
            client=client,
            benchmark_name=bench_name,
            dataset=dataset,
            output_dir=args.output_dir,
            max_questions=args.max_questions,
        )

    benchmarks = args.benchmarks
    n_workers = min(args.workers, len(benchmarks))

    print(f"\n{'='*60}")
    print(f"  DeepSeek V3 Baseline — {len(benchmarks)} benchmarks, {n_workers} workers")
    print(f"{'='*60}\n")

    summaries = []
    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        futures = {pool.submit(run_one, b): b for b in benchmarks}
        for future in as_completed(futures):
            bench = futures[future]
            try:
                summary = future.result()
                summaries.append(summary)
            except Exception as e:
                print(f"\n  [{bench}] FAILED: {e}")

    print(f"\n{'='*60}")
    print("  GRAND TOTAL — DeepSeek V3 Baseline")
    print(f"{'='*60}")
    grand_cost = 0
    for s in sorted(summaries, key=lambda x: x["benchmark"]):
        print(f"  {s['benchmark']:15s} | {s['metric_name']:10s} "
              f"{s['metric_value']*100:6.1f}% | {s['correct']}/{s['total']} "
              f"| ${s['total_cost']:.4f}")
        grand_cost += s["total_cost"]

    if summaries:
        macro_avg = sum(s["metric_value"] for s in summaries) / len(summaries)
        print(f"  {'Macro Avg':15s} | {'':10s} {macro_avg*100:6.1f}%")
        print(f"  {'Total cost':15s} | ${grand_cost:.4f}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
