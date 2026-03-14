import argparse
import json
import os
import re
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI
from tqdm import tqdm

from mosa.baseline.scoring_utils import check_financebench, token_f1_score

def create_moonshot_client():
    load_dotenv()
    api_key = os.getenv("MOONSHOT_API_KEY")
    if not api_key:
        raise ValueError("MOONSHOT_API_KEY not found in environment. Check your .env file.")
    client = OpenAI(
        api_key=api_key,
        base_url="https://api.moonshot.ai/v1"
    )
    return client

def call_moonshot(client, messages, model="moonshot-v1-128k", temperature=0.0):
    PRICING = {
        "input": 0.60,
        "output": 2.50,
    }

    try:
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
        )

        text = response.choices[0].message.content
        input_tokens = response.usage.prompt_tokens
        output_tokens = response.usage.completion_tokens
        cost = (input_tokens / 1_000_000) * PRICING["input"] + \
               (output_tokens / 1_000_000) * PRICING["output"]

        return {
            "text": text,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cost": cost,
        }

    except Exception as e:
        print(f"API error: {e}")
        return {
            "text": None,
            "input_tokens": 0,
            "output_tokens": 0,
            "cost": 0.0,
            "error": str(e),
        }

def load_financebench(data_dir):
    filepath = Path(data_dir) / "data" / "financebench_open_source.jsonl"
    dataset = []

    with open(filepath, "r") as f:
        for line in f:
            record = json.loads(line)

            evidence_pages = []
            for item in record["evidence"]:
                evidence_pages.append(item["evidence_text_full_page"])
            context = "\n\n".join(evidence_pages)

            dataset.append({
                "id": record["financebench_id"],
                "question": record["question"],
                "context": context,
                "gold_answer": record["answer"],
                "question_type": record.get("question_type", "unknown"),
            })

    print(f"Loaded {len(dataset)} FinanceBench questions")
    return dataset

def format_financebench_prompt(item):
    prompt = f"""Context:
[START OF FILING] {item['context']} [END OF FILING]

Answer this question: {item['question']}""".strip()

    return [{"role": "user", "content": prompt}]

def load_longhealth(data_dir):
    filepath = Path(data_dir) / "data" / "benchmark_v5.json"

    with open(filepath, "r") as f:
        raw = json.load(f)

    letter_keys = ["answer_a", "answer_b", "answer_c", "answer_d", "answer_e"]
    letters = ["A", "B", "C", "D", "E"]

    dataset = []

    for patient_id in sorted(raw.keys()):
        patient = raw[patient_id]

        context_parts = []
        for text_key in sorted(patient["texts"].keys()):
            context_parts.append(patient["texts"][text_key])
        context = "\n\n".join(context_parts)

        for q in patient["questions"]:
            options = {}
            for i, key in enumerate(letter_keys):
                options[letters[i]] = q[key]

            gold_letter = "?"
            for i, key in enumerate(letter_keys):
                if q[key] == q["correct"]:
                    gold_letter = letters[i]
                    break

            q_num = str(q["No"]).zfill(2)
            item_id = f"{patient_id}_q{q_num}"

            dataset.append({
                "id": item_id,
                "question": q["question"],
                "context": context,
                "options": options,
                "gold_answer": gold_letter,
                "gold_answer_text": q["correct"],
            })

    print(f"Loaded {len(dataset)} LongHealth questions")
    return dataset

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

def load_qasper(data_dir):
    filepath = Path(data_dir) / "qasper-dev-v0.3.json"

    with open(filepath, "r") as f:
        raw = json.load(f)

    dataset = []

    for paper_id, paper in raw.items():
        sections = []
        for section in paper["full_text"]:
            section_name = section["section_name"]
            paragraphs = "\n".join(section["paragraphs"])
            sections.append(f"## {section_name}\n{paragraphs}")
        context = "\n\n".join(sections)

        for qa in paper["qas"]:
            question = qa["question"]
            question_id = qa["question_id"]       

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

            first_answer = qa["answers"][0]["answer"]
            if first_answer["unanswerable"]:
                gold_answer = "Unanswerable"
                answer_type = "unanswerable"
            elif first_answer["yes_no"] is not None:
                gold_answer = "Yes" if first_answer["yes_no"] else "No"
                answer_type = "boolean"
            elif first_answer["extractive_spans"]:
                gold_answer = ", ".join(first_answer["extractive_spans"])
                answer_type = "extractive"
            elif first_answer["free_form_answer"]:
                gold_answer = first_answer["free_form_answer"]
                answer_type = "abstractive"
            else:
                gold_answer = ""
                answer_type = "unknown"

            dataset.append({
                "id": question_id,
                "paper_id": paper_id,
                "question": question,
                "context": context,
                "gold_answer": gold_answer,
                "all_gold_answers": all_gold_answers,
                "answer_type": answer_type,
            })

    print(f"Loaded {len(dataset)} QASPER questions")
    return dataset

def format_qasper_prompt(item):
    prompt = f"""Based on the following research paper:

{item['context']}

Question: {item['question']}

If the question cannot be answered from the paper, respond with "Unanswerable".
If it is a yes/no question, respond with "Yes" or "No".
Otherwise, provide a concise answer using exact terms and phrases from the paper where possible.
""".strip()

    return [{"role": "user", "content": prompt}]

def run_benchmark(client, benchmark_name, dataset, output_dir, max_questions=None):
    format_fn = {
        "financebench": format_financebench_prompt,
        "longhealth": format_longhealth_prompt,
        "qasper": format_qasper_prompt,
    }[benchmark_name]

    output_path = Path(output_dir) / f"frontier_kimi_{benchmark_name}.json"

    completed_ids = set()
    predictions = []

    if output_path.exists():
        with open(output_path, "r") as f:
            existing = json.load(f)
        predictions = existing["predictions"]
        completed_ids = {p["id"] for p in predictions}
        print(f"Resuming: found {len(completed_ids)} completed questions")

    if max_questions is not None:
        dataset = dataset[:max_questions]

    total_cost = sum(p["cost"] for p in predictions)
    total_input = sum(p["input_tokens"] for p in predictions)
    total_output = sum(p["output_tokens"] for p in predictions)

    print(f"\nRunning {benchmark_name}: {len(dataset)} questions "
          f"({len(completed_ids)} already done)")

    for i, item in enumerate(tqdm(dataset, desc=benchmark_name)):
        if item["id"] in completed_ids:
            continue

        messages = format_fn(item)
        result = call_moonshot(client, messages)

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

        predictions.append(prediction)
        total_cost += result["cost"]
        total_input += result["input_tokens"]
        total_output += result["output_tokens"]

        output = {
            "model": "moonshot-v1-128k",
            "benchmark": benchmark_name,
            "timestamp": datetime.now().isoformat(),
            "num_questions": len(predictions),
            "total_input_tokens": total_input,
            "total_output_tokens": total_output,
            "total_cost_usd": round(total_cost, 4),
            "predictions": predictions,
        }
        with open(output_path, "w") as f:
            json.dump(output, f, indent=2)

        if (i + 1) % 50 == 0:
            print(f"\n  [{benchmark_name}] {i+1}/{len(dataset)} done | "
                  f"Cost so far: ${total_cost:.4f}")

    print(f"\n{benchmark_name} complete: {len(predictions)} questions | "
          f"${total_cost:.4f} | {total_input} in / {total_output} out tokens")

    return {
        "benchmark": benchmark_name,
        "num_questions": len(predictions),
        "total_cost": total_cost,
        "total_input_tokens": total_input,
        "total_output_tokens": total_output,
    }

def score_benchmark(benchmark_name, output_dir):
    output_path = Path(output_dir) / f"frontier_kimi_{benchmark_name}.json"

    if not output_path.exists():
        print(f"  No predictions file found at {output_path}. Run predictions first.")
        return None

    with open(output_path, "r") as f:
        data = json.load(f)

    predictions = data["predictions"]
    scores = []

    print(f"\n{'=' * 60}")
    print(f"  SCORING: {benchmark_name.upper()} ({len(predictions)} predictions)")
    print(f"{'=' * 60}\n")

    for i, pred in enumerate(predictions, start=1):
        predicted = pred["prediction"]
        gold = pred["gold_answer"]

        if predicted is None:
            scores.append(0)
            pred["score"] = 0
            print(f"  {i:<5} SKIP (API error)")
            continue

        if benchmark_name == "financebench":
            score, _ = check_financebench(predicted, gold, question=pred["question"])
            score_str = "CORRECT" if score else "WRONG"

        elif benchmark_name == "longhealth":
            match = re.search(r"\b([A-E])\b", predicted.strip().upper())
            if match and match.group(1) == gold.upper():
                score = 1
            else:
                gold_text = pred.get("gold_answer_text", "")
                if gold_text and gold_text.lower() in predicted.lower():
                    score = 1
                else:
                    score = 0
            score_str = "CORRECT" if score else "WRONG"

        elif benchmark_name == "qasper":
            all_golds = pred.get("all_gold_answers", [gold])
            score = max(token_f1_score(predicted, g) for g in all_golds)
            score_str = f"F1={score:.2f}"

        else:
            score = 0
            score_str = "???"

        scores.append(score)
        pred["score"] = round(score, 4)

        q_short = pred["question"][:50] + "..." if len(pred["question"]) > 50 else pred["question"]
        print(f"  {i:<5} {score_str:<12} {q_short}")

    n = len(scores)
    if benchmark_name == "qasper":
        metric_name = "Answer F1"
        metric_value = sum(scores) / n if n else 0
    else:
        metric_name = "Accuracy"
        metric_value = sum(scores) / n if n else 0

    correct_count = sum(1 for s in scores if s > 0)

    print(f"\n{'=' * 60}")
    print(f"  {benchmark_name.upper()} — {metric_name}: {metric_value * 100:.1f}%"
          f"  ({correct_count}/{n})")
    print(f"{'=' * 60}\n")

    scored_path = Path(output_dir) / f"frontier_kimi_{benchmark_name}_scored.json"
    data["scores"] = {
        "metric_name": metric_name,
        "metric_value": round(metric_value, 4),
        "metric_value_percent": round(metric_value * 100, 2),
        "num_correct": correct_count,
        "num_total": n,
    }
    data["predictions"] = predictions
    with open(scored_path, "w") as f:
        json.dump(data, f, indent=2)

    print(f"  Saved scored results to {scored_path}")

    return {
        "benchmark": benchmark_name,
        "metric_name": metric_name,
        "metric_value": metric_value,
        "correct": correct_count,
        "total": n,
    }

def main():
    parser = argparse.ArgumentParser(description="Run Kimi K2.5 frontier baseline")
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
    parser.add_argument("--score", action="store_true",
                        help="Score existing predictions instead of running the model")
    args = parser.parse_args()

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    if args.score:
        summaries = []
        for bench_name in args.benchmarks:
            summary = score_benchmark(bench_name, args.output_dir)
            if summary:
                summaries.append(summary)

        if summaries:
            print(f"\n{'=' * 60}")
            print("  GRAND TOTAL (Frontier Baseline)")
            print(f"{'=' * 60}")
            for s in summaries:
                print(f"  {s['benchmark']:15s} | {s['metric_name']:10s} "
                      f"{s['metric_value'] * 100:6.1f}% | {s['correct']}/{s['total']}")
            print(f"{'=' * 60}")
        return

    client = create_moonshot_client()

    loaders = {
        "financebench": lambda: load_financebench(f"{args.data_dir}/financebench"),
        "longhealth": lambda: load_longhealth(f"{args.data_dir}/longhealth"),
        "qasper": lambda: load_qasper(f"{args.data_dir}/qasper"),
    }

    summaries = []

    for bench_name in args.benchmarks:
        print(f"\n{'='*60}")
        print(f"  BENCHMARK: {bench_name.upper()}")
        print(f"{'='*60}")

        dataset = loaders[bench_name]()

        summary = run_benchmark(
            client=client,
            benchmark_name=bench_name,
            dataset=dataset,
            output_dir=args.output_dir,
            max_questions=args.max_questions,
        )
        summaries.append(summary)

    print(f"\n{'='*60}")
    print("  GRAND TOTAL")
    print(f"{'='*60}")
    grand_cost = sum(s["total_cost"] for s in summaries)
    grand_questions = sum(s["num_questions"] for s in summaries)
    for s in summaries:
        print(f"  {s['benchmark']:15s} | {s['num_questions']:4d} Qs | ${s['total_cost']:.4f}")
    print(f"  {'TOTAL':15s} | {grand_questions:4d} Qs | ${grand_cost:.4f}")

if __name__ == "__main__":
    main()
