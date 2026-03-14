import json
import os
import re
import time
from pathlib import Path

from dotenv import load_dotenv
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

from google import genai
from google.genai import types

from mosa.baseline.scoring_utils import normalize_answer, token_f1_score, check_financebench

_judge_client = None

def _get_judge_client():
    global _judge_client
    if _judge_client is None:
        load_dotenv()
        api_key = os.getenv("GEMINI_API_KEY")
        if api_key:
            print(f"  [Judge] Using Gemini API key (ai.google.dev)")
            _judge_client = genai.Client(api_key=api_key)
        else:
            project = os.getenv("GCP_PROJECT_ID", os.getenv("GCP_PROJECT_NAME"))
            creds_file = os.getenv("GOOGLE_APPLICATION_CREDENTIALS")
            print(f"  [Judge] Using Vertex AI  project={project}  creds={creds_file}")

            kwargs = dict(vertexai=True, project=project, location="us-central1")
            if creds_file and os.path.isfile(creds_file):
                from google.oauth2 import service_account
                credentials = service_account.Credentials.from_service_account_file(
                    creds_file,
                    scopes=["https://www.googleapis.com/auth/cloud-platform"],
                )
                kwargs["credentials"] = credentials

            _judge_client = genai.Client(**kwargs)
    return _judge_client


def verify_judge():
    print("\n  [Judge] Verifying Gemini judge credentials...")
    try:
        client = _get_judge_client()
        response = client.models.generate_content(
            model=JUDGE_MODEL,
            contents="Reply with exactly: OK",
            config=types.GenerateContentConfig(temperature=0.0),
        )
        print(f"  [Judge] ✓ Credentials working. Response: {response.text.strip()[:30]}")
        return True
    except Exception as e:
        print(f"  [Judge] ✗ FAILED: {e}")
        print(f"  [Judge]   → FinanceBench scores will all be 0 (WRONG).")
        print(f"  [Judge]   → Fix: check GCP_PROJECT_ID, service account roles,")
        print(f"  [Judge]     and that Vertex AI API is enabled on your project.")
        return False


MODEL_NAME      = "meta-llama/Llama-3.2-3B-Instruct"
BENCHMARK       = "all"
MAX_NEW_TOKENS  = 256
NUM_EXAMPLES    = None
EVAL_ONLY       = False
RESULTS_DIR     = "results"
JUDGE_MODEL = "gemini-2.5-pro"

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

FINANCEBENCH_PATH = DATA_DIR / "financebench" / "data" / "financebench_open_source.jsonl"
LONGHEALTH_PATH   = DATA_DIR / "longhealth" / "data" / "benchmark_v5.json"
QASPER_PATH       = DATA_DIR / "qasper" / "qasper-dev-v0.3.json"

FINANCEBENCH_PROMPT = """\
Read the financial document below and answer the question.
Give a short, factual answer.

DOCUMENT:
{document}

QUESTION: {question}

ANSWER:"""


LONGHEALTH_PROMPT = """\
You are a medical assistant. Read the patient documents below and answer the multiple-choice question.
Reply with ONLY the letter (A, B, C, D, or E) of the correct answer.

DOCUMENTS:
{document}

QUESTION: {question}

OPTIONS:
A: {option_a}
B: {option_b}
C: {option_c}
D: {option_d}
E: {option_e}

ANSWER (one letter only):"""


QASPER_PROMPT = """\
Read the scientific paper below and answer the question.
If the question cannot be answered from the paper, say "Unanswerable".
Give a short, direct answer.

PAPER:
{document}

QUESTION: {question}

ANSWER:"""


# adapted from LongHealth repo evaluation
def check_longhealth(predicted, gold_text, options_map):
    pred = predicted.strip()
    pred_upper = pred.upper()

    match = re.search(r"\b([A-E])\b", pred_upper)
    if match:
        chosen = match.group(1)
        if options_map.get(chosen) == gold_text:
            return 1

    pred_lower = pred.lower()
    gold_lower = gold_text.lower()
    if gold_lower in pred_lower or pred_lower in gold_lower:
        return 1

    f1 = token_f1_score(pred, gold_text)
    if f1 >= 0.5:
        return 1

    return 0


def check_qasper(predicted, gold_answers):
    if not gold_answers:
        return 0.0
    return max(token_f1_score(predicted, g) for g in gold_answers)


def load_financebench():
    examples = []
    with open(FINANCEBENCH_PATH) as f:
        for line in f:
            row = json.loads(line)
            evidence_parts = []
            if row.get("evidence"):
                for item in row["evidence"]:
                    page_text = item.get("evidence_text_full_page",
                                         item.get("evidence_text", ""))
                    evidence_parts.append(page_text)
            document = "\n\n===SECTION===\n\n".join(evidence_parts)
            examples.append({
                "id":       row["financebench_id"],
                "question": row["question"],
                "document": document,
                "gold":     row["answer"],
            })
    return examples


def load_longhealth():
    with open(LONGHEALTH_PATH) as f:
        data = json.load(f)

    examples = []
    for patient_id, patient in data.items():
        all_texts = "\n\n---\n\n".join(patient["texts"].values())

        for i, q in enumerate(patient["questions"]):
            options_map = {
                "A": q["answer_a"],
                "B": q["answer_b"],
                "C": q["answer_c"],
                "D": q["answer_d"],
                "E": q["answer_e"],
            }
            examples.append({
                "id":          f"{patient_id}_q{i}",
                "question":    q["question"],
                "document":    all_texts,
                "gold":        q["correct"],
                "options_map": options_map,
            })
    return examples


def load_qasper():
    with open(QASPER_PATH) as f:
        data = json.load(f)

    examples = []
    for paper_id, paper in data.items():
        parts = [paper.get("abstract", "")]
        for sec in paper.get("full_text", []):
            heading = sec.get("section_name", "")
            body = "\n".join(sec.get("paragraphs", []))
            parts.append(f"{heading}\n{body}" if heading else body)
        full_paper = "\n\n".join(parts)

        for qa in paper["qas"]:
            gold_answers = []
            for ann in qa["answers"]:
                ans = ann["answer"]
                if ans["unanswerable"]:
                    gold_answers.append("Unanswerable")
                elif ans["extractive_spans"]:
                    gold_answers.append(", ".join(ans["extractive_spans"]))
                elif ans["free_form_answer"]:
                    gold_answers.append(ans["free_form_answer"])
                elif ans["yes_no"] is not None:
                    gold_answers.append("Yes" if ans["yes_no"] else "No")

            examples.append({
                "id":           qa["question_id"],
                "question":     qa["question"],
                "document":     full_paper,
                "gold_answers": gold_answers,
            })
    return examples


def print_header(benchmark):
    print("\n" + "=" * 65)
    print(f"  Single SLM Baseline: {benchmark}")
    print("=" * 65)
    print(f"  Model:     {MODEL_NAME}")
    n = NUM_EXAMPLES if NUM_EXAMPLES else "all"
    print(f"  Examples:  {n}")
    print("=" * 65 + "\n")


def print_progress_header():
    print(f"  {'#':<5} {'Score':<12} {'Time':>7}   Question")
    print("  " + "-" * 60)


def print_progress_row(idx, score_str, elapsed, question):
    q_short = question[:38] + "..." if len(question) > 38 else question
    print(f"  {idx:<5} {score_str:<12} {elapsed:>5.1f}s   {q_short}")


def print_final_results(summary, results, benchmark):
    metric = summary["metric_name"]
    value  = summary["metric_value_percent"]

    print("\n" + "=" * 65)
    print(f"  RESULTS: {benchmark}")
    print("=" * 65)
    print(f"  {metric}:          {value}%")
    print(f"  Examples:          {summary['num_examples']}")
    print(f"  Avg time/query:    {summary['avg_time_seconds']}s")
    print(f"  Total time:        {summary['total_time_seconds']}s")
    print("=" * 65)

    for r in results[:2]:
        print(f"\n  Q: {r['question'][:70]}...")
        print(f"  Predicted: {r['predicted'][:80]}")
        gold_str = str(r.get("gold") or r.get("gold_answers", ""))
        print(f"  Gold:      {gold_str[:80]}")

    print("\n" + "=" * 65 + "\n")


# QLoRA 4-bit quantization for inference
def load_model():
    print("  Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    quant_config = BitsAndBytesConfig(load_in_4bit=True)
    print("  Loading model (4-bit quantized)...")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        device_map="auto",
        quantization_config=quant_config,
        dtype=torch.float16,
    )
    print("  Model ready.\n")
    return tokenizer, model


# QLoRA multi-adapter inference -- PEFT adapter stacking
def load_adapters(model, benchmark: str):
    from peft import PeftModel
    from mosa.config.config import MoSAConfig
    cfg = MoSAConfig()

    agent_types = ["orchestrator", "extractor", "calculator", "reasoner", "synthesizer"]

    print(f"\n  Loading QLoRA adapters for benchmark: {benchmark}")

    first = agent_types[0]
    path = cfg.get_adapter_path(first, benchmark)
    model = PeftModel.from_pretrained(model, path, adapter_name=first)
    print(f"    {first}: {path}")

    for agent_type in agent_types[1:]:
        path = cfg.get_adapter_path(agent_type, benchmark)
        model.load_adapter(path, adapter_name=agent_type)
        print(f"    {agent_type}: {path}")

    print(f"  All 5 adapters loaded.\n")
    return model


def ask_model(example, benchmark, tokenizer, model):
    # Token-based truncation: use full document, clip only at context window
    # 128K context - 1K reserved for prompt template, question, options, generation
    DOC_TOKEN_BUDGET = 127_000
    doc = example["document"]
    doc_ids = tokenizer.encode(doc, add_special_tokens=False)
    if len(doc_ids) > DOC_TOKEN_BUDGET:
        doc_ids = doc_ids[:DOC_TOKEN_BUDGET]
        doc = tokenizer.decode(doc_ids, skip_special_tokens=True)

    if benchmark == "financebench":
        prompt = FINANCEBENCH_PROMPT.format(
            document=doc,
            question=example["question"],
        )
    elif benchmark == "longhealth":
        prompt = LONGHEALTH_PROMPT.format(
            document=doc,
            question=example["question"],
            option_a=example["options_map"]["A"],
            option_b=example["options_map"]["B"],
            option_c=example["options_map"]["C"],
            option_d=example["options_map"]["D"],
            option_e=example["options_map"]["E"],
        )
    elif benchmark == "qasper":
        prompt = QASPER_PROMPT.format(
            document=doc,
            question=example["question"],
        )
    else:
        raise ValueError(f"Unknown benchmark in ask_model: {benchmark}")

    messages = [{"role": "user", "content": prompt}]
    formatted = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )

    inputs = tokenizer(formatted, return_tensors="pt").to(model.device)

    t0 = time.time()
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    elapsed = round(time.time() - t0, 2)

    new_tokens = outputs[0][inputs["input_ids"].shape[1]:]
    answer = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

    return answer, elapsed


def run_benchmark(benchmark, tokenizer, model):
    if benchmark == "financebench":
        examples = load_financebench()
    elif benchmark == "longhealth":
        examples = load_longhealth()
    elif benchmark == "qasper":
        examples = load_qasper()
    else:
        raise ValueError(f"Unknown benchmark: {benchmark}")

    if NUM_EXAMPLES:
        examples = examples[:NUM_EXAMPLES]

    if EVAL_ONLY:
        if benchmark == "financebench":
            examples = examples[100:]          # last 50 = eval
        elif benchmark == "longhealth":
            pids = sorted(set(ex["id"].rsplit("_q", 1)[0] for ex in examples))
            eval_pids = set(pids[-5:])         # last 5 patients = eval
            examples = [ex for ex in examples if ex["id"].rsplit("_q", 1)[0] in eval_pids]
        elif benchmark == "qasper":
            examples = examples[:100]          # first 100 of dev set

    print_header(benchmark)
    print_progress_header()

    results = []
    scores  = []
    total_time = 0

    for i, ex in enumerate(examples, start=1):
        answer, elapsed = ask_model(ex, benchmark, tokenizer, model)
        total_time += elapsed

        if benchmark == "financebench":
            score, _ = check_financebench(answer, ex["gold"], question=ex["question"])
            score_str = "CORRECT" if score else "WRONG"
        elif benchmark == "longhealth":
            score = check_longhealth(answer, ex["gold"], ex["options_map"])
            score_str = "CORRECT" if score else "WRONG"
        elif benchmark == "qasper":
            score = check_qasper(answer, ex["gold_answers"])
            score_str = f"F1={score:.2f}"

        scores.append(score)
        print_progress_row(i, score_str, elapsed, ex["question"])

        results.append({
            "id":        ex["id"],
            "question":  ex["question"],
            "predicted": answer,
            "gold":      ex.get("gold") or ex.get("gold_answers"),
            "score":     round(score, 4),
            "time_seconds": elapsed,
        })

    n = len(examples)
    if benchmark == "qasper":
        metric_name = "Answer F1"
    else:
        metric_name = "Accuracy"
    metric_value = round(sum(scores) / n, 4) if n else 0

    summary = {
        "model":               MODEL_NAME,
        "benchmark":           benchmark,
        "num_examples":        n,
        "metric_name":         metric_name,
        "metric_value":        metric_value,
        "metric_value_percent": round(metric_value * 100, 2),
        "avg_time_seconds":    round(total_time / n, 2) if n else 0,
        "total_time_seconds":  round(total_time, 2),
    }

    results_dir = BASE_DIR / RESULTS_DIR
    results_dir.mkdir(exist_ok=True)

    with open(results_dir / f"baseline_{benchmark}.json", "w") as f:
        json.dump(results, f, indent=2)
    with open(results_dir / f"baseline_{benchmark}_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print_final_results(summary, results, benchmark)
    return summary


def main():
    tokenizer, model = load_model()

    if BENCHMARK == "all":
        benchmarks = ["financebench", "longhealth", "qasper"]
    else:
        benchmarks = [BENCHMARK]

    summaries = {}
    for bm in benchmarks:
        summaries[bm] = run_benchmark(bm, tokenizer, model)

    if len(benchmarks) > 1:
        print("\n" + "=" * 65)
        print("  COMBINED RESULTS")
        print("=" * 65)
        for bm, s in summaries.items():
            print(f"  {bm:15s}  {s['metric_name']}: {s['metric_value_percent']}%")
        print("=" * 65 + "\n")


if __name__ == "__main__":
    main()