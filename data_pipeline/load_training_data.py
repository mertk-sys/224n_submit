import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


_BASE_DIR = Path(__file__).resolve().parent.parent
_DATA_DIR = _BASE_DIR / "data"
_FINANCEBENCH_PATH = _DATA_DIR / "financebench" / "data" / "financebench_open_source.jsonl"
_QASPER_TRAIN_PATH = _DATA_DIR / "qasper" / "qasper-train-v0.3.json"
_LONGHEALTH_PATH = _DATA_DIR / "longhealth" / "data" / "benchmark_v5.json"


def load_financebench_train(
    train_size: int = 100,
    max_examples: Optional[int] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    all_examples = []
    with open(_FINANCEBENCH_PATH) as f:
        for line in f:
            row = json.loads(line)
            evidence_parts = []
            if row.get("evidence"):
                for item in row["evidence"]:
                    page_text = item.get("evidence_text_full_page",
                                         item.get("evidence_text", ""))
                    evidence_parts.append(page_text)
            document = "\n\n===SECTION===\n\n".join(evidence_parts)

            all_examples.append({
                "id": row["financebench_id"],
                "question": row["question"],
                "document": document,
                "gold_answer": row["answer"],
                "benchmark": "financebench",
            })

    train = all_examples[:train_size]
    eval_set = all_examples[train_size:]

    if max_examples:
        train = train[:max_examples]

    print(f"  Loaded FinanceBench: {len(train)} train, {len(eval_set)} eval "
          f"(from {len(all_examples)} total)")
    return train, eval_set


def load_docfinqa(max_examples: Optional[int] = None) -> List[Dict[str, Any]]:
    from huggingface_hub import hf_hub_download

    json_path = hf_hub_download(
        repo_id="kensho/DocFinQA",
        filename="train.json",
        repo_type="dataset",
    )

    print(f"  Loading DocFinQA from {json_path}...")
    with open(json_path) as f:
        data = json.load(f)

    examples = []
    for i, row in enumerate(data):
        if max_examples and i >= max_examples:
            break
        examples.append({
            "id": f"docfinqa_{i}",
            "question": row["Question"],
            "document": row["Context"],
            "gold_answer": row["Answer"],
            "benchmark": "financebench",
        })

    print(f"  Loaded {len(examples)} DocFinQA examples")
    return examples


def load_qasper_train(max_examples: Optional[int] = None) -> List[Dict[str, Any]]:
    with open(_QASPER_TRAIN_PATH) as f:
        data = json.load(f)

    examples = []
    for paper_id, paper in data.items():
        parts = [paper.get("abstract", "")]
        for sec in paper.get("full_text", []):
            heading = sec.get("section_name", "")
            body = "\n".join(sec.get("paragraphs", []))
            parts.append(f"{heading}\n{body}" if heading else body)
        full_paper = "\n\n".join(parts)

        for qa in paper.get("qas", []):
            gold_answers = []
            for ann in qa.get("answers", []):
                ans = ann["answer"]
                if ans.get("unanswerable"):
                    gold_answers.append("Unanswerable")
                elif ans.get("extractive_spans"):
                    gold_answers.append(", ".join(ans["extractive_spans"]))
                elif ans.get("free_form_answer"):
                    gold_answers.append(ans["free_form_answer"])
                elif ans.get("yes_no") is not None:
                    gold_answers.append("Yes" if ans["yes_no"] else "No")

            examples.append({
                "id": qa.get("question_id", f"{paper_id}_{len(examples)}"),
                "question": qa["question"],
                "document": full_paper,
                "gold_answers": gold_answers,
                "gold_answer": gold_answers[0] if gold_answers else "",
                "benchmark": "qasper",
            })

            if max_examples and len(examples) >= max_examples:
                return examples

    return examples


def load_longhealth_train(
    held_out_patients: int = 5,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    with open(_LONGHEALTH_PATH) as f:
        data = json.load(f)

    patient_ids = sorted(data.keys())
    train_ids = patient_ids[:-held_out_patients]
    eval_ids = patient_ids[-held_out_patients:]

    def _build_examples(pids: List[str]) -> List[Dict[str, Any]]:
        examples = []
        for pid in pids:
            patient = data[pid]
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
                    "id": f"{pid}_q{i}",
                    "question": q["question"],
                    "document": all_texts,
                    "gold_answer": q["correct"],
                    "options_map": options_map,
                    "benchmark": "longhealth",
                })
        return examples

    return _build_examples(train_ids), _build_examples(eval_ids)
