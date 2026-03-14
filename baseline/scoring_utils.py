import os
import re
import string
from collections import Counter
from dotenv import load_dotenv

from openai import OpenAI

_judge_client = None
JUDGE_MODEL = "deepseek-chat"
CORRECT_TAG = "<CORRECT>"
INCORRECT_TAG = "<INCORRECT>"


def _get_judge_client():
    global _judge_client
    if _judge_client is None:
        load_dotenv()
        api_key = os.getenv("DEEPSEEK_API_KEY")
        if not api_key:
            raise RuntimeError("DEEPSEEK_API_KEY not found in environment.")
        _judge_client = OpenAI(
            api_key=api_key,
            base_url="https://api.deepseek.com",
        )
    return _judge_client


# like A4 HW LLM-as-judge evaluation pattern
def llm_judge_template(predicted: str, gold: str, question: str = "") -> str:
    question_block = f"Question: {question}\n\n" if question else ""

    prompt = f"""You are an expert financial evaluator. Decide whether the Predicted Answer is correct by comparing it to the Gold Standard Answer.

Rules (from FinanceBench evaluation criteria):
1. Numerical Equivalence: Ignore formatting. "$1,577 million", "1577", "1.577 billion" are all equivalent.  Small rounding differences (e.g. 23.5% vs 23.48%) are acceptable.
2. Core Correctness: The Predicted Answer is CORRECT if it reaches the same factual conclusion as the Gold Answer — even if shorter, less detailed, or differently worded.  A terse answer ("Yes", "No", "Consumer", "8.74") is CORRECT when it matches the Gold Answer's core fact.
3. Different-but-Valid: Accept answers that are substantively different in wording but convey the same information.
4. Unit Context: Use the Question to understand what units/format the answer should be in. If the question asks "in millions" and the predicted answer says "1,577 million" while the gold says "$1577.00", these are equivalent.
5. INCORRECT only if: the predicted value/entity/direction is factually wrong, OR the predicted reasoning explicitly contradicts the gold evidence.

{question_block}Gold Standard Answer: {gold}
Predicted Answer: {predicted}

Briefly explain your reasoning, then output your final verdict on the last line as exactly {CORRECT_TAG} or {INCORRECT_TAG}."""
    return prompt.strip()


def extract_llm_judge_preference(judge_output: str) -> int:
    import unicodedata
    text = unicodedata.normalize("NFKC", judge_output).upper()

    has_correct = CORRECT_TAG in text
    has_incorrect = INCORRECT_TAG in text

    if has_correct and not has_incorrect:
        return 1
    if has_incorrect:
        return 0

    if re.search(r'\bCORRECT\b', text) and not re.search(r'\bINCORRECT\b', text):
        return 1
    if re.search(r'\bINCORRECT\b', text):
        return 0

    print(f"\n  [Judge Warning]: No valid tag found. Defaulting to 0.\n  Output: {judge_output}")
    return 0


def check_financebench(predicted: str, gold: str, question: str = "", max_retries: int = 5):
    prompt = llm_judge_template(predicted, gold, question=question)

    for attempt in range(max_retries + 1):
        try:
            response = _get_judge_client().chat.completions.create(
                model=JUDGE_MODEL,
                messages=[
                    {"role": "system", "content": "You are an expert financial evaluator."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.0,
                max_tokens=2048,
            )
            text = response.choices[0].message.content or ""
            score = extract_llm_judge_preference(text)
            return score, text
        except Exception as e:
            if attempt < max_retries:
                import time
                wait = 2 ** (attempt + 1)
                print(f"\n  [Judge API Error, retrying in {wait}s]: {e}")
                time.sleep(wait)
                continue
            print(f"\n  [Judge API Error]: {e}")
            return 0, f"[Judge API Error]: {e}"


# from SQuAD v1.1 official evaluation script
def normalize_answer(s: str) -> str:
    def remove_articles(text):
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text):
        return " ".join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s))))


# token F1 from SQuAD v1.1 eval
def token_f1_score(prediction: str, ground_truth: str) -> float:
    pred_tokens = normalize_answer(prediction).split()
    gold_tokens = normalize_answer(ground_truth).split()
    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)
    return (2 * precision * recall) / (precision + recall)
