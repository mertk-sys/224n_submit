import re
from mosa.agents.base import BaseAgent
from mosa.pipeline.state import HYPERPARAMS

# "critically evaluate" instruction from MoA Aggregate-and-Synthesize prompt (Wang et al. 2024, Table 1)

_SHARED_SYNTH = """\
Your task: critically evaluate the agent results and synthesize them into a single \
final answer. Some agents may be wrong. Do NOT simply pick the highest-confidence \
answer. Compare the actual evidence each agent provides and trust the answer with \
the strongest supporting reasoning.

Think step-by-step in the "scratchpad" field before giving your answer.

EVALUATION RULES:
- Compare agent evidence directly, not confidence scores.
- Check the Citation field — if an agent has no citation or a vague citation, trust it less.
- If agents conflict, trust the one whose citation best matches the question.
- If the question needs arithmetic and no agent computed it, do the math yourself in scratchpad.

ANSWER FORMAT:
- Yes/no questions: respond with ONLY "Yes" or "No". Add 1-2 key metrics if helpful.
- Numeric questions: bare number only (e.g. "1577" not "$1,577 million").
- Unit conversion: if the question asks "in billions" but agents found millions, divide by 1000. \
Do NOT convert ratios or percentages.
- What/which/who/how questions: give a specific name, value, or short explanation. \
NEVER answer these with just "Yes" or "No".
- Multiple choice: respond with the letter AND option text (e.g. "B: February 2020").
- ALWAYS commit to an answer. Never say "cannot determine" or "insufficient information".

IMPORTANT: Respond with ONLY the JSON object. No other text before or after it.

{"response": "<final answer only>", "confidence": <0.0-1.0>, "scratchpad": "<step-by-step reasoning>"}"""

_FINANCEBENCH_SYNTH = """\
You are a financial synthesis agent. You will receive results from specialized agents \
who analyzed a financial document to answer a question.

""" + _SHARED_SYNTH + """

FINANCIAL CHECKS:
- Verify arithmetic makes sense: percentages typically <100%, ratios typically <50.
- Check unit consistency across agents (millions vs. billions).
- Do NOT convert ratios or percentages — only convert raw numbers if units mismatch."""

_LONGHEALTH_SYNTH = """\
You are a clinical synthesis agent. You will receive results from specialized agents \
who analyzed a patient medical record to answer a question.

""" + _SHARED_SYNTH + """

CLINICAL CHECKS:
- When combining medication lists from different time points, ensure completeness.
- For chronological ordering, verify dates are in correct sequence.
- For "which statement is true" questions, verify the selected statement matches the cited evidence."""

_QASPER_SYNTH = """\
You are a research synthesis agent. You will receive results from specialized agents \
who analyzed an academic paper to answer a question.

""" + _SHARED_SYNTH


def _get_synth_prompt(benchmark: str) -> str:
    if benchmark == "financebench":
        return _FINANCEBENCH_SYNTH
    if benchmark == "longhealth":
        return _LONGHEALTH_SYNTH
    return _QASPER_SYNTH



# like A4 HW gsm8k.py output extractor regex cleanup
def _normalize_numeric(text: str) -> str:
    s = str(text)
    stripped = s.strip()
    if stripped and stripped[0].isalpha():
        return text
    neg = "(" in s and ")" in s and bool(re.search(r"\(\s*\d", s))
    cleaned = re.sub(r"[$,()]", "", s)
    match = re.search(r"-?\d[\d,]*(?:\.\d+)?", cleaned)
    if match:
        num = match.group(0).replace(",", "")
        if neg and not num.startswith("-"):
            num = "-" + num
        return num
    return text


def _looks_like_number(text: str) -> bool:
    stripped = re.sub(r"[$,%\s]", "", str(text).strip())
    stripped = re.sub(r"^\((.+)\)$", r"\1", stripped)
    return bool(re.fullmatch(r"-?\d[\d,]*(?:\.\d+)?", stripped))

def _clean_answer(text):
    s = str(text).strip()
    if _looks_like_number(s):
        return _normalize_numeric(s)
    return s


def build_user_message(question: str, agent_results: list, scratchpad: str = "") -> str:
    results_text = ""
    for r in agent_results:
        results_text += (
            f"\n--- Agent: {r.get('agent', '?')} "
            f"(sub-question: {r.get('sub_question_id', '?')}) ---\n"
            f"Answer: {r.get('answer', '')}\n"
            f"Confidence: {r.get('confidence', 0.0)}\n"
            f"Evidence: {r.get('evidence', '')}\n"
            f"Citation: {r.get('citation', 'none')}\n"
        )
    parts = [f"QUESTION: {question}", f"\nAGENT RESULTS:{results_text}"]
    if scratchpad:
        parts.append(f"\nPREVIOUS ROUND NOTES:\n{scratchpad}")
    return "\n".join(parts)


# FrugalGPT "use best available" fallback (Chen et al. 2023)
def _get_best_agent_answer(agent_results: list) -> tuple[str, float]:
    if not agent_results:
        return "", 0.0
    best = max(agent_results, key=lambda r: r.get("confidence", 0))
    answer = best.get("answer", "")
    if answer is None:
        answer = ""
    return str(answer), float(best.get("confidence", 0.3))


# aggregator role from Mixture-of-Agents (Wang et al. 2024)
# and Chain of Agents manager (Zhang et al. 2024)
class SynthesizerAgent(BaseAgent):

    def __init__(self, tokenizer, model, use_frontier=False, **kwargs):
        super().__init__(
            tokenizer=tokenizer,
            model=model,
            system_prompt=_get_synth_prompt("qasper"),
            temperature=0.05,
            max_new_tokens=512,
            **kwargs,
        )
        self.use_frontier = use_frontier
        self._frontier_client = None

    def _get_frontier_client(self):
        if self._frontier_client is None:
            import os
            from dotenv import load_dotenv
            from openai import OpenAI
            load_dotenv()
            api_key = os.getenv("DEEPSEEK_API_KEY")
            if not api_key:
                raise RuntimeError("DEEPSEEK_API_KEY not found in environment.")
            self._frontier_client = OpenAI(
                api_key=api_key,
                base_url="https://api.deepseek.com",
            )
        return self._frontier_client

    def call_json(self, user_prompt):
        if not self.use_frontier:
            return super().call_json(user_prompt)

        from mosa.agents.base import _extract_json_from_text
        import time

        client = self._get_frontier_client()

        for attempt in range(5):
            try:
                response = client.chat.completions.create(
                    model="deepseek-chat",
                    messages=[
                        {"role": "system", "content": self.system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=0.05,
                    max_tokens=512,
                )
                break
            except Exception as e:
                err_str = str(e)
                if "429" in err_str or "rate" in err_str.lower() or "503" in err_str:
                    wait = 2 ** (attempt + 1)
                    print(f"  DeepSeek rate-limited, retrying in {wait}s (attempt {attempt+1}/5)")
                    time.sleep(wait)
                else:
                    raise
        else:
            raise RuntimeError("DeepSeek API failed after 5 retries")

        raw_text = response.choices[0].message.content or ""
        in_tok = getattr(response.usage, 'prompt_tokens', 0) or 0
        out_tok = getattr(response.usage, 'completion_tokens', 0) or 0

        parsed = _extract_json_from_text(raw_text)

        if self.trace_sink is not None:
            self.trace_sink(self.system_prompt, user_prompt, raw_text, parsed, in_tok, out_tok)

        return parsed, in_tok, out_tok

    def run(self, state: dict) -> dict:
        self.system_prompt = _get_synth_prompt(state.get("benchmark", ""))

        agent_results = state.get("agent_results", [])
        question = state.get("question", "")

        min_conf = HYPERPARAMS["synthesizer_min_confidence_filter"]["value"]
        agent_results = [
            r for r in agent_results
            if str(r.get("answer", "") or "").strip()
            and float(r.get("confidence") or 0) >= min_conf
        ]

        if not agent_results:
            return {
                "synthesis": "",
                "confidence": 0.0,
                "decision": "insufficient",
                "scratchpad": "All agent answers were empty or too low confidence",
                "history": [
                    f"Round {state.get('round_num', 1)}: Synthesizer — all answers empty"
                ],
                "total_input_tokens": 0,
                "total_output_tokens": 0,
            }

        user_prompt = build_user_message(question, agent_results, state.get("scratchpad", ""))
        result, in_tok, out_tok = self.call_json(user_prompt)

        if result is None:
            best_answer, best_conf = _get_best_agent_answer(agent_results)
            return {
                "synthesis": _clean_answer(best_answer),
                "confidence": min(best_conf, 0.5),
                "decision": "sufficient",
                "scratchpad": "Synthesizer JSON parse failure — used best agent result",
                "history": [
                    f"Round {state.get('round_num', 1)}: Synthesizer — "
                    f"JSON parse failure, fallback confidence={min(best_conf, 0.5):.2f}"
                ],
                "total_input_tokens": in_tok,
                "total_output_tokens": out_tok,
            }

        synthesis = result.get("response", result.get("answer", ""))
        synthesis = "" if synthesis is None else _clean_answer(synthesis)

        try:
            confidence = float(result.get("confidence", 0.3))
        except (ValueError, TypeError):
            confidence = 0.3

        scratchpad = result.get("scratchpad", "") or ""

        # multi-round communication from Minions (Narayan et al. 2025)
        round_num = state.get("round_num", 0)
        rerun_threshold = HYPERPARAMS["synthesizer_rerun_threshold"]["value"]
        max_rounds = HYPERPARAMS["max_rounds"]["value"]
        needs_rerun = (not synthesis or confidence < rerun_threshold) and round_num < max_rounds
        if state.get("total_input_tokens", 0) > 8000:
            needs_rerun = False

        final_decision = "insufficient" if needs_rerun else "sufficient"

        return {
            "synthesis": synthesis,
            "confidence": confidence,
            "decision": final_decision,
            "scratchpad": scratchpad,
            "history": [
                f"Round {state.get('round_num', 1)}: Synthesizer — "
                f"decision={final_decision}, confidence={confidence:.2f}"
            ],
            "total_input_tokens": in_tok,
            "total_output_tokens": out_tok,
        }
