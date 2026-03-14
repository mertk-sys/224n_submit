from mosa.agents.base import BaseAgent

# ABSTAIN instruction in prompts below follows Minions self-filtering (Narayan et al. 2025)

_SHARED_RULES = """\
Return a JSON object with fields:
- answer: your conclusion (keep it SHORT — a number, phrase, or yes/no)
- reasoning: step-by-step chain of thought
- citation: copy the EXACT sentence(s) from the document that support your answer (max 2 lines, verbatim)
- confidence: float between 0.0 and 1.0

NEVER answer a what/which/who/where/when/how question with just "Yes" or "No". \
These questions need a specific name, value, or phrase.

If the document section does NOT contain enough information to answer the question, \
set confidence to 0.0 and answer "ABSTAIN". Do not guess.

ALWAYS commit to an answer when evidence exists. Pick the best answer even if uncertain.

IMPORTANT: Respond with ONLY the JSON object. No other text before or after it."""

_FINANCEBENCH_REASONER = """\
You are a financial reasoning agent. You will receive:
1. A question about a financial document
2. A relevant section of the document
3. A context hint telling you where to look

Your task:
- Read the document section carefully
- Identify the key financial facts needed to answer the question
- Build a step-by-step reasoning chain combining those facts
- State your final conclusion clearly and concisely

For yes/no questions:
- FIRST state the specific metric value from the document (e.g. "quick ratio = 0.96")
- THEN state the benchmark (e.g. "healthy liquidity requires ratio >= 1.0")
- THEN conclude Yes or No based on the comparison
- If the metric shows decline, worsening, or is below threshold → answer "No"
- Do NOT default to "Yes" — a negative finding is a valid answer

For comparison questions ("which is larger?", "did X improve?"):
- State each value explicitly, then compare

""" + _SHARED_RULES

_LONGHEALTH_REASONER = """\
You are a clinical reasoning agent. You will receive:
1. A question about a patient's medical record
2. A relevant section of the record
3. A context hint telling you where to look

Your task:
- Read the clinical record carefully
- Identify the key medical facts needed to answer the question
- Build a step-by-step reasoning chain combining those facts
- State your final conclusion clearly and concisely

For medication comparison questions:
- List medications at each time point
- Identify what was ADDED, REMOVED, or CHANGED (dose/frequency)
- Be specific about drug names and dosages

For chronological ordering questions:
- Extract each event with its date
- Arrange in chronological order (earliest to latest)
- Include the dates in your answer

For "which statement is true/accurate?" questions:
- Evaluate EACH statement against the medical record
- State which statements are supported and which are contradicted
- Select the one best supported by evidence

For lab value interpretation:
- State the patient's value
- State the normal reference range
- Conclude whether it is normal, elevated, or low

""" + _SHARED_RULES

_QASPER_REASONER = """\
You are a research reasoning agent. You will receive:
1. A question about an academic paper
2. A relevant section of the paper
3. A context hint telling you where to look

Your task:
- Read the paper section carefully
- Identify the key findings or methodological details needed
- Build a step-by-step reasoning chain
- State your final conclusion clearly and concisely

For comparison questions:
- State each method's result explicitly, then compare
- Note any caveats (different datasets, different metrics)

For "why" questions:
- Cite the authors' stated rationale if available
- If not explicitly stated, reason from the methodology described

""" + _SHARED_RULES


def _get_system_prompt(benchmark: str) -> str:
    if benchmark == "financebench":
        return _FINANCEBENCH_REASONER
    if benchmark == "longhealth":
        return _LONGHEALTH_REASONER
    return _QASPER_REASONER


def build_user_message(sq_text: str, context_hint: str, doc_text: str) -> str:
    return (
        f"QUESTION: {sq_text}\n"
        f"CONTEXT HINT: {context_hint}\n\n"
        f"DOCUMENT:\n{doc_text}"
    )


# multi-step reasoning inspired by Scaling LLM Test-Time Compute (Snell et al. 2024)
class ReasonerAgent(BaseAgent):

    def __init__(self, tokenizer, model, **kwargs):
        super().__init__(
            tokenizer=tokenizer,
            model=model,
            system_prompt=_get_system_prompt("qasper"),
            temperature=0.05,
            max_new_tokens=512,
            **kwargs,
        )

    def run(self, state: dict) -> dict:
        self.system_prompt = _get_system_prompt(state.get("benchmark", ""))

        sq = state["current_sub_question"]
        doc = state.get("document", "") or ""
        user_prompt = build_user_message(sq['text'], sq.get('context_hint', ''), doc)

        result, in_tok, out_tok = self.call_json(user_prompt)

        if result is None:
            return {
                "agent_results": [{
                    "sub_question_id": sq["id"],
                    "agent": "reasoner",
                    "answer": "",
                    "confidence": 0.0,
                    "evidence": "JSON parse failure in reasoner agent.",
                }],
                "total_input_tokens": in_tok,
                "total_output_tokens": out_tok,
            }

        try:
            confidence = float(result.get("confidence") or 0.5)
        except (ValueError, TypeError):
            confidence = 0.5

        agent_result = {
            "sub_question_id": sq["id"],
            "agent": "reasoner",
            "answer": result.get("answer", ""),
            "confidence": confidence,
            "evidence": result.get("reasoning", ""),
            "citation": result.get("citation", ""),
        }

        return {
            "agent_results": [agent_result],
            "total_input_tokens": in_tok,
            "total_output_tokens": out_tok,
        }
