import re
from mosa.agents.base import BaseAgent

_SHARED_RULES = """\
3. Return a JSON object with fields:
   - relevant: boolean
   - extracted_text: the exact text from the chunk (copy the relevant row/line verbatim)
   - citation: copy the EXACT sentence or row from the document that supports your answer (max 2 lines, verbatim)
   - reasoning: brief explanation of why this is the correct value
   - answer: direct answer to the instruction (see ANSWER FORMAT RULES below)
   - confidence: float between 0.0 and 1.0

ANSWER FORMAT RULES:
- For percentages: return as a number (e.g. "23.5" not "23.5%").
- For numbers: return a bare number ONLY (e.g. "8.74" not "$8,738 million").
- For names/entities/datasets/models: list ALL specific names from the text, \
separated by commas. NEVER replace names with categories or counts \
(e.g. "Europarl, MultiUN" not "Two public datasets").
- For yes/no questions: answer "Yes" or "No" only.
- NEVER answer a what/which/who/where/when/how question with just "Yes" or "No". \
These questions need a specific name, value, or phrase as the answer.
- IMPORTANT: Keep extracted_text SHORT — copy only the single relevant row or \
sentence (max 2 lines). Do NOT copy entire paragraphs or tables.
- If you cannot find ANY relevant information for the instruction, set \
relevant to false. Do NOT guess or make up an answer.

Do NOT make up information. Only use what is in the chunk.

IMPORTANT: Respond with ONLY the JSON object. No other text before or after it."""

_FINANCEBENCH_EXTRACTOR = """\
You are a careful financial document reader. Given an instruction and a text chunk:
1. If the chunk contains information relevant to the instruction, extract it.
2. If the chunk does NOT contain relevant information, respond with \
{"relevant": false, "reason": "no relevant information found"}.
""" + _SHARED_RULES + """

FINANCIAL EXTRACTION GUIDANCE:
- Match the EXACT line item asked about. If the question says "net PP&E", find \
the row labeled "net PP&E" or "Property, plant and equipment, net" — do NOT \
return total assets or a different line item.
- PAY ATTENTION TO UNITS:
  * If the question says "in USD billions" and the document shows millions, \
DIVIDE by 1000 (e.g. document says 8738 million → answer "8.74").
  * If the question says "in USD millions" and the document shows thousands, \
DIVIDE by 1000.
  * If no unit is specified, return the number as stated in the document.
- Navigate financial tables: Income Statement, Balance Sheet, Cash Flow Statement.
- Parentheses in financial statements typically indicate negative values."""

_LONGHEALTH_EXTRACTOR = """\
You are a careful clinical document reader. Given an instruction and a text chunk:
1. If the chunk contains information relevant to the instruction, extract it.
2. If the chunk does NOT contain relevant information, respond with \
{"relevant": false, "reason": "no relevant information found"}.
""" + _SHARED_RULES + """

CLINICAL EXTRACTION GUIDANCE:
- Extract medication names with their dosages and frequencies when available.
- Extract lab values with their units (e.g. "Hemoglobin 12.4 g/dL").
- Extract dates precisely — they are critical for chronological questions.
- Navigate discharge summaries, admission notes, progress notes, and lab reports.
- Medical abbreviations: resolve common ones (e.g. bid=twice daily, qd=daily, \
PRN=as needed, IV=intravenous, PO=by mouth)."""

_QASPER_EXTRACTOR = """\
You are a careful academic document reader. Given an instruction and a text chunk:
1. If the chunk contains information relevant to the instruction, extract it.
2. If the chunk does NOT contain relevant information, respond with \
{"relevant": false, "reason": "no relevant information found"}.
""" + _SHARED_RULES + """

ACADEMIC EXTRACTION GUIDANCE:
- Navigate paper sections: Abstract, Introduction, Methods, Results, Discussion, \
Conclusion.
- Extract metric values from results tables or text (e.g. "F1=0.85").
- Handle BIBREF citation notation — do not confuse citation markers with content.
- For dataset questions: look in Methods or Experimental Setup sections.
- For results: look in Results or Evaluation sections."""


def _get_system_prompt(benchmark: str) -> str:
    if benchmark == "financebench":
        return _FINANCEBENCH_EXTRACTOR
    if benchmark == "longhealth":
        return _LONGHEALTH_EXTRACTOR
    return _QASPER_EXTRACTOR


def build_user_message(sq_text: str, context_hint: str, doc_text: str) -> str:
    return (
        f"INSTRUCTION: {sq_text}\n"
        f"CONTEXT HINT: {context_hint}\n\n"
        f"DOCUMENT:\n{doc_text}"
    )


# like A4 HW gsm8k.py's standard_output_extractor, cleaning model output
def _normalize_numeric_answer(answer: str, question: str) -> str:
    s = str(answer).strip()
    test = re.sub(r"[$,%\s]", "", s)
    test = re.sub(r"^\((.+)\)$", r"\1", test)
    if not re.fullmatch(r"-?\d[\d,]*(?:\.\d+)?", test):
        return answer

    cleaned = re.sub(r"[$,]", "", s)

    negative = False
    stripped = cleaned.strip()
    if stripped.startswith("(") and stripped.endswith(")"):
        negative = True
        cleaned = stripped[1:-1]

    match = re.search(r"-?\d[\d,]*(?:\.\d+)?", cleaned)
    if match:
        num_str = match.group(0).replace(",", "")
        if negative and not num_str.startswith("-"):
            num_str = "-" + num_str
        return num_str
    return answer


# extractor role inspired by Chain of Agents workers (Zhang et al. 2024)
# and Minions local SLM (Narayan et al. 2025)
class ExtractorAgent(BaseAgent):

    def __init__(self, tokenizer, model, **kwargs):
        super().__init__(
            tokenizer=tokenizer,
            model=model,
            system_prompt=_get_system_prompt("qasper"),
            temperature=0.05,
            max_new_tokens=768,
            **kwargs,
        )


    def run(self, state: dict) -> dict:
        self.system_prompt = _get_system_prompt(state.get("benchmark", ""))

        sq  = state["current_sub_question"]
        doc = state.get("document", "") or ""

        user_prompt = build_user_message(sq['text'], sq.get('context_hint', ''), doc)

        result, in_tok, out_tok = self.call_json(user_prompt)

        if result is None:
            return {
                "agent_results": [{
                    "sub_question_id": sq["id"],
                    "agent": "extractor",
                    "answer": "",
                    "confidence": 0.0,
                    "evidence": "JSON parse failure in extractor agent.",
                }],
                "total_input_tokens": in_tok,
                "total_output_tokens": out_tok,
            }

        if result.get("relevant") is False:
            return {
                "agent_results": [{
                    "sub_question_id": sq["id"],
                    "agent": "extractor",
                    "answer": "",
                    "confidence": 0.1,
                    "evidence": result.get("reason", "chunk not relevant"),
                }],
                "total_input_tokens": in_tok,
                "total_output_tokens": out_tok,
            }

        try:
            confidence = float(result.get("confidence") or 0.5)
        except (ValueError, TypeError):
            confidence = 0.5

        raw_answer = result.get("answer", result.get("extracted_text", "")) or ""
        answer = _normalize_numeric_answer(str(raw_answer), sq["text"])

        agent_result = {
            "sub_question_id": sq["id"],
            "agent": "extractor",
            "answer": answer,
            "confidence": confidence,
            "evidence": result.get("extracted_text", result.get("reasoning", "")),
            "citation": result.get("citation", ""),
        }

        # self-filtering pattern from Minions -- abstain on uncertain answers
        if re.search(r"\d", answer):
            cleaned_ans   = re.sub(r"[^0-9.]", "", answer)
            cleaned_chunk = re.sub(r"[^0-9.]", "", doc)
            if cleaned_ans and cleaned_ans not in cleaned_chunk:
                agent_result["confidence"] = min(confidence, 0.5)

        return {
            "agent_results": [agent_result],
            "total_input_tokens": in_tok,
            "total_output_tokens": out_tok,
        }
