import re
from mosa.agents.base import BaseAgent
from mosa.pipeline.state import HYPERPARAMS

_SHARED_PREAMBLE = """\

YOU MUST RESPOND WITH ONLY THIS JSON FORMAT:
{"answer": "1234.56", "reasoning": "step by step", "confidence": 0.9}
Do NOT include newlines inside the JSON values. Keep reasoning on one line.

You will receive:
1. A calculation instruction
2. Results already extracted by prior agents (primary source)
3. A relevant document section (fallback)

Your task:
- Identify operands from prior agent results first.
- If an operand is missing, look in the document section.
- Perform arithmetic step by step.
- Return ONLY the final numeric result as answer (no units, no $, no commas)."""

_SHARED_RULES = """
SANITY CHECK: If your result for a percentage is >100% or <-100%, recheck your \
operands and formula. You likely have a unit mismatch.

UNIT RULES:
- NEVER mix units -- verify both operands are in the same unit.
- NEVER return an operand as the answer -- you MUST compute.

CRITICAL RULES:
- Show your work in the "reasoning" field.
- If you cannot find a required operand, set answer to "" and confidence to 0.1.
- NEVER invent numbers. Only use values from prior results or the document.
- Do NOT return a sub-question ID (like "sq2") as the answer.
- ALWAYS use values from PRIOR AGENT RESULTS, even if the instruction text \
contains different numbers. The instruction numbers are estimates; the agent \
results are extracted from the actual document."""

_FINANCE_FORMULAS = """
FORMULA REFERENCE:
- Fixed asset turnover: revenue / average_net_PP&E
- YoY pct change:       ((new - old) / old) x 100
- N-year average:       (year1 + year2 + ... + yearN) / N
- Gross margin pct:     (revenue - COGS) / revenue x 100
- Operating margin pct: operating_income / revenue x 100
- Net margin pct:       net_income / revenue x 100
- EV/EBITDA:            (market_cap + net_debt) / EBITDA
- Quick ratio:         (cash + short_term_investments + receivables) / current_liabilities
- Current ratio:       current_assets / current_liabilities
- Working capital:     current_assets - current_liabilities
- Inventory turnover:  COGS / average_inventory
- DPO:                (average_accounts_payable / COGS) x 365
- DSO:                (average_accounts_receivable / revenue) x 365
- DIO:                (average_inventory / COGS) x 365
- CCC:                DIO + DSO - DPO
- CAGR:               ((end_value / start_value) ^ (1/years) - 1) x 100
- Retention ratio:    1 - (dividends / net_income)
- FCF conversion:     free_cash_flow / net_income x 100
- Capex % of revenue: capex / revenue x 100
- ROA:                net_income / average_total_assets
"""

_MEDICAL_FORMULAS = """
FORMULA REFERENCE:
- Cumulative drug dose:    number_of_doses x mg_per_dose
- Duration between dates:  end_date - start_date (in days)
- Percentage change:       ((new_value - old_value) / old_value) x 100
- BMI:                     weight_kg / (height_m)^2
- Unit conversion:         1 g = 1000 mg, 1 L = 1000 mL
- Dose per kg:             total_dose / patient_weight_kg
- Tumor growth:            new_diameter - old_diameter (or percentage change)
"""

_SCIENCE_FORMULAS = """
FORMULA REFERENCE:
- Percentage improvement:  ((new_score - baseline) / baseline) x 100
- F1 score:                2 x (precision x recall) / (precision + recall)
- Accuracy:                (correct_predictions / total_predictions) x 100
- Average across runs:     (run1 + run2 + ... + runN) / N
- Difference:              value_A - value_B
"""


def _get_system_prompt(benchmark: str) -> str:
    if benchmark == "financebench":
        role = "You are a financial calculator.\n"
        formulas = _FINANCE_FORMULAS
    elif benchmark == "longhealth":
        role = "You are a medical calculator.\n"
        formulas = _MEDICAL_FORMULAS
    else:
        role = "You are a scientific calculator.\n"
        formulas = _SCIENCE_FORMULAS
    return role + _SHARED_PREAMBLE + formulas + _SHARED_RULES


# like A4 HW gsm8k.py's regex guardrails on model output format
_NUMBER_RE = re.compile(r"-?\$?[\d,]+(?:\.\d+)?")
_SQ_ID_RE = re.compile(r"^sq\d+$", re.IGNORECASE)


# filter-before-aggregate from "Are More LLM Calls All You Need" (Chen et al. 2024)
def _extract_prior_values(agent_results: list) -> str:
    if not agent_results:
        return ""
    lines = ["PRIOR AGENT RESULTS (use these values first):"]
    for r in agent_results:
        answer = str(r.get("answer", "") or "").strip()
        conf   = float(r.get("confidence") or 0)
        if not answer or conf < HYPERPARAMS["calculator_min_prior_confidence"]["value"]:
            continue
        agent  = r.get("agent", "?")
        sq_id  = r.get("sub_question_id", "?")
        evidence = r.get("evidence", "")
        lines.append(f"  [{sq_id} / {agent}] answer={answer!r}  evidence={evidence!r}")
    if len(lines) == 1:
        return "PRIOR AGENT RESULTS: (none with sufficient confidence)"
    return "\n".join(lines)


def build_user_message(sq_text: str, context_hint: str, doc_text: str, prior_results: list = None) -> str:
    prior_context = _extract_prior_values(prior_results or [])
    return (
        f"INSTRUCTION: {sq_text}\n"
        f"CONTEXT HINT: {context_hint}\n\n"
        f"{prior_context}\n\n"
        f"DOCUMENT SECTION (fallback only):\n{doc_text}"
    )


class CalculatorAgent(BaseAgent):

    def __init__(self, tokenizer, model, **kwargs):
        super().__init__(
            tokenizer=tokenizer,
            model=model,
            system_prompt=_get_system_prompt("financebench"),
            temperature=0.05,
            max_new_tokens=768,
            **kwargs,
        )

    def run(self, state: dict) -> dict:
        self.system_prompt = _get_system_prompt(state.get("benchmark", ""))

        sq  = state["current_sub_question"]
        doc = state.get("document", "") or ""

        prior_results = [
            r for r in state.get("agent_results", [])
            if r.get("agent") in ("extractor", "reasoner")
        ]

        user_prompt = build_user_message(sq['text'], sq.get('context_hint', ''), doc, prior_results)

        result, in_tok, out_tok = self.call_json(user_prompt)

        if result is None:
            agent_result = {
                "sub_question_id": sq["id"],
                "agent": "calculator",
                "answer": "",
                "confidence": 0.0,
                "evidence": "JSON parse failure in calculator agent.",
            }
            return {
                "agent_results": [agent_result],
                "total_input_tokens": in_tok,
                "total_output_tokens": out_tok,
            }

        try:
            confidence = float(result.get("confidence") or 0.3)
        except (ValueError, TypeError):
            confidence = 0.3

        raw_answer = str(result.get("answer", "") or "")

        if _SQ_ID_RE.match(raw_answer.strip()):
            agent_result = {
                "sub_question_id": sq["id"],
                "agent": "calculator",
                "answer": "",
                "confidence": 0.1,
                "evidence": f"Calculator returned sub-question ID '{raw_answer}' instead of a value.",
            }
            return {
                "agent_results": [agent_result],
                "total_input_tokens": in_tok,
                "total_output_tokens": out_tok,
            }

        cleaned = re.sub(r"[$,]", "", raw_answer).strip()
        if _NUMBER_RE.fullmatch(cleaned):
            answer = cleaned
        else:
            answer = raw_answer

        if not answer:
            confidence = min(confidence, 0.1)

        agent_result = {
            "sub_question_id": sq["id"],
            "agent": "calculator",
            "answer": answer,
            "confidence": confidence,
            "evidence": result.get("reasoning", ""),
        }

        return {
            "agent_results": [agent_result],
            "total_input_tokens": in_tok,
            "total_output_tokens": out_tok,
        }
