import re
from mosa.agents.base import BaseAgent

_FINANCEBENCH_SYSTEM_PROMPT = """\
You are a task decomposition agent. Given a financial question about a company \
filing, break it into sub-tasks for specialist agents.

Available specialists:
- extractor: lookup a single number, fact, or line item from the financial statements
- calculator: arithmetic — ratios, percentages, year-over-year changes, averages, \
margins. Must include the formula and operand references.
- reasoner: judgment or comparison across multiple facts — "is X healthy?", \
"which is larger?", "did X improve?", trend analysis

Rules:
1. Use as many sub-questions as needed. A ratio calculation needs extractors \
for each operand PLUS a calculator step.
2. If the question contains a formula (e.g. "ROA = net income / average total \
assets"), create extractors for each operand and a calculator for the formula.
3. If the question asks to compare, evaluate, or judge (e.g. "is the company \
capital-intensive?"), include a reasoner step.
4. Calculator text must include the formula and reference which sq values to use.

Respond with ONLY a JSON object in this format:
{
    "sub_questions": [
        {
            "id": "sq1",
            "text": "What was total revenue for FY2023?",
            "agent": "extractor",
            "context_hint": "Income Statement → 'Total revenue' for year ended December 31, 2023"
        }
    ]
}"""

_FINANCEBENCH_FEW_SHOTS = [
    (
        "QUESTION: What was the net income for FY2022?\n\n"
        "DOCUMENT PREVIEW (sampled beginning/middle/end):\n...(financial filing)...",
        '{"sub_questions": [{"id": "sq1", "text": "What was net income for FY2022?", '
        '"agent": "extractor", "context_hint": "Income Statement → \'Net income\' or '
        '\'Net earnings\' for year ended December 31, 2022"}]}'
    ),
    (
        "QUESTION: What is the FY2017 return on assets (ROA) for Coca Cola? "
        "ROA is defined as: FY2017 net income / (average total assets between FY2016 and FY2017).\n\n"
        "DOCUMENT PREVIEW (sampled beginning/middle/end):\n...(financial filing)...",
        '{"sub_questions": ['
        '{"id": "sq1", "text": "What was Coca Cola\'s net income for FY2017?", '
        '"agent": "extractor", "context_hint": "Income Statement → \'Net income\' for year ended December 31, 2017"},'
        '{"id": "sq2", "text": "What were Coca Cola\'s total assets for FY2016 and FY2017?", '
        '"agent": "extractor", "context_hint": "Balance Sheet → \'Total assets\' for years ended December 31, 2016 and 2017"},'
        '{"id": "sq3", "text": "ROA = net_income / ((total_assets_2016 + total_assets_2017) / 2). '
        'Use net income from sq1 and total assets from sq2.", '
        '"agent": "calculator", "context_hint": "Formula: ROA = sq1 / ((sq2_2016 + sq2_2017) / 2)"}'
        ']}'
    ),
    (
        "QUESTION: Does AMD have a reasonably healthy liquidity profile based on its quick ratio for FY22?\n\n"
        "DOCUMENT PREVIEW (sampled beginning/middle/end):\n...(financial filing)...",
        '{"sub_questions": ['
        '{"id": "sq1", "text": "What were AMD\'s current assets, inventories, and current liabilities for FY2022?", '
        '"agent": "extractor", "context_hint": "Balance Sheet → \'Total current assets\', \'Inventories\', '
        '\'Total current liabilities\' for year ended December 31, 2022"},'
        '{"id": "sq2", "text": "Quick ratio = (current_assets - inventories) / current_liabilities. '
        'Use values from sq1.", '
        '"agent": "calculator", "context_hint": "Formula: quick_ratio = (sq1_current_assets - sq1_inventories) / sq1_current_liabilities"},'
        '{"id": "sq3", "text": "Is a quick ratio of [sq2 result] considered healthy? '
        'A quick ratio above 1.0 generally indicates adequate liquidity.", '
        '"agent": "reasoner", "context_hint": "Compare the calculated quick ratio from sq2 against the 1.0 benchmark"}'
        ']}'
    ),
]

_LONGHEALTH_SYSTEM_PROMPT = """\
You are a task decomposition agent. Given a clinical question about a patient's \
medical record, break it into sub-tasks for specialist agents.

Available specialists:
- extractor: lookup a specific fact, value, medication, date, lab result, or \
diagnosis from the medical record
- calculator: arithmetic — cumulative drug doses, time durations between dates, \
percentage changes in lab values, counting occurrences
- reasoner: clinical judgment, comparison, or multi-fact synthesis — medication \
changes between time points, chronological ordering of events, interpreting lab \
values against reference ranges, evaluating treatment effectiveness, choosing \
which statement is true/accurate

Rules:
1. Use as many sub-questions as needed. Medical questions often require multiple \
extraction + reasoning steps.
2. Comparing medications between two time points needs extractors for each time \
point PLUS a reasoner to compare them.
3. Chronological ordering needs an extractor to gather events with dates PLUS a \
reasoner to order them.
4. "Which statement is true/accurate?" needs a reasoner to evaluate each statement \
against the record.
5. Lab value interpretation needs an extractor for the values PLUS a reasoner to \
compare against reference ranges.

Respond with ONLY a JSON object in this format:
{
    "sub_questions": [
        {
            "id": "sq1",
            "text": "What medications was the patient taking at admission?",
            "agent": "extractor",
            "context_hint": "Look for admission medication list or initial prescriptions"
        }
    ]
}"""

_LONGHEALTH_FEW_SHOTS = [
    (
        "QUESTION: What medications changed between admission and discharge?\n\n"
        "DOCUMENT PREVIEW (sampled beginning/middle/end):\n...(patient medical record)...",
        '{"sub_questions": ['
        '{"id": "sq1", "text": "What medications was the patient taking at admission?", '
        '"agent": "extractor", "context_hint": "Look for admission medication list, initial prescriptions, or \'Medication on admission\'"},'
        '{"id": "sq2", "text": "What medications was the patient taking at discharge?", '
        '"agent": "extractor", "context_hint": "Look for discharge medication list, discharge summary, or \'Medication on discharge\'"},'
        '{"id": "sq3", "text": "Compare the admission medications (sq1) with discharge medications (sq2). '
        'What was added, removed, or changed?", '
        '"agent": "reasoner", "context_hint": "Compare the two medication lists from sq1 and sq2"}'
        ']}'
    ),
    (
        "QUESTION: What is the correct chronological sequence of imaging studies?\n\n"
        "DOCUMENT PREVIEW (sampled beginning/middle/end):\n...(patient medical record)...",
        '{"sub_questions": ['
        '{"id": "sq1", "text": "List all imaging studies (CT, MRI, PET, X-ray, ultrasound) with their dates.", '
        '"agent": "extractor", "context_hint": "Search the entire record for imaging studies, scans, and radiologic examinations with dates"},'
        '{"id": "sq2", "text": "Arrange the imaging studies from sq1 in chronological order by date.", '
        '"agent": "reasoner", "context_hint": "Order the imaging studies from sq1 by date, earliest to latest"}'
        ']}'
    ),
    (
        "QUESTION: Which discharge lab value was elevated?\n\n"
        "DOCUMENT PREVIEW (sampled beginning/middle/end):\n...(patient medical record)...",
        '{"sub_questions": ['
        '{"id": "sq1", "text": "What were the lab values at discharge?", '
        '"agent": "extractor", "context_hint": "Look for discharge lab results, final blood work, or laboratory findings at discharge"},'
        '{"id": "sq2", "text": "Which of the discharge lab values from sq1 is elevated compared to normal reference ranges?", '
        '"agent": "reasoner", "context_hint": "Compare each lab value from sq1 against standard reference ranges to identify the elevated one"}'
        ']}'
    ),
]

_QASPER_SYSTEM_PROMPT = """\
You are a task decomposition agent. Given a question about an academic paper, \
break it into sub-tasks for specialist agents.

Available specialists:
- extractor: lookup a specific fact, method name, dataset, metric value, or \
finding from the paper
- calculator: arithmetic — computing differences between scores, percentage \
improvements, averages across experiments
- reasoner: interpretation, comparison, or judgment — "how does method A compare \
to B?", "what is the main contribution?", "why did the authors choose this approach?"

Rules:
1. Use as many sub-questions as needed.
2. Most factual questions ("What dataset was used?") need a single extractor.
3. Comparison questions ("How does X compare to Y?") need extractors for each \
value plus a reasoner or calculator.

Respond with ONLY a JSON object in this format:
{
    "sub_questions": [
        {
            "id": "sq1",
            "text": "What platform was used for crowdsourcing?",
            "agent": "extractor",
            "context_hint": "Look for sections describing data collection methodology"
        }
    ]
}"""

_QASPER_FEW_SHOTS = [
    (
        "QUESTION: What dataset was used for evaluation?\n\n"
        "DOCUMENT PREVIEW (sampled beginning/middle/end):\n...(scientific paper)...",
        '{"sub_questions": [{"id": "sq1", "text": "What dataset was used for evaluation?", '
        '"agent": "extractor", "context_hint": "Look for sections on experiments, evaluation, or datasets"}]}'
    ),
    (
        "QUESTION: What was the F1 improvement of the proposed method over the baseline?\n\n"
        "DOCUMENT PREVIEW (sampled beginning/middle/end):\n...(scientific paper)...",
        '{"sub_questions": ['
        '{"id": "sq1", "text": "What was the F1 score of the proposed method and the baseline?", '
        '"agent": "extractor", "context_hint": "Results table or section comparing methods. Look for F1 scores."},'
        '{"id": "sq2", "text": "Compute the F1 improvement: proposed_F1 - baseline_F1. Use values from sq1.", '
        '"agent": "calculator", "context_hint": "Formula: improvement = sq1_proposed - sq1_baseline"}'
        ']}'
    ),
]


def build_user_message(question: str, doc: str) -> str:
    if not doc:
        doc_section = "\nDOCUMENT: (empty)\n"
    else:
        doc_section = f"\nDOCUMENT:\n{doc}"
    return f"QUESTION: {question}{doc_section}"


def _get_system_prompt(benchmark: str) -> tuple[str, list[tuple[str, str]]]:
    if benchmark == "financebench":
        return _FINANCEBENCH_SYSTEM_PROMPT, _FINANCEBENCH_FEW_SHOTS
    if benchmark == "longhealth":
        return _LONGHEALTH_SYSTEM_PROMPT, _LONGHEALTH_FEW_SHOTS
    return _QASPER_SYSTEM_PROMPT, _QASPER_FEW_SHOTS


# task decomposition from Minions job preparation (Narayan et al. 2025)
# budget-aware routing from FrugalGPT cascade (Chen et al. 2023)
class OrchestratorAgent(BaseAgent):

    def __init__(self, tokenizer, model, use_gemini=False, **kwargs):
        super().__init__(
            tokenizer=tokenizer,
            model=model,
            system_prompt=_QASPER_SYSTEM_PROMPT,
            temperature=0.05,
            max_new_tokens=768,
            **kwargs,
        )
        self.use_gemini = use_gemini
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
        if not self.use_gemini:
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
                    max_tokens=768,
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

    # few-shot injection pattern from A4 HW gsm8k.py
    def _build_messages_with_few_shots(self, user_prompt: str, few_shots: list[tuple[str, str]]) -> list[dict]:
        messages = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        for user_ex, assistant_ex in few_shots:
            messages.append({"role": "user", "content": user_ex})
            messages.append({"role": "assistant", "content": assistant_ex})
        messages.append({"role": "user", "content": user_prompt})
        return messages

    # constrained decoding, related to Scaling Test-Time Compute (Snell et al. 2024)
    def call_json_with_prefix(self, user_prompt: str, few_shots: list[tuple[str, str]]) -> tuple[dict | None, int, int]:
        import torch
        from mosa.agents.base import _extract_json_from_text

        messages = self._build_messages_with_few_shots(user_prompt, few_shots)

        chat_output = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt",
        )
        if hasattr(chat_output, "input_ids"):
            input_ids = chat_output.input_ids
        elif isinstance(chat_output, dict):
            input_ids = chat_output["input_ids"]
        else:
            input_ids = chat_output

        prefix = '{"sub_questions": [{"id": "sq1",'
        prefix_ids = self.tokenizer.encode(prefix, add_special_tokens=False, return_tensors="pt")
        input_ids = torch.cat([input_ids, prefix_ids], dim=-1)

        input_ids = input_ids.to(self.model.device)
        input_token_count = input_ids.shape[-1]
        attention_mask = input_ids.new_ones(input_ids.shape)

        torch.cuda.empty_cache()
        self._activate_adapter()
        try:
            output_ids = self.model.generate(
                input_ids,
                attention_mask=attention_mask,
                max_new_tokens=self.max_new_tokens,
                temperature=self.temperature,
                do_sample=self.temperature > 0,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            return self.call_json(user_prompt)

        new_ids = output_ids[0][input_token_count:]
        out_tok = len(new_ids)
        raw_text = self.tokenizer.decode(new_ids, skip_special_tokens=True)

        full_text = prefix + raw_text
        parsed = _extract_json_from_text(full_text)

        if parsed is not None:
            return parsed, input_token_count, out_tok

        repaired = re.sub(
            r'\]\s*,?\s*\{"sub_questions"\s*:\s*\[',
            ', ',
            full_text,
        )
        if repaired != full_text:
            parsed = _extract_json_from_text(repaired)
            if parsed is not None:
                return parsed, input_token_count, out_tok
        repaired2 = re.sub(r'\}\]\s*,\s*\{', '}, {', repaired)
        if repaired2 != repaired:
            parsed = _extract_json_from_text(repaired2)
            if parsed is not None:
                return parsed, input_token_count, out_tok

        import logging
        logging.getLogger(__name__).warning(
            "[Orchestrator] Failed to parse JSON with prefix: %s", full_text[:500]
        )
        return None, input_token_count, out_tok

    def run(self, state: dict) -> dict:
        question = state.get("question", "")
        benchmark = state.get("benchmark", "")

        doc = state.get("document", "")

        parts = [build_user_message(question, doc)]

        if state.get("scratchpad"):
            parts.append(f"\nPREVIOUS ROUND NOTES:\n{state['scratchpad']}")

        prior_results = state.get("agent_results", [])
        if prior_results and state.get("round_num", 0) > 0:
            prior_text = "\nPREVIOUS ROUND AGENT RESULTS:"
            for r in prior_results:
                answer = str(r.get("answer", "") or "").strip()
                if not answer:
                    continue
                prior_text += (
                    f"\n  [{r.get('sub_question_id', '?')} / {r.get('agent', '?')}] "
                    f"answer={answer!r}  confidence={r.get('confidence', 0.0):.2f}"
                )
            parts.append(prior_text)

        self.system_prompt, few_shots = _get_system_prompt(benchmark)

        user_prompt = "\n".join(parts)

        if self.use_gemini:
            result, in_tok, out_tok = self.call_json(user_prompt)
        else:
            result, in_tok, out_tok = self.call_json_with_prefix(user_prompt, few_shots)

        if result is None:
            result = {}

        sub_questions = result.get("sub_questions", [])

        # FrugalGPT "start with cheapest" cascade fallback (Chen et al. 2023)
        if not sub_questions:
            if benchmark == "longhealth":
                fallback_hint = (
                    "Search the patient medical records for relevant clinical findings, "
                    "diagnoses, medications, and treatment details. "
                    f"Question: {question}"
                )
            elif benchmark == "financebench":
                fallback_hint = (
                    "Search all financial statements (Income Statement, Balance Sheet, "
                    "Cash Flow Statement) for the metric and year mentioned in the question. "
                    f"Question: {question}"
                )
            else:
                fallback_hint = (
                    "Search the document for relevant information. "
                    f"Question: {question}"
                )
            sub_questions = [{
                "id": "sq1",
                "text": question,
                "agent": "extractor",
                "context_hint": fallback_hint,
            }]

        valid_agents = {"extractor", "calculator", "reasoner"}
        for sq in sub_questions:
            if sq.get("agent") not in valid_agents:
                sq["agent"] = "extractor"
            hint = sq.get("context_hint", "")
            if not hint or hint == sq.get("text", "") or hint == question:
                if benchmark == "financebench":
                    sq["context_hint"] = (
                        "Search all financial statements (Income Statement, Balance Sheet, "
                        "Cash Flow Statement, and Notes) for the metric and year mentioned. "
                        f"Question: {sq['text']}"
                    )
                elif benchmark == "longhealth":
                    sq["context_hint"] = (
                        "Search the patient medical records for relevant clinical findings, "
                        "diagnoses, medications, and treatment details. "
                        f"Question: {sq['text']}"
                    )
                else:
                    sq["context_hint"] = (
                        "Search the document for relevant information. "
                        f"Question: {sq['text']}"
                    )

        round_num = state.get("round_num", 0) + 1

        return {
            "sub_questions": sub_questions,
            "synthesis": "",
            "confidence": 0.0,
            "agent_results": [],
            "round_num": round_num,
            "history": [
                f"Round {round_num}: Orchestrator created {len(sub_questions)} sub-question(s)"
            ],
            "total_input_tokens": in_tok,
            "total_output_tokens": out_tok,
        }
