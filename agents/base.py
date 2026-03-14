import json
import re
import logging
from abc import ABC

logger = logging.getLogger(__name__)

# structured output extraction pipeline, like A4 HW gsm8k.py's regex-based
# answer extractor and llm_judge.py's tag parser


def _strip_json_fences(text: str) -> str:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```\s*$", "", text)
    return text.strip()


def _extract_json_block(text: str) -> str | None:
    start = text.find("{")
    if start == -1:
        return None

    depth = 0
    in_string = False
    escape = False

    for i in range(start, len(text)):
        ch = text[i]

        if escape:
            escape = False
            continue

        if ch == "\\":
            if in_string:
                escape = True
            continue

        if ch == '"':
            in_string = not in_string
            continue

        if not in_string:
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return text[start : i + 1]

    return text[start:]


def _repair_json(partial: str) -> str | None:
    if not partial or partial[0] != "{":
        return None

    s = partial.rstrip()
    s = s.replace('\u201c', '"').replace('\u201d', '"')
    s = s.replace('\u2018', "'").replace('\u2019', "'")

    s = s.replace('\n', ' ')

    prev = None
    while prev != s:
        prev = s
        s = re.sub(r'(\d),(\d{3})(?!\d)', r'\1\2', s)

    quote_count = 0
    esc = False
    for ch in s:
        if esc:
            esc = False
            continue
        if ch == "\\":
            esc = True
            continue
        if ch == '"':
            quote_count += 1
    if quote_count % 2 == 1:
        s += '"'

    s = re.sub(
        r':\s*(?!true\b|false\b|null\b)([A-Za-z][^"]*?)(\s*(?:,\s*"|[}\]]))',
        r': "\1"\2',
        s
    )

    stripped = s.rstrip()
    if stripped and stripped[-1] not in ('"', "}", "]", "e", "l", "0", "1",
                                         "2", "3", "4", "5", "6", "7",
                                         "8", "9"):
        last_comma = stripped.rfind(",")
        if last_comma != -1:
            s = stripped[:last_comma]

    s = re.sub(r",\s*$", "", s)

    open_braces = 0
    open_brackets = 0
    in_str = False
    esc = False
    for ch in s:
        if esc:
            esc = False
            continue
        if ch == "\\":
            if in_str:
                esc = True
            continue
        if ch == '"':
            in_str = not in_str
            continue
        if not in_str:
            if ch == "{":
                open_braces += 1
            elif ch == "}":
                open_braces -= 1
            elif ch == "[":
                open_brackets += 1
            elif ch == "]":
                open_brackets -= 1

    s += "]" * max(open_brackets, 0)
    s += "}" * max(open_braces, 0)

    return s


def _extract_json_from_text(text: str) -> dict | None:
    cleaned = _strip_json_fences(text)
    try:
        return json.loads(cleaned)
    except (json.JSONDecodeError, ValueError):
        pass

    json_str = _extract_json_block(text)
    if json_str:
        try:
            return json.loads(json_str)
        except (json.JSONDecodeError, ValueError):
            pass

        repaired = _repair_json(json_str)
        if repaired:
            try:
                return json.loads(repaired)
            except (json.JSONDecodeError, ValueError):
                pass

    return None


# abstract base + subclass pattern like A4 HW client/providers.py LLMProvider ABC
class BaseAgent(ABC):

    def __init__(
        self,
        tokenizer,
        model,
        system_prompt: str = "",
        temperature: float = 0.05,
        max_new_tokens: int = 512,
        api_client=None,
        api_model: str = "deepseek-chat",
        trace_sink=None,
        adapter_name: str = None,
    ):
        self.tokenizer      = tokenizer
        self.model          = model
        self.system_prompt  = system_prompt
        self.temperature    = temperature
        self.max_new_tokens = max_new_tokens
        self.api_client     = api_client
        self.api_model      = api_model
        self.trace_sink     = trace_sink
        self.adapter_name   = adapter_name

    def _activate_adapter(self):
        if self.adapter_name is not None and hasattr(self.model, 'set_adapter'):
            self.model.set_adapter(self.adapter_name)

    @property
    def model_info(self) -> str:
        if self.api_client is not None:
            return f"api:{self.api_model}"
        if self.adapter_name is not None:
            return f"qlora:{self.adapter_name}"
        return "base"

    # message construction like A4 HW GeminiProvider.query()
    def _build_messages(self, user_prompt: str) -> list[dict]:
        messages = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        messages.append({"role": "user", "content": user_prompt})
        return messages

    # exponential backoff like A4 HW client/providers.py
    def _run_inference_api(self, user_prompt: str, temperature: float = None
                           ) -> tuple[str, int, int]:
        import time

        temp = temperature if temperature is not None else self.temperature
        messages = self._build_messages(user_prompt)
        max_retries = 7
        max_backoff = 120

        response = None
        for attempt in range(max_retries):
            try:
                response = self.api_client.chat.completions.create(
                    model=self.api_model,
                    messages=messages,
                    temperature=temp,
                    max_tokens=self.max_new_tokens,
                )
                break
            except Exception as e:
                err_str = str(e)
                if "429" in err_str or "rate" in err_str.lower() or "503" in err_str:
                    wait = min(2 ** (attempt + 1), max_backoff)
                    print(f"  [BaseAgent API] Rate-limited, retrying in {wait}s "
                          f"(attempt {attempt + 1}/{max_retries})")
                    time.sleep(wait)
                else:
                    raise

        if response is None:
            raise RuntimeError(f"API call failed after {max_retries} retries")

        raw_text = response.choices[0].message.content or ""
        in_tok = getattr(response.usage, "prompt_tokens", 0) or 0
        out_tok = getattr(response.usage, "completion_tokens", 0) or 0

        return raw_text, in_tok, out_tok

    def _run_inference(self, user_prompt: str) -> tuple[str, int, int]:
        if self.api_client is not None:
            raw_text, in_tok, out_tok = self._run_inference_api(user_prompt)
            if self.trace_sink is not None:
                parsed = _extract_json_from_text(raw_text)
                self.trace_sink(self.system_prompt, user_prompt,
                                raw_text, parsed, in_tok, out_tok)
            return raw_text, in_tok, out_tok

        messages = self._build_messages(user_prompt)

        chat_output = self.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            return_tensors="pt",
        )
        if hasattr(chat_output, "input_ids"):
            input_ids = chat_output.input_ids
        elif isinstance(chat_output, dict):
            input_ids = chat_output["input_ids"]
        else:
            input_ids = chat_output

        input_ids = input_ids.to(self.model.device)
        input_token_count = input_ids.shape[-1]

        import torch
        torch.cuda.empty_cache()
        self._activate_adapter()

        attention_mask = input_ids.new_ones(input_ids.shape)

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
            max_ctx = getattr(self.model.config, 'max_position_embeddings', 131072)
            max_input = max_ctx - self.max_new_tokens
            if input_ids.shape[-1] > max_input:
                input_ids = input_ids[:, :max_input]
                input_token_count = input_ids.shape[-1]
                attention_mask = input_ids.new_ones(input_ids.shape)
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
                logger.warning("[BaseAgent] OOM even at max context — returning empty")
                return "", input_token_count, 0

        new_ids = output_ids[0][input_token_count:]
        output_token_count = len(new_ids)
        raw_text = self.tokenizer.decode(new_ids, skip_special_tokens=True)

        return raw_text, input_token_count, output_token_count

    def call_json(self, user_prompt: str) -> tuple[dict | None, int, int]:
        raw_text, in_tok, out_tok = self._run_inference(user_prompt)

        parsed = _extract_json_from_text(raw_text)
        if parsed is not None:
            return parsed, in_tok, out_tok

        logger.warning(
            "[BaseAgent] Failed to parse JSON from response: %s",
            raw_text[:500],
        )
        return None, in_tok, out_tok

    def _run_batch_inference(self, user_prompts: list[str]) -> list[tuple[str, int, int]]:
        if not user_prompts:
            return []

        if self.api_client is not None:
            return [self._run_inference(p) for p in user_prompts]

        if len(user_prompts) == 1:
            return [self._run_inference(user_prompts[0])]

        import torch

        all_input_ids = []
        for prompt in user_prompts:
            messages = self._build_messages(prompt)
            chat_output = self.tokenizer.apply_chat_template(
                messages, add_generation_prompt=True, return_tensors="pt",
            )
            if hasattr(chat_output, "input_ids"):
                ids = chat_output.input_ids
            elif isinstance(chat_output, dict):
                ids = chat_output["input_ids"]
            else:
                ids = chat_output
            all_input_ids.append(ids.squeeze(0))

        input_lengths = [ids.shape[0] for ids in all_input_ids]

        max_len = max(input_lengths)
        pad_id = self.tokenizer.pad_token_id
        if pad_id is None:
            pad_id = self.tokenizer.eos_token_id

        padded = torch.full(
            (len(all_input_ids), max_len), pad_id, dtype=all_input_ids[0].dtype
        )
        attention_mask = torch.zeros(
            (len(all_input_ids), max_len), dtype=torch.long
        )

        for i, ids in enumerate(all_input_ids):
            start = max_len - ids.shape[0]
            padded[i, start:] = ids
            attention_mask[i, start:] = 1

        padded = padded.to(self.model.device)
        attention_mask = attention_mask.to(self.model.device)
        
        torch.cuda.empty_cache()
        self._activate_adapter()
        try:
            output_ids = self.model.generate(
                padded,
                attention_mask=attention_mask,
                max_new_tokens=self.max_new_tokens,
                temperature=self.temperature,
                do_sample=self.temperature > 0,
                pad_token_id=pad_id,
            )
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            logger.warning("[BaseAgent] Batch OOM — falling back to sequential")
            return [self._run_inference(p) for p in user_prompts]


        results = []
        for i in range(len(user_prompts)):
            new_ids = output_ids[i][max_len:]
            out_tok = len(new_ids)
            raw_text = self.tokenizer.decode(new_ids, skip_special_tokens=True)
            results.append((raw_text, input_lengths[i], out_tok))

        return results

    def call_json_batch(self, user_prompts: list[str]) -> list[tuple[dict | None, int, int]]:
        raw_results = self._run_batch_inference(user_prompts)
        parsed_results = []
        for raw_text, in_tok, out_tok in raw_results:
            parsed = _extract_json_from_text(raw_text)
            if parsed is None:
                logger.warning(
                    "[BaseAgent] Batch: Failed to parse JSON: %s", raw_text[:500]
                )
            parsed_results.append((parsed, in_tok, out_tok))
        return parsed_results

    # repeated sampling from Minions (Narayan et al. 2025, Section 5.2)
    def call_json_n_samples(self, user_prompt: str, n: int = 1,
                            sample_temperature: float = 0.3,
                            ) -> list[tuple[dict | None, int, int]]:
        if n <= 1:
            return [self.call_json(user_prompt)]

        if self.api_client is not None:
            results = []
            for _ in range(n):
                raw_text, in_tok, out_tok = self._run_inference_api(
                    user_prompt, temperature=sample_temperature
                )
                if self.trace_sink is not None:
                    parsed = _extract_json_from_text(raw_text)
                    self.trace_sink(self.system_prompt, user_prompt,
                                    raw_text, parsed, in_tok, out_tok)
                parsed = _extract_json_from_text(raw_text)
                results.append((parsed, in_tok, out_tok))
            return results

        import torch

        messages = self._build_messages(user_prompt)
        chat_output = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt",
        )
        if hasattr(chat_output, "input_ids"):
            input_ids = chat_output.input_ids
        elif isinstance(chat_output, dict):
            input_ids = chat_output["input_ids"]
        else:
            input_ids = chat_output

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
                temperature=sample_temperature,
                do_sample=True,
                num_return_sequences=n,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            half = max(n // 2, 1)
            if half > 1:
                logger.warning("[BaseAgent] N=%d OOM — retrying with N=%d", n, half)
                return self.call_json_n_samples(
                    user_prompt, n=half,
                    sample_temperature=sample_temperature,
                )
            logger.warning("[BaseAgent] N=%d OOM — falling back to N=1", n)
            return [self.call_json(user_prompt)]

        results = []
        for i in range(output_ids.shape[0]):
            new_ids = output_ids[i][input_token_count:]
            out_tok = len(new_ids)
            raw_text = self.tokenizer.decode(new_ids, skip_special_tokens=True)

            parsed = _extract_json_from_text(raw_text)
            if parsed is None:
                logger.warning(
                    "[BaseAgent] Sample %d/%d: JSON parse failure: %s",
                    i + 1, n, raw_text[:300],
                )
            results.append((parsed, input_token_count, out_tok))

        return results


    def call_text(self, user_prompt: str) -> tuple[str, int, int]:
        return self._run_inference(user_prompt)