import os
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional

from dotenv import load_dotenv

from mosa.agents.base import _extract_json_from_text


class BudgetExceededError(Exception):
    pass


@dataclass
class CostTracker:
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_cost_usd: float = 0.0
    total_calls: int = 0
    budget_limit_usd: float = 88.0
    cost_per_input_token: float = 0.14 / 1_000_000
    cost_per_output_token: float = 0.28 / 1_000_000

    def add(self, input_tokens: int, output_tokens: int) -> float:
        call_cost = (
            input_tokens * self.cost_per_input_token
            + output_tokens * self.cost_per_output_token
        )
        self.total_input_tokens += input_tokens
        self.total_output_tokens += output_tokens
        self.total_cost_usd += call_cost
        self.total_calls += 1
        if self.budget_limit_usd > 0 and self.total_cost_usd > self.budget_limit_usd:
            raise BudgetExceededError(
                f"Budget exceeded: ${self.total_cost_usd:.2f} > "
                f"${self.budget_limit_usd:.2f} after {self.total_calls} calls"
            )
        return call_cost

    def summary(self) -> Dict[str, Any]:
        return {
            "total_calls": self.total_calls,
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "total_cost_usd": round(self.total_cost_usd, 4),
            "budget_limit_usd": self.budget_limit_usd,
            "budget_remaining_usd": round(
                self.budget_limit_usd - self.total_cost_usd, 4
            ),
        }


class GeminiTraceClient:

    def __init__(
        self,
        model: str = "deepseek-chat",
        budget_limit_usd: float = 88.0,
        cost_per_input_token: float = 0.14 / 1_000_000,
        cost_per_output_token: float = 0.28 / 1_000_000,
    ):
        self.model = model
        self._provider = "deepseek" if model.startswith("deepseek") else "gemini"
        self._client = None
        self.cost_tracker = CostTracker(
            budget_limit_usd=budget_limit_usd,
            cost_per_input_token=cost_per_input_token,
            cost_per_output_token=cost_per_output_token,
        )
        self._last_call_time = 0.0

    def _get_client(self):
        if self._client is not None:
            return self._client

        load_dotenv()

        if self._provider == "deepseek":
            from openai import OpenAI

            api_key = os.getenv("DEEPSEEK_API_KEY")
            if not api_key:
                raise RuntimeError(
                    "DEEPSEEK_API_KEY not found in environment. "
                    "Add it to your .env file."
                )
            self._client = OpenAI(
                api_key=api_key,
                base_url="https://api.deepseek.com",
            )
        else:
            from google import genai

            api_key = os.getenv("GEMINI_API_KEY")
            if api_key:
                self._client = genai.Client(api_key=api_key)
            else:
                project = os.getenv(
                    "GCP_PROJECT_ID", os.getenv("GCP_PROJECT_NAME")
                )
                kwargs = dict(
                    vertexai=True, project=project, location="us-central1"
                )
                creds_file = os.getenv("GOOGLE_APPLICATION_CREDENTIALS")
                if creds_file and os.path.isfile(creds_file):
                    from google.oauth2 import service_account
                    credentials = (
                        service_account.Credentials.from_service_account_file(
                            creds_file,
                            scopes=[
                                "https://www.googleapis.com/auth/cloud-platform"
                            ],
                        )
                    )
                    kwargs["credentials"] = credentials
                self._client = genai.Client(**kwargs)

        return self._client

    def _throttle(self):
        if self._provider == "deepseek":
            return
        now = time.time()
        elapsed = now - self._last_call_time
        if elapsed < 1.0:
            time.sleep(1.0 - elapsed)
        self._last_call_time = time.time()

    def _generate_deepseek(
        self, system_prompt: str, user_message: str, temperature: float
    ) -> Dict[str, Any]:
        client = self._get_client()
        max_retries = 7
        max_backoff = 120

        response = None
        for attempt in range(max_retries):
            try:
                response = client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_message},
                    ],
                    temperature=temperature,
                    max_tokens=8192,
                )
                break
            except Exception as e:
                err_str = str(e)
                if "429" in err_str or "rate" in err_str.lower() or "503" in err_str:
                    wait = min(2 ** (attempt + 1), max_backoff)
                    print(
                        f"  [TraceClient] Rate-limited, retrying in {wait}s "
                        f"(attempt {attempt + 1}/{max_retries})"
                    )
                    time.sleep(wait)
                else:
                    raise

        if response is None:
            raise RuntimeError(
                f"DeepSeek API failed after {max_retries} retries"
            )

        raw_text = response.choices[0].message.content or ""
        input_tokens = response.usage.prompt_tokens
        output_tokens = response.usage.completion_tokens

        call_cost = self.cost_tracker.add(input_tokens, output_tokens)
        parsed = _extract_json_from_text(raw_text)

        return {
            "parsed": parsed,
            "raw_text": raw_text,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cost_usd": call_cost,
        }

    def _generate_gemini(
        self, system_prompt: str, user_message: str, temperature: float
    ) -> Dict[str, Any]:
        from google.genai import types

        client = self._get_client()
        max_retries = 7
        max_backoff = 120

        response = None
        for attempt in range(max_retries):
            try:
                response = client.models.generate_content(
                    model=self.model,
                    contents=user_message,
                    config=types.GenerateContentConfig(
                        temperature=temperature,
                        system_instruction=system_prompt,
                    ),
                )
                break
            except Exception as e:
                err_str = str(e)
                if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str:
                    wait = min(2 ** (attempt + 1), max_backoff)
                    print(
                        f"  [TraceClient] Rate-limited, retrying in {wait}s "
                        f"(attempt {attempt + 1}/{max_retries})"
                    )
                    time.sleep(wait)
                else:
                    raise

        if response is None:
            raise RuntimeError(
                f"Gemini rate limit exceeded after {max_retries} retries"
            )

        raw_text = response.text or ""
        input_tokens = (
            getattr(response.usage_metadata, "prompt_token_count", 0) or 0
        )
        output_tokens = (
            getattr(response.usage_metadata, "candidates_token_count", 0) or 0
        )

        call_cost = self.cost_tracker.add(input_tokens, output_tokens)
        parsed = _extract_json_from_text(raw_text)

        return {
            "parsed": parsed,
            "raw_text": raw_text,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cost_usd": call_cost,
        }

    def generate(
        self,
        system_prompt: str,
        user_message: str,
        temperature: float = 0.05,
    ) -> Dict[str, Any]:
        self._throttle()

        if self._provider == "deepseek":
            return self._generate_deepseek(
                system_prompt, user_message, temperature
            )
        else:
            return self._generate_gemini(
                system_prompt, user_message, temperature
            )

    def get_cost_summary(self) -> Dict[str, Any]:
        return self.cost_tracker.summary()
