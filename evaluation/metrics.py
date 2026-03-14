import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from rouge_score import rouge_scorer

from mosa.config.config import MoSAConfig

@dataclass
class EvaluationResult:
    metric_name: str
    score: float
    details: Dict[str, Any] = field(default_factory=dict)

class BenchmarkEvaluator(ABC):
    def __init__(self, config: MoSAConfig):
        self.config = config

    @abstractmethod
    def evaluate(self, predictions: List[str], references: List[str], **kwargs) -> EvaluationResult:
        pass

# LLM-as-judge evaluation pattern from A4 HW
class FinanceBenchEvaluator(BenchmarkEvaluator):

    def __init__(self, config: MoSAConfig):
        super().__init__(config)
        self._client = None

    def _get_client(self):
        if self._client is None:
            import os
            from dotenv import load_dotenv
            from openai import OpenAI
            load_dotenv()
            api_key = os.getenv("DEEPSEEK_API_KEY")
            if not api_key:
                raise RuntimeError("DEEPSEEK_API_KEY not found in environment.")
            self._client = OpenAI(
                api_key=api_key,
                base_url="https://api.deepseek.com",
            )
        return self._client

    def _judge_prompt(self, question: str, predicted: str, gold: str) -> str:
        return f"""You are an expert financial analyst evaluating a QA system.

Question: {question}

System Response:
{predicted}

Reference Answer:
{gold}

Evaluate whether the system response correctly answers the question.
Consider: factual accuracy, completeness, relevance, clarity.

Respond with a JSON object:
{{
    "is_correct": true/false,
    "confidence": 0.0 to 1.0,
    "reasoning": "brief explanation"
}}""".strip()

    def evaluate(
        self,
        predictions: List[str],
        references: List[str],
        questions: Optional[List[str]] = None,
    ) -> EvaluationResult:
        if questions is None:
            questions = [f"Q{i}" for i in range(len(predictions))]

        client = self._get_client()
        correct = 0
        confidences = []
        total_in = total_out = 0
        judgments = []

        for pred, ref, q in zip(predictions, references, questions):
            prompt = self._judge_prompt(q, pred, ref)
            response = client.chat.completions.create(
                model=self.config.judge_model,
                messages=[
                    {"role": "system", "content": "You are an expert evaluator. Respond only with valid JSON."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.0,
                max_tokens=2048,
            )
            raw_text = response.choices[0].message.content or ""
            try:
                result = json.loads(raw_text)
                if result.get("is_correct", False):
                    correct += 1
                confidences.append(result.get("confidence", 0.0))
                if hasattr(response, "usage") and response.usage:
                    total_in  += getattr(response.usage, "prompt_tokens", 0) or 0
                    total_out += getattr(response.usage, "completion_tokens", 0) or 0

                judgments.append({"question": q, "prediction": pred, "reference": ref, "judgment": result})
            except json.JSONDecodeError:
                print(f"  [FinanceBenchEvaluator] Failed to parse judge response for: {q}")

        n = len(predictions)
        accuracy = correct / n if n else 0.0
        avg_conf = sum(confidences) / len(confidences) if confidences else 0.0

        return EvaluationResult(
            metric_name="financebench_accuracy",
            score=accuracy,
            details={
                "accuracy": accuracy,
                "correct": correct,
                "total": n,
                "avg_confidence": avg_conf,
                "tokens_used": {
                    "input": total_in,
                    "output": total_out,
                    "cost_usd": (
                        total_in  * self.config.cost_per_input_token +
                        total_out * self.config.cost_per_output_token
                    ),
                },
                "judgments": judgments,
            },
        )

class LongHealthEvaluator(BenchmarkEvaluator):

    def evaluate(self, predictions: List[str], references: List[str], **kwargs) -> EvaluationResult:
        correct = sum(
            1 for p, r in zip(predictions, references)
            if str(p).strip().lower() == str(r).strip().lower()
        )
        n = len(predictions)
        accuracy = correct / n if n else 0.0
        return EvaluationResult(
            metric_name="longhealth_mc_accuracy",
            score=accuracy,
            details={"accuracy": accuracy, "correct": correct, "total": n},
        )

class QASPEREvaluator(BenchmarkEvaluator):

    def __init__(self, config: MoSAConfig):
        super().__init__(config)
        self._rouge = rouge_scorer.RougeScorer(["rouge1", "rougeL"], use_stemmer=True)

    # SQuAD-style token-level F1
    def _token_f1(self, pred: str, ref: str) -> float:
        pred_toks = set(pred.lower().split())
        ref_toks  = set(ref.lower().split())
        common = pred_toks & ref_toks
        if not common:
            return 0.0
        prec = len(common) / len(pred_toks) if pred_toks else 0.0
        rec  = len(common) / len(ref_toks)  if ref_toks  else 0.0
        if prec + rec == 0:
            return 0.0
        return 2 * prec * rec / (prec + rec)

    def evaluate(self, predictions: List[str], references: List[str], **kwargs) -> EvaluationResult:
        rouge_f1s = []
        token_f1s = []
        for pred, ref in zip(predictions, references):
            rouge_f1s.append(self._rouge.score(ref, pred)["rougeL"].fmeasure)
            token_f1s.append(self._token_f1(pred, ref))

        avg_rouge = sum(rouge_f1s) / len(rouge_f1s) if rouge_f1s else 0.0
        avg_tok   = sum(token_f1s) / len(token_f1s) if token_f1s else 0.0

        return EvaluationResult(
            metric_name="qasper_f1",
            score=avg_rouge,
            details={
                "rouge_l_f1": avg_rouge,
                "token_f1": avg_tok,
                "rouge_l_scores": rouge_f1s,
                "token_f1_scores": token_f1s,
            },
        )

class MoSAEvaluator:

    def __init__(self, config: MoSAConfig):
        self.config       = config
        self.financebench = FinanceBenchEvaluator(config)
        self.longhealth   = LongHealthEvaluator(config)
        self.qasper       = QASPEREvaluator(config)

    def evaluate_financebench(
        self,
        predictions: List[str],
        references:  List[str],
        questions:   Optional[List[str]] = None,
    ) -> EvaluationResult:
        return self.financebench.evaluate(predictions, references, questions=questions)

    def evaluate_longhealth(
        self,
        predictions: List[str],
        references:  List[str],
    ) -> EvaluationResult:
        return self.longhealth.evaluate(predictions, references)

    def evaluate_qasper(
        self,
        predictions: List[str],
        references:  List[str],
    ) -> EvaluationResult:
        return self.qasper.evaluate(predictions, references)

    def compute_performance_recovery(
        self,
        system_accuracy:   float,
        frontier_accuracy: float,
    ) -> float:
        if frontier_accuracy == 0:
            return 0.0
        return system_accuracy / frontier_accuracy

    def evaluate_all(
        self,
        financebench_preds:     List[str],
        financebench_refs:      List[str],
        financebench_questions: Optional[List[str]],
        longhealth_preds:       List[str],
        longhealth_refs:        List[str],
        qasper_preds:           List[str],
        qasper_refs:            List[str],
        frontier_financebench_acc: Optional[float] = None,
        frontier_longhealth_acc:   Optional[float] = None,
        frontier_qasper_f1:        Optional[float] = None,
    ) -> Dict[str, Any]:
        results = {
            "financebench": self.evaluate_financebench(
                financebench_preds, financebench_refs, financebench_questions
            ),
            "longhealth": self.evaluate_longhealth(longhealth_preds, longhealth_refs),
            "qasper":     self.evaluate_qasper(qasper_preds, qasper_refs),
        }

        results["macro_accuracy"] = (
            results["financebench"].score +
            results["longhealth"].score +
            results["qasper"].score
        ) / 3

        if frontier_financebench_acc is not None:
            results["financebench_recovery"] = self.compute_performance_recovery(
                results["financebench"].score, frontier_financebench_acc
            )
        if frontier_longhealth_acc is not None:
            results["longhealth_recovery"] = self.compute_performance_recovery(
                results["longhealth"].score, frontier_longhealth_acc
            )
        if frontier_qasper_f1 is not None:
            results["qasper_recovery"] = self.compute_performance_recovery(
                results["qasper"].score, frontier_qasper_f1
            )

        return results
