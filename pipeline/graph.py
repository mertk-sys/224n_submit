import time
from typing import Literal

from langgraph.graph import StateGraph, START, END
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Send


from mosa.pipeline.state import MoSAState, HYPERPARAMS
from mosa.agents.orchestrator import OrchestratorAgent
from mosa.agents.extractor import ExtractorAgent
from mosa.agents.calculator import CalculatorAgent
from mosa.agents.reasoner import ReasonerAgent
from mosa.agents.synthesizer import SynthesizerAgent

def _traced(node_name, fn):
    from mosa.pipeline.tracer import get_tracer

    def wrapper(state):
        tracer = get_tracer()
        t0 = tracer.record_node_start(node_name, state)
        try:
            result = fn(state)
            tracer.record_node_end(node_name, state, result, t0)
            return result
        except Exception as e:
            tracer.record_node_end(node_name, state, {}, t0, error=str(e))
            raise
    return wrapper


CONFIDENCE_THRESHOLD = HYPERPARAMS["confidence_threshold"]["value"]
MAX_ROUNDS = HYPERPARAMS["max_rounds"]["value"]
_agents: dict = {}
import re as _re
from collections import Counter


def _normalize_for_vote(answer: str) -> str:
    s = answer.strip().lower()
    if s in ("yes", "no"):
        return s
    cleaned = _re.sub(r"[$,\s]", "", s)
    m = _re.match(r"^\((.+)\)$", cleaned)
    if m:
        cleaned = "-" + m.group(1)
    return cleaned


# MinionS majority-vote aggregation
def _majority_vote(all_results: list) -> list:
    by_sq = {}
    for r in all_results:
        sq_id = r.get("sub_question_id", "?")
        by_sq.setdefault(sq_id, []).append(r)

    voted = []
    for sq_id, samples in by_sq.items():
        valid = [s for s in samples if not s.get("abstained", False)]
        if not valid:
            voted.append(samples[0])
            continue

        normalized = []
        for s in valid:
            ans = str(s.get("answer", "")).strip()
            norm = _normalize_for_vote(ans)
            normalized.append((norm, s))

        counts = Counter(norm for norm, _ in normalized)
        top_count = counts.most_common(1)[0][1]
        tied = [norm for norm, cnt in counts.items() if cnt == top_count]

        winner_norm = tied[0]
        if len(tied) > 1:
            best_conf = -1
            for norm_ans in tied:
                for norm, s in normalized:
                    if norm == norm_ans:
                        c = float(s.get("confidence", 0))
                        if c > best_conf:
                            best_conf = c
                            winner_norm = norm_ans

        winner_samples = [s for norm, s in normalized if norm == winner_norm]
        best = max(winner_samples, key=lambda s: float(s.get("confidence", 0)))
        best = dict(best)
        best["vote_count"] = counts[winner_norm]
        best["vote_total"] = len(valid)
        voted.append(best)

    return voted

# parallel specialist dispatch, like Chain of Agents workers
def batch_specialists(state: MoSAState) -> dict:
    sub_questions = state.get("sub_questions", [])
    doc = state.get("document", "") or ""
    n_samples = state.get("n_samples", 1)
    sample_temperature = state.get("sample_temperature", 0.3)

    by_agent: dict[str, list] = {}
    for sq in sub_questions:
        agent_name = sq.get("agent", "extractor")
        if agent_name == "calculator":
            continue
        by_agent.setdefault(agent_name, []).append(sq)

    all_results = []
    total_in = 0
    total_out = 0

    for agent_name, sqs in by_agent.items():
        agent = _agents[agent_name]

        prompts = []
        for sq in sqs:
            hint = sq.get("context_hint", sq["text"])

            doc_text = doc

            if agent_name == "extractor":
                from mosa.agents.extractor import build_user_message as build_extractor_msg
                prompt = build_extractor_msg(sq['text'], sq.get('context_hint', ''), doc_text)
            else:
                from mosa.agents.reasoner import build_user_message as build_reasoner_msg
                prompt = build_reasoner_msg(sq['text'], sq.get('context_hint', ''), doc_text)
            prompts.append(prompt)

        # MinionS repeated sampling
        if n_samples > 1:
            for sq, prompt in zip(sqs, prompts):
                samples = agent.call_json_n_samples(
                    prompt, n=n_samples,
                    sample_temperature=sample_temperature,
                )
                for sample_idx, (result, in_tok, out_tok) in enumerate(samples):
                    total_in += in_tok
                    total_out += out_tok

                    if result is None:
                        all_results.append({
                            "sub_question_id": sq["id"],
                            "agent": agent_name,
                            "answer": "",
                            "confidence": 0.0,
                            "evidence": "Abstained (JSON parse failure)",
                            "sample_idx": sample_idx,
                            "abstained": True,
                        })
                        continue

                    answer = result.get("answer", "")
                    if not str(answer or "").strip():
                        all_results.append({
                            "sub_question_id": sq["id"],
                            "agent": agent_name,
                            "answer": "",
                            "confidence": 0.0,
                            "evidence": "Abstained (empty answer)",
                            "sample_idx": sample_idx,
                            "abstained": True,
                        })
                        continue

                    try:
                        confidence = float(result.get("confidence") or 0.5)
                    except (ValueError, TypeError):
                        confidence = 0.5

                    all_results.append({
                        "sub_question_id": sq["id"],
                        "agent": agent_name,
                        "answer": answer,
                        "confidence": confidence,
                        "evidence": result.get("reasoning",
                                               result.get("extracted_text", "")),
                        "sample_idx": sample_idx,
                        "abstained": False,
                    })
        else:
            batch_results = agent.call_json_batch(prompts)

            for sq, (result, in_tok, out_tok) in zip(sqs, batch_results):
                total_in += in_tok
                total_out += out_tok

                if result is None:
                    all_results.append({
                        "sub_question_id": sq["id"],
                        "agent": agent_name,
                        "answer": "",
                        "confidence": 0.0,
                        "evidence": f"JSON parse failure in {agent_name} agent.",
                        "sample_idx": 0,
                        "abstained": False,
                    })
                    continue

                try:
                    confidence = float(result.get("confidence") or 0.5)
                except (ValueError, TypeError):
                    confidence = 0.5

                all_results.append({
                    "sub_question_id": sq["id"],
                    "agent": agent_name,
                    "answer": result.get("answer", ""),
                    "confidence": confidence,
                    "evidence": result.get("reasoning",
                                           result.get("extracted_text", "")),
                    "sample_idx": 0,
                    "abstained": False,
                })


    if not all_results and not any(
        sq.get("agent") == "calculator" for sq in sub_questions
    ):
        from mosa.agents.extractor import build_user_message as build_extractor_msg
        prompt = build_extractor_msg(state['question'], '', doc)
        result, in_tok, out_tok = _agents["extractor"].call_json(prompt)
        total_in += in_tok
        total_out += out_tok
        if result is None:
            all_results.append({
                "sub_question_id": "sq_fallback", "agent": "extractor",
                "answer": "", "confidence": 0.0,
                "evidence": "JSON parse failure in fallback extractor.",
                "sample_idx": 0,
                "abstained": False,
            })
        else:
            try:
                conf = float(result.get("confidence") or 0.5)
            except (ValueError, TypeError):
                conf = 0.5
            all_results.append({
                "sub_question_id": "sq_fallback", "agent": "extractor",
                "answer": result.get("answer", ""), "confidence": conf,
                "evidence": result.get("extracted_text",
                                       result.get("reasoning", "")),
                "sample_idx": 0,
                "abstained": False,
            })

    # MinionS majority vote to pick consensus
    if n_samples > 1 and all_results:
        all_results = _majority_vote(all_results)

    return {
        "agent_results": all_results,
        "total_input_tokens": total_in,
        "total_output_tokens": total_out,
    }


def route_to_calculators(state: MoSAState) -> list[Send] | str:
    sends = []
    for sq in state.get("sub_questions", []):
        if sq.get("agent") == "calculator":
            sends.append(Send("calculator", {**state, "current_sub_question": sq}))
    return sends if sends else [Send("calc_collector", state)]


def collect_calc_results(state: MoSAState) -> dict:
    return {}


# Minions multi-round refinement loop
def should_refine(state: MoSAState) -> Literal["orchestrator", "__end__"]:
    decision = state.get("decision")
    confidence = state.get("confidence", 0.0)
    round_num = state.get("round_num", 0)
    max_rounds = state.get("max_rounds", MAX_ROUNDS)

    if decision is not None:
        needs_round = decision == "insufficient"
    else:
        needs_round = confidence < CONFIDENCE_THRESHOLD

    if not needs_round or round_num >= max_rounds:
        return END
    return "orchestrator"



# LangGraph DAG -- Chain of Agents sequential flow
def build_graph(tokenizer=None, model=None, use_gemini_orchestrator=False,
                api_client=None, api_model="deepseek-chat",
                trace_sink=None, use_adapters=False) -> CompiledStateGraph:
    global _agents

    api_kwargs = {}
    if api_client is not None:
        api_kwargs = {
            "api_client": api_client,
            "api_model": api_model,
            "trace_sink": trace_sink,
        }

    def adapter_kwargs(agent_type):
        if use_adapters:
            return {"adapter_name": agent_type}
        return {}

    use_gemini = use_gemini_orchestrator or (api_client is not None)

    orch = OrchestratorAgent(tokenizer, model, use_gemini=use_gemini, **api_kwargs, **adapter_kwargs("orchestrator"))
    ext  = ExtractorAgent(tokenizer, model, **api_kwargs, **adapter_kwargs("extractor"))
    calc = CalculatorAgent(tokenizer, model, **api_kwargs, **adapter_kwargs("calculator"))
    reas = ReasonerAgent(tokenizer, model, **api_kwargs, **adapter_kwargs("reasoner"))
    syn  = SynthesizerAgent(tokenizer, model, use_frontier=use_gemini, **api_kwargs, **adapter_kwargs("synthesizer"))

    _agents = {
        "extractor": ext,
        "calculator": calc,
        "reasoner": reas,
    }

    graph = StateGraph(MoSAState)

    graph.add_node("orchestrator",        _traced("orchestrator", orch.run))
    graph.add_node("batch_specialists",   _traced("batch_specialists", batch_specialists))
    graph.add_node("calculator",          _traced("calculator", calc.run))
    graph.add_node("calc_collector",      _traced("calc_collector", collect_calc_results))
    graph.add_node("synthesizer",         _traced("synthesizer", syn.run))

    graph.add_edge(START, "orchestrator")
    graph.add_edge("orchestrator", "batch_specialists")
    graph.add_conditional_edges("batch_specialists", route_to_calculators)
    graph.add_edge("calculator", "calc_collector")
    graph.add_edge("calc_collector", "synthesizer")
    graph.add_conditional_edges("synthesizer", should_refine)

    return graph.compile()


_MAX_DOC_CHARS = 300_000


def run_mosa(graph: CompiledStateGraph, question: str, document: str,
             benchmark: str = "", question_id: str = "",
             gold_answer=None, n_samples: int = 1,
             sample_temperature: float = 0.3,
             max_doc_chars: int = _MAX_DOC_CHARS) -> dict:
    from mosa.agents.utils import get_relevant_chunk

    document = get_relevant_chunk(document, question, max_chars=max_doc_chars)

    initial_state: MoSAState = {
        "document": document,
        "question": question,
        "benchmark": benchmark,
        "question_id": question_id,
        "gold_answer": gold_answer,
        "sub_questions": [],
        "agent_results": [],
        "synthesis": "",
        "confidence": 0.0,
        "decision": None,
        "round_num": 0,
        "max_rounds": MAX_ROUNDS,
        "n_samples": n_samples,
        "sample_temperature": sample_temperature,
        "scratchpad": "",
        "history": [],
        "total_input_tokens": 0,
        "total_output_tokens": 0,
        "total_time_seconds": 0.0,
    }

    t0 = time.time()
    final_state = graph.invoke(initial_state)
    final_state["total_time_seconds"] = round(time.time() - t0, 2)

    from mosa.pipeline.tracer import get_tracer
    get_tracer().finalize(final_state)

    return final_state
