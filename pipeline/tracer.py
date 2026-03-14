import json
import os
import time
from dataclasses import dataclass, field, asdict


@dataclass
class TraceEvent:
    node_name: str
    round_num: int
    duration_seconds: float
    input_summary: dict
    output_summary: dict
    error: str = None


@dataclass
class PipelineTrace:
    question: str = ""
    benchmark: str = ""
    question_id: str = ""
    events: list = field(default_factory=list)
    total_rounds: int = 0
    final_answer: str = ""
    final_confidence: float = 0.0
    total_time_seconds: float = 0.0


class MoSATracer:
    def __init__(self):
        self._enabled = False
        self.trace = PipelineTrace()

    def enable(self):
        self._enabled = True
        self.trace = PipelineTrace()

    def disable(self):
        self._enabled = False

    def record_node_start(self, node_name, state):
        if not self._enabled:
            return None
        return time.time()

    def record_node_end(self, node_name, state, result, start_time, error=None):
        if not self._enabled or start_time is None:
            return

        duration = round(time.time() - start_time, 4)

        input_summary = {
            "round_num": state.get("round_num", 0),
            "num_sub_questions": len(state.get("sub_questions", [])),
            "num_agent_results": len(state.get("agent_results", [])),
        }

        output_summary = {}
        if isinstance(result, dict):
            if "sub_questions" in result:
                output_summary["num_sub_questions"] = len(result["sub_questions"])
            if "agent_results" in result:
                ar = result["agent_results"]
                output_summary["num_agent_results"] = len(ar)

                if node_name == "batch_specialists" and ar:
                    n_abstained = sum(1 for r in ar if r.get("abstained", False))
                    by_sq = {}
                    for r in ar:
                        sq_id = r.get("sub_question_id", "?")
                        entry = by_sq.setdefault(sq_id, {
                            "generated": 0, "abstained": 0, "answers": []
                        })
                        entry["generated"] += 1
                        if r.get("abstained", False):
                            entry["abstained"] += 1
                        else:
                            entry["answers"].append(
                                str(r.get("answer", ""))[:60]
                            )
                    output_summary["samples"] = {
                        "total": len(ar),
                        "abstained": n_abstained,
                        "by_sub_question": by_sq,
                    }

            if "synthesis" in result:
                output_summary["synthesis"] = str(result["synthesis"])[:80]
            if "confidence" in result:
                output_summary["confidence"] = result["confidence"]
            if "decision" in result:
                output_summary["decision"] = result["decision"]

        self.trace.events.append(TraceEvent(
            node_name=node_name,
            round_num=state.get("round_num", 0),
            duration_seconds=duration,
            input_summary=input_summary,
            output_summary=output_summary,
            error=error,
        ))

    def finalize(self, final_state):
        if not self._enabled:
            return
        self.trace.question = final_state.get("question", "")
        self.trace.benchmark = final_state.get("benchmark", "")
        self.trace.question_id = final_state.get("question_id", "")
        self.trace.total_rounds = final_state.get("round_num", 0)
        self.trace.final_answer = final_state.get("synthesis", "")
        self.trace.final_confidence = final_state.get("confidence", 0.0)
        self.trace.total_time_seconds = final_state.get("total_time_seconds", 0.0)

    def print_trace(self):
        t = self.trace
        print(f"\n{'=' * 70}")
        print(f"  MOSA PIPELINE TRACE")
        print(f"{'=' * 70}")
        print(f"  Question:   {t.question[:80]}")
        print(f"  Benchmark:  {t.benchmark}")
        print(f"  Rounds:     {t.total_rounds}")
        print(f"  Answer:     {t.final_answer}")
        print(f"  Confidence: {t.final_confidence}")
        print(f"  Time:       {t.total_time_seconds}s")
        print(f"{'=' * 70}")

        for i, event in enumerate(t.events):
            print(f"\n  Step {i+1}: {event.node_name} "
                  f"(round {event.round_num}, {event.duration_seconds}s)")
            if event.error:
                print(f"    ERROR: {event.error}")
            for key, val in event.output_summary.items():
                if key == "samples" and isinstance(val, dict):
                    total = val.get("total", 0)
                    abstained = val.get("abstained", 0)
                    print(f"    samples: {total} total, {abstained} abstained")
                    for sq_id, info in val.get("by_sub_question", {}).items():
                        ans_str = ", ".join(info.get("answers", [])[:3])
                        print(f"      {sq_id}: {info['generated']} gen, "
                              f"{info['abstained']} abs  [{ans_str}]")
                else:
                    print(f"    {key}: {str(val)[:100]}")

        print(f"\n{'=' * 70}\n")

    def save_trace(self, filepath):
        data = asdict(self.trace)
        with open(filepath, "w") as f:
            json.dump(data, f, indent=2, default=str)
        print(f"  Trace saved to {filepath}")

    def get_node_durations(self):
        durations = {}
        for event in self.trace.events:
            durations.setdefault(event.node_name, []).append(event.duration_seconds)
        return durations


_global_tracer = MoSATracer()

def get_tracer():
    return _global_tracer

if os.environ.get("MOSA_TRACE", "").strip() in ("1", "true", "yes"):
    _global_tracer.enable()
