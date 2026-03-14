import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Set


@dataclass
class TraceExample:
    example_id: str
    source_question_id: str
    benchmark: str
    agent_type: str
    system_prompt: str
    user_message: str
    model_output: str
    parsed_output: Optional[Dict[str, Any]]
    tokens_used: Dict[str, int]
    cost_usd: float
    gold_answer: str = ""
    gold_match: Optional[bool] = None
    gold_score: Optional[float] = None


class TracePipeline:

    def __init__(self, results_dir: str = "mosa/results"):
        self.traces_dir = Path(results_dir) / "traces"
        self.traces_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def generate_example_id(
        benchmark: str, agent_type: str, source_id: str, index: int = 0
    ) -> str:
        content = f"{benchmark}_{agent_type}_{source_id}_{index}"
        hash_str = hashlib.md5(content.encode()).hexdigest()[:8]
        return f"{benchmark}_{agent_type}_{index}_{hash_str}"

    def save_trace(self, trace: TraceExample) -> None:
        import fcntl

        bench_dir = self.traces_dir / trace.benchmark
        bench_dir.mkdir(parents=True, exist_ok=True)
        agent_file = bench_dir / f"{trace.agent_type}_traces.jsonl"
        with open(agent_file, "a") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            f.write(json.dumps(asdict(trace), default=str) + "\n")
            f.flush()
            fcntl.flock(f, fcntl.LOCK_UN)

    def save_rejected(self, trace: TraceExample) -> None:
        import fcntl

        bench_dir = self.traces_dir / trace.benchmark
        bench_dir.mkdir(parents=True, exist_ok=True)
        rejected_file = bench_dir / f"{trace.agent_type}_rejected.jsonl"
        with open(rejected_file, "a") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            f.write(json.dumps(asdict(trace), default=str) + "\n")
            f.flush()
            fcntl.flock(f, fcntl.LOCK_UN)

    def load_traces(self, benchmark: str, agent_type: str) -> List[TraceExample]:
        agent_file = self.traces_dir / benchmark / f"{agent_type}_traces.jsonl"
        traces = []
        if agent_file.exists():
            with open(agent_file) as f:
                for line in f:
                    if line.strip():
                        traces.append(TraceExample(**json.loads(line)))
        return traces

    def load_existing_ids(self, benchmark: str, agent_type: str) -> Set[str]:
        agent_file = self.traces_dir / benchmark / f"{agent_type}_traces.jsonl"
        ids: Set[str] = set()
        if agent_file.exists():
            with open(agent_file) as f:
                for line in f:
                    if line.strip():
                        data = json.loads(line)
                        ids.add(data.get("source_question_id", ""))
        return ids

    def get_stats(self, benchmark: Optional[str] = None) -> Dict[str, Any]:
        stats: Dict[str, Any] = {
            "total_traces": 0,
            "total_cost": 0.0,
            "total_tokens": {"input": 0, "output": 0},
            "by_benchmark": {},
            "by_agent": {},
        }

        for bench_dir in self.traces_dir.iterdir():
            if not bench_dir.is_dir():
                continue
            bench_name = bench_dir.name
            if benchmark and bench_name != benchmark:
                continue

            bench_stats: Dict[str, Any] = {
                "traces": 0,
                "cost": 0.0,
                "tokens": {"input": 0, "output": 0},
            }

            for trace_file in bench_dir.glob("*_traces.jsonl"):
                agent_name = trace_file.stem.replace("_traces", "")
                a_stats: Dict[str, Any] = {
                    "traces": 0,
                    "cost": 0.0,
                    "tokens": {"input": 0, "output": 0},
                }
                with open(trace_file) as f:
                    for line in f:
                        if not line.strip():
                            continue
                        data = json.loads(line)
                        a_stats["traces"] += 1
                        a_stats["cost"] += data.get("cost_usd", 0)
                        tokens = data.get("tokens_used", {})
                        a_stats["tokens"]["input"] += tokens.get("input", 0)
                        a_stats["tokens"]["output"] += tokens.get("output", 0)

                if agent_name not in stats["by_agent"]:
                    stats["by_agent"][agent_name] = {
                        "traces": 0,
                        "cost": 0.0,
                        "tokens": {"input": 0, "output": 0},
                    }
                stats["by_agent"][agent_name]["traces"] += a_stats["traces"]
                stats["by_agent"][agent_name]["cost"] += a_stats["cost"]
                stats["by_agent"][agent_name]["tokens"]["input"] += a_stats["tokens"]["input"]
                stats["by_agent"][agent_name]["tokens"]["output"] += a_stats["tokens"]["output"]

                bench_stats["traces"] += a_stats["traces"]
                bench_stats["cost"] += a_stats["cost"]
                bench_stats["tokens"]["input"] += a_stats["tokens"]["input"]
                bench_stats["tokens"]["output"] += a_stats["tokens"]["output"]

            stats["by_benchmark"][bench_name] = bench_stats
            stats["total_traces"] += bench_stats["traces"]
            stats["total_cost"] += bench_stats["cost"]
            stats["total_tokens"]["input"] += bench_stats["tokens"]["input"]
            stats["total_tokens"]["output"] += bench_stats["tokens"]["output"]

        return stats
