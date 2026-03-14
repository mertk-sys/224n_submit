from pathlib import Path
from pydantic import BaseModel, ConfigDict, Field
from typing import Dict
import os
from dotenv import load_dotenv

load_dotenv()


# Pydantic config like A4 HW client/models.py
class MoSAConfig(BaseModel):
    base_model: str = Field(
        default="meta-llama/Llama-3.2-3B-Instruct",
        description="Base model identifier"
    )

    # QLoRA hyperparams
    lora_r: int = Field(default=16, description="LoRA rank for fine-tuning")
    lora_alpha: int = Field(default=32, description="LoRA alpha for scaling")
    lora_dropout: float = Field(default=0.05, description="LoRA dropout rate")
    quant_type: str = Field(default="nf4", description="Quantization type (nf4 or fp4)")
    use_double_quant: bool = Field(default=True, description="Whether to use double quantization")
    target_modules: str = Field(default="all-linear", description="Target modules for LoRA")

    learning_rate: float = Field(default=2e-4, description="Learning rate for training")
    num_epochs: int = Field(default=3, description="Number of training epochs")
    max_seq_length: int = Field(default=4096, description="Maximum sequence length for training")
    warmup_ratio: float = Field(default=0.03, description="Warmup ratio")
    lr_scheduler_type: str = Field(default="cosine", description="LR scheduler type")
    optimizer_type: str = Field(default="paged_adamw_8bit", description="Optimizer type")

    max_rounds: int = Field(default=2, description="Maximum refinement rounds")
    confidence_threshold: float = Field(default=0.7, description="Confidence threshold for refinement")
    max_jobs_per_round: int = Field(default=20, description="Maximum jobs per round")

    # like A4 HW LLM-as-judge
    judge_model: str = Field(default="deepseek-chat", description="LLM-as-judge model")
    cost_per_input_token: float = Field(
        default=0.14 / 1_000_000,
        description="Cost per input token (DeepSeek V3)"
    )
    cost_per_output_token: float = Field(
        default=0.28 / 1_000_000,
        description="Cost per output token (DeepSeek V3)"
    )

    adapter_paths: Dict[str, str] = Field(
        default_factory=lambda: {
            "orchestrator": "mosa/adapters/orchestrator",
            "extractor":    "mosa/adapters/extractor",
            "calculator":   "mosa/adapters/calculator",
            "reasoner":     "mosa/adapters/reasoner",
            "synthesizer":  "mosa/adapters/synthesizer",
        },
        description="Paths to trained LoRA adapters (generic, all-benchmark)"
    )

    def get_adapter_path(self, agent_type: str, benchmark: str | None = None) -> str:
        if benchmark:
            bm_path = f"{self.adapters_dir}/{benchmark}/{agent_type}"
            if Path(bm_path).exists():
                return bm_path
        return self.adapter_paths.get(agent_type, f"{self.adapters_dir}/{agent_type}")

    gcp_project_id: str = Field(
        default_factory=lambda: os.getenv("GCP_PROJECT_ID", os.getenv("GCP_PROJECT_NAME", "")),
        description="GCP project ID"
    )
    moonshot_api_key: str = Field(
        default_factory=lambda: os.getenv("MOONSHOT_API_KEY", ""),
        description="Moonshot API key"
    )
    openai_api_key: str = Field(
        default_factory=lambda: os.getenv("OPENAI_API_KEY", ""),
        description="OpenAI API key"
    )

    data_dir: str = Field(default="mosa/data", description="Directory for benchmark data")
    results_dir: str = Field(default="mosa/results", description="Directory for results")
    adapters_dir: str = Field(default="mosa/adapters", description="Directory for trained adapters")

    self_consistency_samples: int = Field(
        default=3, description="Number of self-consistency samples for trace generation"
    )
    self_consistency_threshold: int = Field(
        default=2, description="Agreement threshold for self-consistency"
    )

    vllm_host: str = Field(default="localhost", description="vLLM server host")
    vllm_port: int = Field(default=8000, description="vLLM server port")

    trace_model: str = Field(default="deepseek-chat", description="Model for trace generation")
    trace_cost_per_input_token: float = Field(
        default=0.14 / 1_000_000, description="Cost per input token (DeepSeek V3)"
    )
    trace_cost_per_output_token: float = Field(
        default=0.28 / 1_000_000, description="Cost per output token (DeepSeek V3)"
    )
    trace_budget_limit_usd: float = Field(
        default=88.0, description="Maximum budget for trace generation"
    )

    model_config = ConfigDict(env_file=".env", env_file_encoding="utf-8")

    @property
    def vllm_url(self) -> str:
        return f"http://{self.vllm_host}:{self.vllm_port}/v1"
