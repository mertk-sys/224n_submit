import json
import os
from pathlib import Path

import modal

app = modal.App("mosa-training")
checkpoint_vol = modal.Volume.from_name("mosa-checkpoints", create_if_missing=True)

LOCAL_MOSA_DIR = Path(__file__).resolve().parent.parent

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install_from_requirements(str(LOCAL_MOSA_DIR / "requirements.txt"))
    .add_local_dir(LOCAL_MOSA_DIR, remote_path="/root/mosa")
)

_FUNCTION_KWARGS = dict(
    image=image,
    secrets=[modal.Secret.from_name("huggingface")],
    timeout=14400,  # 4 hours
    volumes={"/checkpoints": checkpoint_vol},
)


def _run_training(agent_type, benchmark, epochs, batch_size, grad_accum,
                  lr, max_seq_length, eval_steps, seed, loss_mode,
                  lora_r, lora_alpha, lora_dropout):
    import sys
    sys.path.insert(0, "/root")

    import huggingface_hub
    token = os.environ.get("HF_TOKEN")
    if token:
        huggingface_hub.login(token=token)

    from mosa.training.train_adapter import train

    if benchmark:
        output_dir = f"/checkpoints/{benchmark}/{agent_type}_adapter"
    else:
        output_dir = f"/checkpoints/{agent_type}_adapter"

    trainer = train(
        output_dir=output_dir,
        base_dir="/root/mosa",
        max_seq_length=max_seq_length,
        num_epochs=epochs,
        batch_size=batch_size,
        grad_accum=grad_accum,
        learning_rate=lr,
        agent_type=agent_type,
        benchmark=benchmark or None,
        eval_steps=eval_steps,
        seed=seed,
        loss_mode=loss_mode,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
    )

    checkpoint_vol.commit()
    print(f"\nAdapter saved to Modal volume: {output_dir}")

    logs = trainer.state.log_history
    return {
        "agent_type": agent_type,
        "benchmark": benchmark or "all",
        "output_dir": output_dir,
        "num_train_steps": trainer.state.global_step,
        "final_train_loss": logs[-1].get("train_loss"),
        "loss_mode": loss_mode,
        "logs": logs,
    }


@app.function(gpu="A10G", **_FUNCTION_KWARGS)
def train_a10g(agent_type="extractor", benchmark="", epochs=3, batch_size=2,
               grad_accum=8, lr=2e-4, max_seq_length=4096, eval_steps=50,
               seed=42, loss_mode="response_only",
               lora_r=0, lora_alpha=0, lora_dropout=0.0):
    return _run_training(agent_type, benchmark, epochs, batch_size, grad_accum,
                         lr, max_seq_length, eval_steps, seed, loss_mode,
                         lora_r, lora_alpha, lora_dropout)


@app.function(gpu="A100-80GB", **_FUNCTION_KWARGS)
def train_a100(agent_type="extractor", benchmark="", epochs=3, batch_size=4,
               grad_accum=4, lr=2e-4, max_seq_length=4096, eval_steps=50,
               seed=42, loss_mode="response_only",
               lora_r=0, lora_alpha=0, lora_dropout=0.0):
    return _run_training(agent_type, benchmark, epochs, batch_size, grad_accum,
                         lr, max_seq_length, eval_steps, seed, loss_mode,
                         lora_r, lora_alpha, lora_dropout)


@app.local_entrypoint()
def main(
    agent_type: str = "extractor",
    benchmark: str = "",
    epochs: int = 3,
    batch_size: int = 2,
    grad_accum: int = 8,
    lr: float = 2e-4,
    max_seq_length: int = 4096,
    eval_steps: int = 50,
    seed: int = 42,
    loss_mode: str = "response_only",
    gpu: str = "A10G",
    lora_r: int = 0,
    lora_alpha: int = 0,
    lora_dropout: float = 0.0,
):
    bm_label = benchmark or "all"
    gpu_upper = gpu.upper()

    print(f"\n{'='*55}")
    print(f"  MoSA QLoRA Training — {agent_type} [{bm_label}]")
    print(f"  GPU={gpu_upper}  epochs={epochs}  batch={batch_size}  grad_accum={grad_accum}")
    print(f"  lr={lr}  max_seq={max_seq_length}  loss_mode={loss_mode}")
    if lora_r:
        print(f"  lora_r={lora_r}  lora_alpha={lora_alpha}  lora_dropout={lora_dropout}")
    print(f"{'='*55}\n")

    kwargs = dict(
        agent_type=agent_type,
        benchmark=benchmark,
        epochs=epochs,
        batch_size=batch_size,
        grad_accum=grad_accum,
        lr=lr,
        max_seq_length=max_seq_length,
        eval_steps=eval_steps,
        seed=seed,
        loss_mode=loss_mode,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
    )

    if gpu_upper.startswith("A100"):
        result = train_a100.remote(**kwargs)
    else:
        result = train_a10g.remote(**kwargs)

    print(f"\n{'='*55}")
    print(f"  Training complete!")
    print(f"  Steps:          {result['num_train_steps']}")
    print(f"  Final train loss: {result['final_train_loss']}")
    print(f"  Adapter on volume: {result['output_dir']}")
    print(f"{'='*55}")

    if benchmark:
        local_adapter_dir = LOCAL_MOSA_DIR / "adapters" / benchmark / agent_type
    else:
        local_adapter_dir = LOCAL_MOSA_DIR / "adapters" / agent_type
    local_adapter_dir.mkdir(parents=True, exist_ok=True)

    remote_dir = result["output_dir"].removeprefix("/checkpoints/")
    print(f"\nDownloading adapter from volume to {local_adapter_dir}...")

    try:
        downloaded = 0
        for entry in checkpoint_vol.listdir(remote_dir):
            local_name = entry.path.removeprefix(remote_dir).lstrip("/")
            local_path = local_adapter_dir / local_name
            if entry.type == modal.volume.FileEntryType.FILE:
                data = b""
                for chunk in checkpoint_vol.read_file(entry.path):
                    data += chunk
                local_path.parent.mkdir(parents=True, exist_ok=True)
                local_path.write_bytes(data)
                downloaded += 1
        print(f"Downloaded {downloaded} files to {local_adapter_dir}")
    except modal.exception.NotFoundError:
        print(f"\nAdapter directory not found on volume: {remote_dir}")
        print("  This usually means the training function crashed before")
        print("  checkpoint_vol.commit() ran. Re-run training to fix.")
        return

    logs_path = local_adapter_dir / "training_logs.json"
    with open(logs_path, "w") as f:
        json.dump(result["logs"], f, indent=2)
    print(f"Training logs saved to {logs_path}")
