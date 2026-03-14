import argparse
import json
import logging
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, TrainerCallback
from peft import LoraConfig, prepare_model_for_kbit_training
from trl import SFTTrainer, SFTConfig

from mosa.config.config import MoSAConfig
from mosa.training.prepare_data import prepare_dataset

logger = logging.getLogger(__name__)


class VerboseProgressCallback(TrainerCallback):

    def __init__(self, total_steps: int, num_train_examples: int):
        super().__init__()
        self.total_steps = total_steps
        self.num_train_examples = num_train_examples
        self.train_start_time = None
        self.prev_train_loss = None
        self.prev_eval_loss = None
        self.best_eval_loss = float("inf")
        self.best_eval_step = 0
        self.epoch_losses = []
        self.current_epoch = 0

    def on_train_begin(self, args, state, control, **kwargs):
        self.train_start_time = time.time()
        print(f"\n{'━' * 62}")
        print(f"  TRAINING STARTED — {self.total_steps} optimizer steps")
        print(f"  {self.num_train_examples} examples, effective batch = "
              f"{args.per_device_train_batch_size * args.gradient_accumulation_steps}")
        print(f"{'━' * 62}\n")

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is None or "loss" not in logs:
            return

        step = state.global_step
        epoch = logs.get("epoch", 0)
        loss = logs["loss"]
        lr = logs.get("learning_rate", 0)
        grad_norm = logs.get("grad_norm", None)

        if self.prev_train_loss is not None:
            delta = loss - self.prev_train_loss
            delta_str = f"{'+'if delta >= 0 else ''}{delta:.4f}"
        else:
            delta_str = "n/a"
        self.prev_train_loss = loss
        self.epoch_losses.append(loss)

        pct = (step / self.total_steps) * 100 if self.total_steps > 0 else 0
        elapsed = time.time() - self.train_start_time if self.train_start_time else 0
        if step > 0 and elapsed > 0:
            secs_per_step = elapsed / step
            eta_secs = (self.total_steps - step) * secs_per_step
            eta_str = f"{eta_secs / 60:.0f} min"
            samples_per_sec = (
                step * args.per_device_train_batch_size * args.gradient_accumulation_steps
            ) / elapsed
        else:
            eta_str = "calculating..."
            samples_per_sec = 0

        if torch.cuda.is_available():
            mem_used = torch.cuda.memory_allocated() / 1e9
            mem_total = torch.cuda.get_device_properties(0).total_memory / 1e9
            mem_str = f"{mem_used:.1f} / {mem_total:.1f} GB ({mem_used/mem_total*100:.0f}%)"
        else:
            mem_str = "N/A"

        print(f"{'─' * 62}")
        print(f"  Step {step}/{self.total_steps}  |  Epoch {epoch:.2f}  |  {pct:.1f}%")
        print(f"  Train loss:     {loss:.4f}  (delta: {delta_str})")
        print(f"  Learning rate:  {lr:.2e}")
        if grad_norm is not None:
            warn = "  ⚠ HIGH" if grad_norm > 5.0 else ""
            print(f"  Grad norm:      {grad_norm:.3f}{warn}")
        print(f"  Speed:          {samples_per_sec:.1f} samples/sec")
        print(f"  GPU memory:     {mem_str}")
        print(f"  ETA:            {eta_str}")
        print(f"{'─' * 62}")

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        if metrics is None or "eval_loss" not in metrics:
            return

        eval_loss = metrics["eval_loss"]
        step = state.global_step

        is_best = eval_loss < self.best_eval_loss
        if is_best:
            self.best_eval_loss = eval_loss
            self.best_eval_step = step

        train_loss = self.prev_train_loss or 0
        gap = eval_loss - train_loss

        print(f"\n{'═' * 62}")
        print(f"  EVAL @ Step {step}  |  Epoch {state.epoch:.2f}")
        print(f"  Eval loss:      {eval_loss:.4f}  "
              f"(best: {self.best_eval_loss:.4f} @ step {self.best_eval_step})")
        print(f"  Train loss:     {train_loss:.4f}  (gap: {gap:+.4f})")
        print()
        print(f"  HEALTH CHECK:")

        if self.prev_eval_loss is not None:
            if eval_loss < self.prev_eval_loss:
                print(f"    ✓ Eval loss decreasing ({eval_loss:.4f} < {self.prev_eval_loss:.4f})")
            elif eval_loss > self.prev_eval_loss + 0.05:
                print(f"    ⚠ Eval loss INCREASED ({eval_loss:.4f} > {self.prev_eval_loss:.4f})")
            else:
                print(f"    ~ Eval loss flat ({eval_loss:.4f} ≈ {self.prev_eval_loss:.4f})")
        else:
            print(f"    ✓ First eval — baseline at {eval_loss:.4f}")

        if abs(gap) < 0.3:
            print(f"    ✓ Train-eval gap healthy ({gap:+.4f})")
        else:
            print(f"    ⚠ Train-eval gap large ({gap:+.4f}) — overfitting signal")

        if is_best:
            print(f"    ★ New best eval loss!")

        print(f"{'═' * 62}\n")
        self.prev_eval_loss = eval_loss

    def on_epoch_end(self, args, state, control, **kwargs):
        self.current_epoch += 1
        avg_loss = sum(self.epoch_losses) / len(self.epoch_losses) if self.epoch_losses else 0
        elapsed = time.time() - self.train_start_time if self.train_start_time else 0

        print(f"\n╔{'═' * 60}╗")
        print(f"  EPOCH {self.current_epoch} COMPLETE")
        print(f"  Avg train loss: {avg_loss:.4f}")
        if self.best_eval_loss < float('inf'):
            print(f"  Best eval loss: {self.best_eval_loss:.4f}")
        print(f"  Wall time:      {elapsed/60:.0f} min {elapsed%60:.0f} sec")
        print(f"╚{'═' * 60}╝\n")
        self.epoch_losses = []

    def on_train_end(self, args, state, control, **kwargs):
        elapsed = time.time() - self.train_start_time if self.train_start_time else 0

        final_train = None
        final_eval = None
        for entry in reversed(state.log_history):
            if final_train is None and "loss" in entry:
                final_train = entry["loss"]
            if final_eval is None and "eval_loss" in entry:
                final_eval = entry["eval_loss"]
            if final_train is not None and final_eval is not None:
                break

        print(f"\n╔{'═' * 60}╗")
        print(f"  TRAINING COMPLETE")
        print(f"  Time:           {int(elapsed//60)} min {int(elapsed%60)} sec")
        print(f"  Steps:          {state.global_step}")
        if final_train is not None:
            print(f"  Final train:    {final_train:.4f}")
        if self.best_eval_loss < float('inf'):
            print(f"  Best eval:      {self.best_eval_loss:.4f} (step {self.best_eval_step})")
        if final_eval is not None:
            print(f"  Final eval:     {final_eval:.4f}")
        if final_train and final_eval:
            gap = final_eval - final_train
            label = "healthy" if abs(gap) < 0.3 else "OVERFITTING"
            print(f"  Gap:            {gap:+.4f} ({label})")
        print(f"╚{'═' * 60}╝")


def train(
    output_dir: str = "mosa/adapters/extractor",
    base_dir: str = ".",
    max_seq_length: int = 4096,
    num_epochs: int = 3,
    batch_size: int = 2,
    grad_accum: int = 8,
    learning_rate: float = 2e-4,
    agent_type: str = "extractor",
    benchmark: str | None = None,
    eval_steps: int = 50,
    logging_steps: int = 10,
    seed: int = 42,
    loss_mode: str = "response_only",
    lora_r: int = 0,
    lora_alpha: int = 0,
    lora_dropout: float = 0.0,
):
    cfg = MoSAConfig()

    if lora_r > 0:
        cfg.lora_r = lora_r
    if lora_alpha > 0:
        cfg.lora_alpha = lora_alpha
    if lora_dropout > 0:
        cfg.lora_dropout = lora_dropout

    bm_label = benchmark or "all"
    print(f"\n{'='*60}")
    print(f"MoSA QLoRA Training — {agent_type} [{bm_label}]")
    print(f"{'='*60}")
    print(f"  Base model:      {cfg.base_model}")
    print(f"  LoRA r={cfg.lora_r}, alpha={cfg.lora_alpha}, dropout={cfg.lora_dropout}")
    print(f"  Quantization:    4-bit {cfg.quant_type} (double={cfg.use_double_quant})")
    print(f"  Seq length:      {max_seq_length}")
    print(f"  Batch size:      {batch_size} x {grad_accum} = {batch_size * grad_accum}")
    print(f"  Epochs:          {num_epochs}")
    print(f"  Learning rate:   {learning_rate}")
    print(f"  Output:          {output_dir}")
    print(f"  Loss mode:       {loss_mode}")
    print(f"{'='*60}\n")

    print("[1/6] Preparing training data...")
    train_ds, _ = prepare_dataset(
        base_dir=base_dir,
        max_seq_length=max_seq_length,
        agent_type=agent_type,
        benchmark=benchmark,
        seed=seed,
    )
    effective_batch = batch_size * grad_accum
    total_steps = (len(train_ds) * num_epochs) // effective_batch

    print(f"\n  DATA SUMMARY ({bm_label} / {agent_type}):")
    print(f"    Train examples:  {len(train_ds):,}")
    print(f"    Estimated steps: {total_steps} total ({len(train_ds) // effective_batch}/epoch)")
    print(f"    Estimated time:  ~{total_steps * 0.35 / 60:.0f} min on A10G\n")

    print("[2/6] Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(cfg.base_model)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    print("[3/6] Loading base model with 4-bit quantization...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type=cfg.quant_type,
        bnb_4bit_use_double_quant=cfg.use_double_quant,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

    model = AutoModelForCausalLM.from_pretrained(
        cfg.base_model,
        quantization_config=bnb_config,
        device_map="auto",
        dtype=torch.bfloat16,
    )
    model = prepare_model_for_kbit_training(model)
    print(f"  Model loaded on {model.device}\n")

    print("[4/6] Configuring LoRA adapter...")
    lora_config = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=cfg.target_modules,
        task_type="CAUSAL_LM",
        bias="none",
    )

    print("[5/6] Setting up SFTTrainer...")
    sft_kwargs = dict(
        output_dir=output_dir,
        max_length=max_seq_length,

        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,

        num_train_epochs=num_epochs,
        learning_rate=learning_rate,
        warmup_steps=max(1, int(total_steps * cfg.warmup_ratio)),
        lr_scheduler_type=cfg.lr_scheduler_type,
        optim=cfg.optimizer_type,

        logging_steps=logging_steps,
        eval_strategy="no",

        save_strategy="epoch",
        save_total_limit=2,

        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},

        report_to="none",
        seed=seed,
    )

    if loss_mode == "response_only":
        sft_kwargs["completion_only_loss"] = True
        print(f"  Loss: response_only — masking prompt tokens\n")
    else:
        sft_kwargs["dataset_text_field"] = "text"
        sft_kwargs["completion_only_loss"] = False
        print(f"  Loss: full — loss on all tokens\n")

    sft_config = SFTConfig(**sft_kwargs)

    progress_cb = VerboseProgressCallback(total_steps, len(train_ds))

    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=train_ds,
        processing_class=tokenizer,
        peft_config=lora_config,
        callbacks=[progress_cb],
    )

    print(f"  ~{total_steps} optimizer steps\n")

    print("[6/6] Starting training...\n")
    trainer.train()

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)

    metadata = {
        "agent_type": agent_type,
        "benchmark": benchmark or "all",
        "base_model": cfg.base_model,
        "lora_r": cfg.lora_r,
        "lora_alpha": cfg.lora_alpha,
        "lora_dropout": cfg.lora_dropout,
        "target_modules": cfg.target_modules,
        "max_seq_length": max_seq_length,
        "num_train_examples": len(train_ds),
        "num_epochs": num_epochs,
        "effective_batch_size": batch_size * grad_accum,
        "learning_rate": learning_rate,
        "loss_mode": loss_mode,
        "final_train_loss": trainer.state.log_history[-1].get("train_loss"),
    }

    eval_losses = [
        entry["eval_loss"]
        for entry in trainer.state.log_history
        if "eval_loss" in entry
    ]
    if eval_losses:
        metadata["best_eval_loss"] = min(eval_losses)
        metadata["final_eval_loss"] = eval_losses[-1]

    with open(output_path / "training_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"\n{'='*60}")
    print(f"Training complete!")
    print(f"  Adapter saved to: {output_dir}")
    if eval_losses:
        print(f"  Best eval loss:   {min(eval_losses):.4f}")
    print(f"{'='*60}\n")

    return trainer


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="QLoRA fine-tuning for MoSA agents")
    parser.add_argument("--output-dir", default=None,
                        help="Where to save the adapter (auto: mosa/adapters/[benchmark/]agent)")
    parser.add_argument("--base-dir", default=".",
                        help="Project root directory")
    parser.add_argument("--agent-type", default="extractor",
                        help="Agent type to train")
    parser.add_argument("--benchmark", default=None,
                        choices=["financebench", "longhealth", "qasper"],
                        help="Train on a single benchmark (default: all)")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=2,
                        help="Per-device batch size (reduce to 1 if OOM)")
    parser.add_argument("--grad-accum", type=int, default=8,
                        help="Gradient accumulation steps")
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--max-seq-length", type=int, default=4096)
    parser.add_argument("--eval-steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--loss-mode", default="response_only",
                        choices=["full", "response_only"],
                        help="Loss scheme: 'response_only' (paper) or 'full' (all tokens)")
    args = parser.parse_args()

    output_dir = args.output_dir
    if output_dir is None:
        if args.benchmark:
            output_dir = f"mosa/adapters/{args.benchmark}/{args.agent_type}"
        else:
            output_dir = f"mosa/adapters/{args.agent_type}"

    train(
        output_dir=output_dir,
        base_dir=args.base_dir,
        max_seq_length=args.max_seq_length,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        learning_rate=args.lr,
        agent_type=args.agent_type,
        benchmark=args.benchmark,
        eval_steps=args.eval_steps,
        seed=args.seed,
        loss_mode=args.loss_mode,
    )
