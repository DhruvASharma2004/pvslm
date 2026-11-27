#!/usr/bin/env python3
"""
PV-SLM concept prototype
Module 5: Fine-tuning scaffold (QLoRA SFT, then DPO)

STATUS: NOT RUN. No model has been trained. This script shows the planned training
setup and has not been executed on a GPU. The 6 DEV examples written by
data_pipeline.py only demonstrate the data format; a real run would need thousands of
expert-labelled cases, a licensed MedDRA dictionary, and an independent test set.

  python3 train_pv_slm.py --estimate-only   # prints adapter size and rough memory needs (CPU)
  python3 train_pv_slm.py                   # GPU run (needs torch, transformers, peft, trl,
                                            # bitsandbytes, datasets and access to the base model)
"""

import argparse
import json
import os
from datetime import datetime, timezone
from typing import Any, Dict

from model_architecture import PVSLMConfig

# Llama-3.1-8B shape (from the published model config)
LLAMA31_8B = {"n_layers": 32, "d_model": 4096, "d_kv": 1024, "d_ff": 14336, "n_params": 8_030_261_248}


def estimate_adapter_and_memory(cfg: PVSLMConfig) -> Dict[str, Any]:
    """LoRA parameter count is exact for the listed target modules.
    Memory figures are rough planning estimates, not measurements."""
    s, r = LLAMA31_8B, cfg.lora_r
    per_layer = (
        r * (s["d_model"] + s["d_model"])        # q_proj
        + 2 * r * (s["d_model"] + s["d_kv"])     # k_proj, v_proj
        + r * (s["d_model"] + s["d_model"])      # o_proj
        + 3 * r * (s["d_model"] + s["d_ff"])     # gate, up, down
    )
    lora_params = s["n_layers"] * per_layer
    base_4bit_gb = s["n_params"] * 0.5 / 1024 ** 3
    return {
        "base_model": cfg.base_model,
        "base_parameters": s["n_params"],
        "lora_rank": r,
        "trainable_lora_parameters": lora_params,
        "trainable_percent": round(100 * lora_params / s["n_params"], 2),
        "rough_4bit_weight_memory_gb": round(base_4bit_gb, 1),
        "rough_note": "Training also needs activation and optimizer memory; a 24 GB GPU is a "
                      "reasonable starting assumption for QLoRA on an 8B model, to be confirmed by a run.",
    }


def run_training(cfg: PVSLMConfig, data_dir: str, output_dir: str) -> None:
    import torch
    from datasets import load_dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import DPOConfig, DPOTrainer, SFTConfig, SFTTrainer

    tokenizer = AutoTokenizer.from_pretrained(cfg.base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        cfg.base_model,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True),
        device_map="auto",
    )
    lora = LoraConfig(r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
                      target_modules=cfg.target_modules, bias="none", task_type="CAUSAL_LM")

    sft_data = load_dataset("json", data_files=os.path.join(data_dir, "pv_slm_sft_train.jsonl"))["train"]
    sft = SFTTrainer(
        model=model,
        train_dataset=sft_data,
        peft_config=lora,
        processing_class=tokenizer,
        args=SFTConfig(output_dir=os.path.join(output_dir, "sft"), per_device_train_batch_size=2,
                       gradient_accumulation_steps=8, learning_rate=2e-4, num_train_epochs=3,
                       bf16=True, logging_steps=10, max_length=cfg.max_seq_length),
    )
    sft.train()
    sft.save_model(os.path.join(output_dir, "sft_adapter"))

    dpo_data = load_dataset("json", data_files=os.path.join(data_dir, "pv_slm_dpo_preferences.jsonl"))["train"]
    dpo = DPOTrainer(
        model=sft.model,
        train_dataset=dpo_data,
        processing_class=tokenizer,
        args=DPOConfig(output_dir=os.path.join(output_dir, "dpo"), per_device_train_batch_size=1,
                       gradient_accumulation_steps=8, learning_rate=5e-6, num_train_epochs=1,
                       beta=0.1, bf16=True, logging_steps=10),
    )
    dpo.train()
    dpo.save_model(os.path.join(output_dir, "dpo_adapter"))


def main() -> None:
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description="PV-SLM fine-tuning scaffold (not yet run)")
    ap.add_argument("--estimate-only", action="store_true")
    ap.add_argument("--data-dir", default=os.path.join(here, "artifacts", "data"))
    ap.add_argument("--output-dir", default=os.path.join(here, "artifacts", "checkpoints"))
    args = ap.parse_args()

    cfg = PVSLMConfig()
    if args.estimate_only:
        os.makedirs(args.output_dir, exist_ok=True)
        info = {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "status": "ESTIMATE ONLY - NO TRAINING HAS BEEN RUN",
            "estimates": estimate_adapter_and_memory(cfg),
            "planned_hyperparameters": {"sft_lr": 2e-4, "dpo_lr": 5e-6, "dpo_beta": 0.1,
                                        "quantization": "4-bit NF4, double quantization"},
        }
        with open(os.path.join(args.output_dir, "adapter_training_manifest.json"), "w") as fh:
            json.dump(info, fh, indent=2)
        print(json.dumps(info, indent=2))
    else:
        run_training(cfg, args.data_dir, args.output_dir)


if __name__ == "__main__":
    main()
