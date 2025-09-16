import os
from typing import List, Dict, Any

import torch
from datasets import load_dataset
from datasets import Image as HfImage

from peft import LoraConfig
from trl import SFTConfig, SFTTrainer
from transformers import (
    AutoModelForImageTextToText,
    AutoProcessor,
    BitsAndBytesConfig,
)

# -----------------------------
# H100-optimized training config
# -----------------------------
TRAIN_CONFIG = {
    "num_train_epochs": 3,                 # iterate faster; increase later if needed
    "learning_rate": 2e-4,
    "per_device_train_batch_size": 32,     # H100: try 32–64; increase if VRAM allows
    "per_device_eval_batch_size": 32,
    "gradient_accumulation_steps": 1,      # prefer large microbatches over accumulation
    "logging_steps": 500,                  # reduce Python overhead
    "eval_strategy": "epoch",              # validate once per epoch (fast)
    "save_strategy": "epoch",
    "dataloader_num_workers": 16,          # keep H100 fed
    "prefetch_factor": 8,
}

# Toggle this if you need to save VRAM (4-bit may be slower than BF16 on H100).
USE_4BIT = False

OUTPUT_DIR = "medgemma-4b-it-sft-lora-crc100k-h100"
MODEL_ID = "google/medgemma-4b-it"
LEARNING_RATE = 2e-4

# -----------------------------
# Domain labels / prompt
# -----------------------------
LESION_CLASSES = [
    "A: glottic cancer",
    "B: granuloma",
    "C: normal",
    "D: reinke edema",
    "E: vocal cord cyst",
    "F: vocal cord leukoplakia",
    "G: vocal cord nodules",
    "H: vocal cord polyps",
]
OPTIONS_TEXT = "\n".join(LESION_CLASSES)
PROMPT = f"What is the most likely lesion type shown in the image?\n{OPTIONS_TEXT}"


def setup_model_and_processor(model_id: str):
    """Initialize model + processor (H100-optimized)."""

    model_kwargs: Dict[str, Any] = {
        "attn_implementation": "flash_attention_2",
        "device_map": "auto",
        "dtype": torch.bfloat16,  # explicit dtype kwarg name for newer transformers
    }

    if USE_4BIT:
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )

    # Hopper-friendly math settings
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    # Load
    model = AutoModelForImageTextToText.from_pretrained(model_id, **model_kwargs)
    processor = AutoProcessor.from_pretrained(model_id)
    processor.tokenizer.padding_side = "right"

    # Align generation config with tokenizer (avoids warnings)
    if getattr(processor.tokenizer, "eos_token_id", None) is not None:
        model.generation_config.eos_token_id = processor.tokenizer.eos_token_id
    if getattr(processor.tokenizer, "bos_token_id", None) is not None:
        model.generation_config.bos_token_id = processor.tokenizer.bos_token_id
    if getattr(processor.tokenizer, "pad_token_id", None) is not None:
        model.generation_config.pad_token_id = processor.tokenizer.pad_token_id

    # Compile (big speedup after warmup on H100)
    try:
        model = torch.compile(model, mode="max-autotune")
        print("✅ torch.compile enabled (max-autotune)")
    except Exception as e:
        print(f"⚠️ torch.compile skipped: {e}")

    print("✅ Model and processor loaded")
    return model, processor


def create_peft_config():
    """Create PEFT (LoRA) configuration (kept same as yours)."""
    return LoraConfig(
        lora_alpha=16,
        lora_dropout=0.05,
        r=16,
        bias="none",
        target_modules="all-linear",
        task_type="CAUSAL_LM",
        modules_to_save=["lm_head", "embed_tokens"],
    )


def build_messages(label_id: int) -> List[Dict[str, Any]]:
    return [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": PROMPT},
            ],
        },
        {
            "role": "assistant",
            "content": [{"type": "text", "text": LESION_CLASSES[label_id]}],
        },
    ]


def main():
    model, processor = setup_model_and_processor(MODEL_ID)

    # -----------------------------
    # Load dataset and decode images once
    # -----------------------------
    # Replace with your dataset path
    data = load_dataset("/data1/hf_Laryngoscope8/data")

    # Make sure "image" column is decoded to PIL once
    data = data.cast_column("image", HfImage(decode=True))

    # -----------------------------
    # Pre-tokenize & pre-image-process (batched, multi-proc)
    # -----------------------------
    # We push the heavy work out of the collator to speed up the training loop.
    def preprocess_batch(batch):
        # Build chat texts for each sample
        texts: List[str] = []
        for lid in batch["label_id"]:
            msgs = build_messages(int(lid))
            txt = processor.apply_chat_template(
                msgs, add_generation_prompt=False, tokenize=False
            ).strip()
            texts.append(txt)

        # Processor expects list of list of PIL images for multimodal chat (one image per sample)
        images = [[img.convert("RGB")] for img in batch["image"]]

        processed = processor(
            text=texts,
            images=images,
            return_tensors="pt",  # torch tensors for speed
            padding=True,
        )

        input_ids = processed["input_ids"]
        attention_mask = processed["attention_mask"]
        pixel_values = processed["pixel_values"]

        # Labels: mask out pads & image tokens
        labels = input_ids.clone()

        # Mask PAD
        pad_id = processor.tokenizer.pad_token_id
        if pad_id is not None:
            labels[labels == pad_id] = -100

        # Mask Beginning-Of-Image special token (if present)
        boi_id = None
        try:
            boi_tok = processor.tokenizer.special_tokens_map.get("boi_token", None)
            if boi_tok is not None:
                boi_id = processor.tokenizer.convert_tokens_to_ids(boi_tok)
        except Exception:
            boi_id = None
        if boi_id is not None and boi_id != -1:
            labels[labels == boi_id] = -100

        # Some models inject extra special ids; if you know a specific id to ignore:
        IGNORE_ID = 262144
        labels[labels == IGNORE_ID] = -100
        # Return tensors (Datasets can keep torch tensors; we also set with_format below)
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "pixel_values": pixel_values,
            "labels": labels,
        }

    # Run preprocessing in parallel on CPU
    data = data.map(
        preprocess_batch,
        batched=True,
        num_proc=os.cpu_count(),
        remove_columns=data["train"].column_names,  # keep only tensors we need
        desc="Preprocessing dataset",
    )

    # Tell datasets to hand back torch tensors directly
    columns = ["input_ids", "attention_mask", "pixel_values", "labels"]
    data = data.with_format(type="torch", columns=columns)

    # -----------------------------
    # Collator: trivial stacking
    # -----------------------------
    def collate_fn(examples):
        # examples are already dicts of torch tensors with the same shapes
        batch = {}
        for k in columns:
            batch[k] = torch.stack([ex[k] for ex in examples], dim=0)
        return batch

    # -----------------------------
    # Trainer args (H100 tuned)
    # -----------------------------
    training_args = SFTConfig(
        output_dir=OUTPUT_DIR,
        num_train_epochs=TRAIN_CONFIG["num_train_epochs"],
        learning_rate=LEARNING_RATE,
        per_device_train_batch_size=TRAIN_CONFIG["per_device_train_batch_size"],
        per_device_eval_batch_size=TRAIN_CONFIG["per_device_eval_batch_size"],
        gradient_accumulation_steps=TRAIN_CONFIG["gradient_accumulation_steps"],

        # H100: prefer speed over memory if VRAM allows
        gradient_checkpointing=False,

        # BF16 path (fast & stable on Hopper)
        bf16=True,

        optim="adamw_torch_fused",
        lr_scheduler_type="linear",
        warmup_ratio=0.03,
        max_grad_norm=0.3,

        # Keep GPU busy; minimize overhead
        logging_steps=TRAIN_CONFIG["logging_steps"],
        eval_strategy=TRAIN_CONFIG["eval_strategy"],
        save_strategy=TRAIN_CONFIG["save_strategy"],
        save_safetensors=True,

        # Dataloader performance knobs
        dataloader_num_workers=TRAIN_CONFIG["dataloader_num_workers"],
        dataloader_pin_memory=True,
        dataloader_persistent_workers=True,
        prefetch_factor=TRAIN_CONFIG["prefetch_factor"],

        # Cleaner runs while iterating
        push_to_hub=False,
        report_to="none",

        # TRL / Transformers misc
        remove_unused_columns=False,
        label_names=["labels"],
    )

    # -----------------------------
    # PEFT (LoRA)
    # -----------------------------
    peft_config = create_peft_config()

    # -----------------------------
    # Trainer
    # -----------------------------
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=data["train"],
        eval_dataset=data.get("validation", None),
        peft_config=peft_config,
        processing_class=processor,
        data_collator=collate_fn,
    )

    # -----------------------------
    # Train & Save
    # -----------------------------
    trainer.train()
    trainer.save_model(OUTPUT_DIR)
    print(f"✅ Training complete. Model saved to: {OUTPUT_DIR}")

    

if __name__ == "__main__":
    main()
