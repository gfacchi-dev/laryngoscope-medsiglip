import os
from datasets import load_dataset
import torch
from transformers import AutoProcessor, AutoModel
from torchvision.transforms import Compose, Resize, ToTensor, Normalize, InterpolationMode

def main():
    data = load_dataset("/data1/hf_Laryngoscope8/data")
    
    model_id = "google/medsiglip-448"

    model = AutoModel.from_pretrained(model_id)
    processor = AutoProcessor.from_pretrained(model_id, use_fast=True)
    
    size = processor.image_processor.size["height"]
    mean = processor.image_processor.image_mean
    std = processor.image_processor.image_std
    
    _transform = Compose([
        Resize((size, size), interpolation=InterpolationMode.BILINEAR),
        ToTensor(),
        Normalize(mean=mean, std=std),
    ])
    
    CLASSES = [
        "Glottic Cancer",
        "Granuloma",
        "Vocal Cord Nodules",
        "Vocal Cord Polyps",
        "Vocal Cord Cyst",
        "Normal",
        "Vocal Cord Leukopkia",
        "Reinke Edema"
    ]
    
    def preprocess(examples):
        pixel_values = [_transform(image.convert("RGB")) for image in examples["image"]]
        captions = [CLASSES[label] for label in examples["label_id"]]
        inputs = processor.tokenizer(
            captions,
            max_length=64,
            padding="max_length",
            truncation=True,
            return_attention_mask=True,
        )
        inputs["pixel_values"] = pixel_values
        return inputs

    data = data.map(preprocess, batched=True, remove_columns=["image", 'appearence', 'location', 'side', 'label_id', 'label', 'patient_id'], num_proc=os.cpu_count())

    def collate_fn(examples):
        pixel_values = torch.tensor([example["pixel_values"] for example in examples])
        input_ids = torch.tensor([example["input_ids"] for example in examples])
        attention_mask = torch.tensor([example["attention_mask"] for example in examples])
        return {
            "pixel_values": pixel_values,
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "return_loss": True,
        }
        
    from transformers import TrainingArguments

    num_train_epochs = 2  # @param {type: "number"}
    learning_rate = 1e-4  # @param {type: "number"}

    training_args = TrainingArguments(
        output_dir="medsiglip-448-ft-Laryngoscope8",  # Directory and Hub repository id to save the model to
        num_train_epochs=num_train_epochs,      # Number of training epochs
        per_device_train_batch_size=8,          # Batch size per device during training
        per_device_eval_batch_size=8,           # Batch size per device during evaluation
        gradient_accumulation_steps=8,          # Number of steps before performing a backward/update pass
        logging_steps=10,                       # Number of steps between logs
        save_strategy="epoch",                  # Save checkpoint every epoch
        eval_strategy="steps",                  # Evaluate every `eval_steps`
        eval_steps=10,                          # Number of steps between evaluations
        learning_rate=learning_rate,            # Learning rate
        weight_decay=0.01,                      # Weight decay to apply
        warmup_steps=5,                         # Number of steps for linear warmup from 0 to learning rate
        lr_scheduler_type="cosine",             # Use cosine learning rate scheduler
        push_to_hub=False,                       # Push model to Hub
        report_to="tensorboard",                # Report metrics to tensorboard
        dataloader_num_workers=os.cpu_count() // 2 or 4,   # start with 4–8
        dataloader_pin_memory=True,                         # default True, keep it
        dataloader_persistent_workers=True,                 # keeps workers alive
    )
    
    from transformers import Trainer

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=data["train"],
        eval_dataset=data["validation"],  # Use subset of validation set for faster run
        data_collator=collate_fn,
    )
    
    trainer.train()
    trainer.save_model()
    
    
if __name__ == "__main__":
    main()