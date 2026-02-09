import torch
from datasets import load_dataset
from transformers import (
    LayoutLMv3Processor, 
    LayoutLMv3ForSequenceClassification, 
    TrainingArguments, 
    Trainer,
    default_data_collator
)
from PIL import Image

# 1. Setup Device & Model Info
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model_id = "microsoft/layoutlmv3-base"

# 2. Load Dataset
dataset = load_dataset("imagefolder", data_dir="data")
labels = dataset["train"].features["label"].names
id2label = {v: k for v, k in enumerate(labels)}
label2id = {k: v for v, k in enumerate(labels)}

# 3. Initialize Processor
# apply_ocr=True uses Tesseract to get bounding boxes and text
processor = LayoutLMv3Processor.from_pretrained(model_id, apply_ocr=True)

def transform_examples(examples):
    images = [img.convert("RGB") for img in examples["image"]]
    
    # The processor does the heavy lifting: OCR -> Bboxes -> Tokenization
    encoding = processor(images, truncation=True, padding="max_length")
    encoding["label"] = examples["label"]
    return encoding

# Apply preprocessing (on-the-fly to save RAM)
train_dataset = dataset["train"].with_transform(transform_examples)
test_dataset = dataset["test"].with_transform(transform_examples)

# 4. Initialize Model
model = LayoutLMv3ForSequenceClassification.from_pretrained(
    model_id, 
    num_labels=len(labels),
    id2label=id2label,
    label2id=label2id
).to(device)

# 5. Define Training Arguments
training_args = TrainingArguments(
    output_dir="models/checkpoints",
    per_device_train_batch_size=2, # Keep small for CPU/low VRAM
    num_train_epochs=5,
    eval_strategy="epoch",
    save_strategy="epoch",
    logging_steps=10,
    learning_rate=2e-5,
    remove_unused_columns=False, # Required for LayoutLMv3 to keep pixel_values
    push_to_hub=False,
    use_cpu=(device.type == 'cpu')
)

# 6. Start Training
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset,
    tokenizer=processor,
    data_collator=default_data_collator,
)

trainer.train()
# 2. Save the Best Model (which is now loaded in the trainer)
# This will save model weights, config, and the processor/tokenizer
trainer.save_model("models/best_model")

# 3. Save the processor separately to ensure it's in the same folder
processor.save_pretrained("models/pre_model")