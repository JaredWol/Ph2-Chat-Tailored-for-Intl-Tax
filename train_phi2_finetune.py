import os
from datasets import load_dataset
from transformers import (
    AutoTokenizer, AutoModelForCausalLM,
    DataCollatorForLanguageModeling, Trainer,
    TrainingArguments
)
import torch

# 1️⃣ Load dataset
data = load_dataset("json", data_files="c:/Users/jared/Phi2_tax_finetune/tax_data.jsonl", split="train")

# 2️⃣ Load tokenizer & model (phi-1_5 for lighter memory usage)
model_id = "microsoft/phi-1_5"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id)
tokenizer.pad_token = tokenizer.eos_token
model.config.pad_token_id = tokenizer.eos_token_id

# 3️⃣ Tokenize
def tokenize_fn(example):
    text = f"### Question:\n{example['prompt']}\n\n### Answer:\n{example['response']}"
    return tokenizer(text, truncation=True, max_length=512)

tokenized = data.map(tokenize_fn, remove_columns=["prompt", "response"])

# 4️⃣ Prepare data collator
data_collator = DataCollatorForLanguageModeling(tokenizer, mlm=False)

# 5️⃣ Training arguments for CPU
training_args = TrainingArguments(
    output_dir="tax_phi1_5_finetuned",
    per_device_train_batch_size=1,
    gradient_accumulation_steps=1,
    num_train_epochs=1,
    learning_rate=2e-5,
    logging_steps=1,
    save_steps=100,
    save_total_limit=2,
    fp16=False,                     # Must stay False for CPU
    disable_tqdm=False,             # Show progress bar
    report_to="none"
)

# 6️⃣ Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized,
    data_collator=data_collator,
)

# 7️⃣ Start training
trainer.train()
trainer.save_model("tax_phi1_5_finetuned")
