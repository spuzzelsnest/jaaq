from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments
from peft import LoraConfig, get_peft_model
import torch
from datasets import load_dataset
import json

# Load your dataset
with open("jaaq/fineTuning/data/dataset.json", "r") as f:
    dataset = json.load(f)

# Convert dataset to Hugging Face dataset format
dataset = {"input": [item["input"] for item in dataset], "output": [item["output"] for item in dataset]}

# Load model and tokenizer
model_name = "microsoft/phi-2"  # Example model
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)

# Apply LoRA
lora_config = LoraConfig(
    r=8,
    lora_alpha=32,
    target_modules=["query_key_value"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)
model = get_peft_model(model, lora_config)

# Tokenize dataset
def tokenize_function(examples):
    inputs = examples["input"]
    outputs = examples["output"]
    model_inputs = tokenizer(inputs, max_length=128, truncation=True, padding="max_length")
    labels = tokenizer(outputs, max_length=128, truncation=True, padding="max_length")
    model_inputs["labels"] = labels["input_ids"]
    return model_inputs

tokenized_dataset = Dataset.from_dict(dataset).map(tokenize_function, batched=True)

# Fine-tune
training_args = TrainingArguments(
    output_dir="jaaq/fineTuning/model",
    per_device_train_batch_size=2,
    num_train_epochs=3,
    save_strategy="epoch",
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset,
)

trainer.train()
trainer.save_model("jaaq/fineTuning/model")
tokenizer.save_pretrained("jaaq/fineTuning/model")
