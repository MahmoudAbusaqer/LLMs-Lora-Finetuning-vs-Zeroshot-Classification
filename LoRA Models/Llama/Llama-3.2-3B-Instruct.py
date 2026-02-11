import os
import time
import torch
import numpy as np
import random
from datasets import load_dataset, DatasetDict
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback,
    set_seed
)
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.utils.class_weight import compute_class_weight
from peft import LoraConfig, get_peft_model, TaskType

# Force usage of GPU 1 only
os.environ["CUDA_VISIBLE_DEVICES"] = "1"


# Enforce full determinism
def set_determinism(seed):
    """Set seeds and configurations to ensure deterministic behavior."""
    # Set Python's random seed
    random.seed(seed)

    # Set NumPy's random seed
    np.random.seed(seed)

    # Set PyTorch's random seed
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # Make CuDNN deterministic (slower, but reproducible)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # Set environment variables for deterministic behavior
    os.environ['PYTHONHASHSEED'] = str(seed)

    # Set transformers library seed
    set_seed(seed)


# Configuration - using the HF model directly
CONFIG = {
    "model_name": "meta-llama/Llama-3.2-3B-Instruct",  # Changed to Llama-3.2-3B-Instruct
    "data_file": "../3DatasetsCombined.csv",
    "seed": 42,
    "max_length": 128,
    "batch_size": 12,  # Adjusted for 3B model (between 1B and 8B sizes)
    "learning_rate": 2e-4,
    "weight_decay": 0.01,
    "epochs": 10,
    "early_stopping_patience": 3,
    "class_weight": True,
    "split_ratios": [0.8, 0.1, 0.1],
    # LoRA specific config
    "lora_r": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.1
}

# Call our full determinism function instead of just set_seed
set_determinism(CONFIG["seed"])


def load_and_split_data():
    dataset = load_dataset('csv', data_files=CONFIG["data_file"])['train']
    assert 'text' in dataset.column_names, "Missing 'text' column"
    assert 'class' in dataset.column_names, "Missing 'class' column"
    dataset = dataset.rename_column('class', 'label')
    splits = dataset.train_test_split(
        test_size=CONFIG["split_ratios"][1] + CONFIG["split_ratios"][2],
        seed=CONFIG["seed"]
    )
    val_test = splits['test'].train_test_split(
        test_size=CONFIG["split_ratios"][2] / (CONFIG["split_ratios"][1] + CONFIG["split_ratios"][2]),
        seed=CONFIG["seed"]
    )
    return DatasetDict({
        'train': splits['train'],
        'val': val_test['train'],
        'test': val_test['test']
    })


def get_class_weights(dataset):
    train_labels = dataset['train']['label']
    classes = np.unique(train_labels)
    weights = compute_class_weight('balanced', classes=classes, y=train_labels)
    return torch.tensor(weights, dtype=torch.float32)


class WeightedTrainer(Trainer):
    def __init__(self, class_weights=None, **kwargs):
        super().__init__(**kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits
        loss_fct = torch.nn.CrossEntropyLoss(
            weight=self.class_weights.to(model.device) if self.class_weights is not None else None)
        loss = loss_fct(logits.view(-1, model.config.num_labels), labels.view(-1))
        return (loss, outputs) if return_outputs else loss


def compute_metrics(p):
    preds = np.argmax(p.predictions, axis=1)
    return {
        "accuracy": accuracy_score(p.label_ids, preds),
        "f1": f1_score(p.label_ids, preds),
        "precision": precision_score(p.label_ids, preds),
        "recall": recall_score(p.label_ids, preds)
    }


def main():
    # Print memory stats
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            print(f"GPU {i}: {torch.cuda.get_device_name(i)}")
            print(f"Memory: {torch.cuda.get_device_properties(i).total_memory / 1e9:.2f} GB")
            print(f"Currently allocated: {torch.cuda.memory_allocated(i) / 1e9:.2f} GB")
            print(f"Cached: {torch.cuda.memory_reserved(i) / 1e9:.2f} GB")
            print("-" * 50)

    # Clean up any lingering GPU memory
    torch.cuda.empty_cache()

    dataset = load_and_split_data()
    class_weights = get_class_weights(dataset) if CONFIG["class_weight"] else None

    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(CONFIG["model_name"])
    if tokenizer.pad_token is None:
        tokenizer.add_special_tokens({'pad_token': '[PAD]'})
        tokenizer.pad_token = '[PAD]'
    tokenizer.padding_side = "left"

    print("Loading base model...")
    model = AutoModelForSequenceClassification.from_pretrained(
        CONFIG["model_name"],
        num_labels=2,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        ignore_mismatched_sizes=True
    )
    model.config.pad_token_id = tokenizer.pad_token_id
    model.resize_token_embeddings(len(tokenizer))

    # Set up LoRA configuration
    print("Applying LoRA adapters...")
    peft_config = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=CONFIG["lora_r"],
        lora_alpha=CONFIG["lora_alpha"],
        lora_dropout=CONFIG["lora_dropout"],
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none",
        inference_mode=False,
    )

    # Convert to PEFT model
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()  # Print info about trainable parameters

    def tokenize_function(examples):
        # Deterministic tokenization
        return tokenizer(
            examples["text"],
            padding="max_length",
            truncation=True,
            max_length=CONFIG["max_length"],
            return_tensors="pt"
        )

    # Ensure deterministic mapping for tokenization
    tokenized_datasets = dataset.map(
        tokenize_function,
        batched=True,
        batch_size=1000,  # Fixed batch size for consistency
        keep_in_memory=True,  # Avoid disk caching which can introduce non-determinism
        desc="Running tokenizer on dataset",
        num_proc=1  # Single process to ensure determinism
    )

    # Training arguments optimized for LoRA fine-tuning
    # Changed to use eval_loss instead of eval_f1 for early stopping
    training_args = TrainingArguments(
        output_dir="../results",
        do_eval=True,
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=CONFIG["learning_rate"],
        per_device_train_batch_size=CONFIG["batch_size"],
        per_device_eval_batch_size=CONFIG["batch_size"],
        num_train_epochs=CONFIG["epochs"],
        weight_decay=CONFIG["weight_decay"],
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",  # Changed from eval_f1 to eval_loss
        greater_is_better=False,  # Changed from True to False since we want to minimize loss
        bf16=True,
        gradient_accumulation_steps=3,  # Set to 3 for 3B model (between 2 for 1B and 4 for 8B)
        logging_dir="./logs",
        report_to="none",
        remove_unused_columns=False,
        ddp_find_unused_parameters=False,
        max_grad_norm=1.0,
        dataloader_pin_memory=False,
        optim="paged_adamw_8bit",  # Use 8-bit optimizer to save memory
        # Settings for determinism
        seed=CONFIG["seed"],
        data_seed=CONFIG["seed"],
        # Ensure deterministic data loading
        dataloader_num_workers=0  # Force single-process data loading
    )

    trainer = WeightedTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_datasets["train"],
        eval_dataset=tokenized_datasets["val"],
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=CONFIG["early_stopping_patience"])],
        class_weights=class_weights
    )

    start_time = time.time()
    trainer.train()
    training_time = time.time() - start_time

    print(f"\n{'=' * 40}\nFinal Evaluation\n{'=' * 40}")
    for split in ["train", "val", "test"]:
        results = trainer.evaluate(tokenized_datasets[split])
        print(f"\n{split.capitalize()} Results:")
        print(f"Accuracy: {results['eval_accuracy']:.4f}")
        print(f"F1: {results['eval_f1']:.4f}")
        print(f"Precision: {results['eval_precision']:.4f}")
        print(f"Recall: {results['eval_recall']:.4f}")

    print(f"\nTraining completed in {training_time // 60:.0f}m {training_time % 60:.2f}s")

    # Save the final model (adapter only)
    model_save_path = "./hate_speech_classifier_lora"
    model.save_pretrained(model_save_path)
    tokenizer.save_pretrained(model_save_path)
    print(f"✅ LoRA adapter saved to '{model_save_path}'")

    print("\nTo use this model, you'll need to apply the adapter to the base model:")
    print("from peft import PeftModel")
    print("from transformers import AutoModelForSequenceClassification")
    print(f"base_model = AutoModelForSequenceClassification.from_pretrained('{CONFIG['model_name']}', num_labels=2)")
    print(f"model = PeftModel.from_pretrained(base_model, '{model_save_path}')")


if __name__ == "__main__":
    main()