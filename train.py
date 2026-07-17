import argparse
import json
import random
import time
import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    T5ForConditionalGeneration,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
    DataCollatorForSeq2Seq
)

# ---------------------------
#  PREPROCESS FUNCTION
# ---------------------------
def preprocess(batch, tokenizer, max_input_len=256, max_target_len=256):
    # Build model input: rewrite <lang> diagnostic: <error>
    inputs = [
        f"rewrite {lang} diagnostic: {diag}"
        for lang, diag in zip(batch["lang"], batch["diag"])
    ]

    model_inputs = tokenizer(
        inputs,
        truncation=True,
        padding="max_length",
        max_length=max_input_len
    )

    labels = tokenizer(
        text_target=batch["rewrite"],
        truncation=True,
        padding="max_length",
        max_length=max_target_len
    )

    # Replace padding token IDs with -100 for loss masking
    pad = tokenizer.pad_token_id
    model_inputs["labels"] = [
        [(tok if tok != pad else -100) for tok in seq]
        for seq in labels["input_ids"]
    ]

    return model_inputs


# ---------------------------
#  SPLIT 20K DATASET INTO TRAIN/TEST
# ---------------------------
def split_dataset(dataset_path, train_ratio=0.8):
    with open(dataset_path, "r", encoding="utf-8") as f:
        data = [json.loads(line) for line in f]

    random.shuffle(data)
    split = int(len(data) * train_ratio)

    train, test = data[:split], data[split:]

    with open("train_data.jsonl", "w") as f:
        for x in train:
            f.write(json.dumps(x) + "\n")

    with open("test_data.jsonl", "w") as f:
        for x in test:
            f.write(json.dumps(x) + "\n")

    print(f"Dataset split → Train={len(train)}  Test={len(test)}")
    return "train_data.jsonl", "test_data.jsonl"


# ---------------------------
#  MAIN TRAINING FUNCTION
# ---------------------------
def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🚀 Training on: {device}")

    # 1. Split dataset
    train_file, test_file = split_dataset(args.dataset)

    time.sleep(1)

    # 2. Load dataset in HF format
    raw = load_dataset(
        "json",
        data_files={"train": train_file, "validation": test_file}
    )

    # 3. Load CodeT5-small (best for code tasks)
    tokenizer = AutoTokenizer.from_pretrained("Salesforce/codet5-small")
    model = T5ForConditionalGeneration.from_pretrained("Salesforce/codet5-small")

    # 4. Tokenize dataset
    tokenized = raw.map(
        lambda batch: preprocess(batch, tokenizer),
        batched=True,
        remove_columns=["diag", "lang", "rewrite"]
    )

    # 5. Training configs
    training_args = Seq2SeqTrainingArguments(
        output_dir=args.output,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch,
        per_device_eval_batch_size=args.batch,
        learning_rate=3e-5,
        logging_steps=50,
        save_strategy="epoch",
        save_total_limit=2,
        predict_with_generate=True,   # important for seq2seq eval
        fp16=torch.cuda.is_available(),
        report_to="none",

        # IMPORTANT: evaluate AFTER EVERY EPOCH
        eval_strategy="epoch",
        load_best_model_at_end=True,

        gradient_accumulation_steps=2
    )

    data_collator = DataCollatorForSeq2Seq(tokenizer, model=model)

    # 6. Trainer
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        tokenizer=tokenizer,
        data_collator=data_collator
    )

    # 7. Start training
    trainer.train()

    # 8. Save final model
    trainer.save_model(args.output)
    tokenizer.save_pretrained(args.output)

    print("🎉 Training completed successfully!")


# ---------------------------
#  CLI
# ---------------------------
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="secure_error_guidelines_20k.jsonl")
    ap.add_argument("--output", default="./code_guideline_model")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=8)
    args = ap.parse_args()

    main(args)
