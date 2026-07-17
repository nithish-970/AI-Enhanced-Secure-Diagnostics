import json
import os
import torch
from tqdm import tqdm
from transformers import AutoTokenizer, T5ForConditionalGeneration

CACHE_FILE = "evaluation_cache.json"

def load_model(model_dir="./code_guideline_model"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🚀 Loaded model on: {device}")
    
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = T5ForConditionalGeneration.from_pretrained(model_dir).to(device)
    model.eval()
    return tokenizer, model, device


def generate(model, tokenizer, device, text):
    inputs = tokenizer(text, return_tensors="pt", truncation=True).to(device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            num_beams=4,
            max_length=256,
            early_stopping=True
        )
    return tokenizer.decode(out[0], skip_special_tokens=True)


def print_results(data, cached=False):
    print("\n" + ("📄 Cached Evaluation Results" if cached else "📊 Evaluation Results"))
    print("====================================")
    print(f"Total Samples          : {data['total_samples']}")
    print(f"Exact Match Accuracy   : {data['exact']}%")
    print(f"ROUGE-1 Score          : {data['rouge1']}")
    print(f"ROUGE-L Score          : {data['rougeL']}")
    print("====================================\n")


def evaluate(model_dir="./code_guideline_model", test_file="test_data.jsonl"):

    # 1) Return cached results if present
    if os.path.exists(CACHE_FILE):
        with open(CACHE_FILE, "r") as f:
            cached = json.load(f)
        print_results(cached, cached=True)
        return

    # 2) Load model
    tokenizer, model, device = load_model(model_dir)

    # 3) Load ROUGE metric
    try:
        from evaluate import load
    except ImportError:
        os.system("pip install evaluate rouge_score -q")
        from evaluate import load

    rouge = load("rouge")

    predictions, references = [], []
    exact_count, total = 0, 0

    # 4) Evaluate dataset
    with open(test_file, "r", encoding="utf-8") as f:
        for line in tqdm(f, desc="Evaluating Model"):
            sample = json.loads(line)

            inp = f"rewrite {sample['lang']} diagnostic: {sample['diag']}"
            pred = generate(model, tokenizer, device, inp)
            target = sample["rewrite"]

            predictions.append(pred)
            references.append(target)

            if pred.lower().strip() == target.lower().strip():
                exact_count += 1
            total += 1

    # 5) Compute ROUGE scores
    rouge_res = rouge.compute(predictions=predictions, references=references)

    result = {
        "total_samples": total,
        "exact": round(exact_count / total * 100, 2),
        "rouge1": round(rouge_res["rouge1"], 4),
        "rougeL": round(rouge_res["rougeL"], 4)
    }

    # 6) Save cache
    with open(CACHE_FILE, "w") as f:
        json.dump(result, f, indent=4)

    # 7) Print results
    print_results(result)


if __name__ == "__main__":
    evaluate()
