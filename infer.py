import argparse
import torch
from transformers import AutoTokenizer, T5ForConditionalGeneration
# Test
def load_model(model_dir="./code_guideline_model"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = T5ForConditionalGeneration.from_pretrained(model_dir).to(device)
    model.eval()
    return tokenizer, model, device

def rewrite_error(tokenizer, model, device, diag_text, lang="c", max_length=256):
    input_text = f"rewrite {lang} diagnostic: {diag_text}"
    inputs = tokenizer(input_text, return_tensors="pt", truncation=True).to(device)

    with torch.no_grad():
        out = model.generate(
            **inputs,
            num_beams=4,
            max_length=max_length,
            early_stopping=True
        )
    return tokenizer.decode(out[0], skip_special_tokens=True)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", default="./code_guideline_model")
    ap.add_argument("--diag")
    ap.add_argument("--file")
    ap.add_argument("--lang", default="c", choices=["c", "cpp"])
    args = ap.parse_args()

    tokenizer, model, device = load_model(args.model_dir)

    if args.diag:
        print("Input Diagnostic:", args.diag)
        print("AI Rewrite:", rewrite_error(tokenizer, model, device, args.diag, args.lang))
    elif args.file:
        with open(args.file, "r") as f:
            for line in f:
                line = line.strip()
                if line:
                    print("Diagnostic:", line)
                    print("AI Rewrite:", rewrite_error(tokenizer, model, device, line, args.lang))
                    print("-"*50)
    else:
        print("Provide --diag or --file input.")
