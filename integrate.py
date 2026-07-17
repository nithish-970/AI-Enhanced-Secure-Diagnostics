import sys
import os
from mini_compiler import analyze_file
from infer import load_model, rewrite_error
import matplotlib.pyplot as plt

def classify_error(msg):
    msg_lower = msg.lower()

    if any(key in msg_lower for key in
        ["expected", "missing", "before", "after", "unterminated", "invalid syntax"]):
        return "Syntax Error"

    if any(key in msg_lower for key in
        ["incompatible", "invalid conversion", "cannot convert",
         "makes pointer", "makes integer", "wrong type"]):
        return "Type Error"

    if any(key in msg_lower for key in
        ["overflow", "out of bounds", "null", "dereference",
         "memory", "buffer", "use after free"]):
        return "Memory Error"

    if any(key in msg_lower for key in
        ["deprecated", "unsafe", "gets", "strcpy", "sprintf"]):
        return "Deprecated API"

    if any(key in msg_lower for key in
        ["undefined", "uninitialized", "division by zero",
         "control reaches end"]):
        return "Logic/Undefined Behavior"

    return "Other"

def plot_error_graph(counts):
    categories = list(counts.keys())
    values = list(counts.values())
    colors = ["#ff6b6b", "#4dabf7", "#51cf66", "#ffa94d", "#845ef7", "#adb5bd"]

    plt.figure(figsize=(10, 6))
    bars = plt.bar(categories, values, color=colors)

    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2,
                 height + 0.1,
                 str(height),
                 ha='center',
                 fontsize=12)

    plt.title("Error Type Distribution", fontsize=16, fontweight="bold")
    plt.xlabel("Error Category", fontsize=13)
    plt.ylabel("Count", fontsize=13)

    plt.legend(bars, categories, title="Error Types", loc="upper right")

    plt.grid(axis='y', linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.show()

def detect_language(file_path: str) -> str:
    ext = os.path.splitext(file_path)[1].lower()
    if ext in [".cpp", ".cc", ".cxx", ".hpp", ".hxx"]:
        return "cpp"
    return "c"


def run_pipeline(file_path, mode="auto", model_dir="./code_guideline_model"):
    lang = detect_language(file_path)
    messages = analyze_file(file_path, mode)
    tokenizer, model, device = load_model(model_dir)

    print(f"=== AI-Enhanced Secure Diagnostics for {lang.upper()} ===")

    counts = {
        "Syntax Error": 0,
        "Type Error": 0,
        "Memory Error": 0,
        "Deprecated API": 0,
        "Logic/Undefined Behavior": 0,
        "Other": 0,
    }

    for m in messages:
        category = classify_error(m)
        counts[category] += 1

        print(f"Original: {m}")
        rewritten = rewrite_error(tokenizer, model, device, m, lang=lang)
        print(f"AI Rewrite: {rewritten}")
        print(f"Category: {category}")
        print("-" * 60)

    print("\nGenerating graphical report...")
    plot_error_graph(counts)

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python integrate.py <file.c|file.cpp> [mode] [model_dir]")
        sys.exit(1)

    fpath = sys.argv[1]
    mode = sys.argv[2] if len(sys.argv) > 2 else "auto"
    model_dir = sys.argv[3] if len(sys.argv) > 3 else "./code_guideline_model"

    run_pipeline(fpath, mode, model_dir)
