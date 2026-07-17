from flask import Flask, render_template, request
import os
from integrate import run_pipeline, detect_language
from mini_compiler import analyze_file
from infer import load_model, rewrite_error

app = Flask(__name__)

UPLOAD_FOLDER = "./uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

tokenizer, model, device = load_model("./code_guideline_model")

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/process", methods=["POST"])
def process():
    file = request.files["file"]

    if not file:
        return "No file uploaded"

    file_path = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(file_path)

    lang = detect_language(file_path)
    compiler_msgs = analyze_file(file_path)

    flow_text = (
        "1️⃣ File received → Flask Backend\n"
        "2️⃣ File passed to mini_compiler.py → Extracted compiler errors\n"
        "3️⃣ Errors sent into CodeT5-small model → AI rewriting\n"
        "4️⃣ Results returned to frontend"
    )

    categories = {
        "syntax": 0,
        "type": 0,
        "runtime": 0
    }

    for m in compiler_msgs:
        msg = m.lower()
        if "expected" in msg or "missing" in msg:
            categories["syntax"] += 1
        elif "incompatible" in msg or "invalid" in msg or "conversion" in msg:
            categories["type"] += 1
        else:
            categories["runtime"] += 1

    category_text = (
        f"Syntax Errors: {categories['syntax']}\n"
        f"Type Errors: {categories['type']}\n"
        f"Runtime Errors: {categories['runtime']}"
    )

    rewrites = "\n".join(
        [rewrite_error(tokenizer, model, device, msg, lang) for msg in compiler_msgs]
    )

    return render_template(
        "index.html",
        flow=flow_text,
        compiler_errors="\n".join(compiler_msgs),
        categories=category_text,
        rewrites=rewrites
    )

if __name__ == "__main__":
    app.run(debug=True)
