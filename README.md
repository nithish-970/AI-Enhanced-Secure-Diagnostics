# AI-Enhanced Secure Diagnostics for C/C++

An AI-powered diagnostic assistant that rewrites complex C/C++ compiler errors into simple, security-focused explanations using a fine-tuned CodeT5 model.

---

## Overview

Understanding compiler errors can be difficult, especially for beginners. This project combines compiler diagnostics with a fine-tuned transformer model to generate clear explanations that help developers understand errors and encourage secure coding practices.

The application provides an end-to-end pipeline from source code analysis to AI-generated diagnostic rewriting through a simple Flask web interface.

---

## Features

- Extracts real GCC/G++ compiler errors and warnings.
- Fine-tunes the CodeT5-small model on a custom dataset of compiler diagnostics.
- Rewrites compiler messages into easy-to-understand security-focused explanations.
- Automatically detects C and C++ source files.
- Classifies compiler messages into different error categories.
- Provides a web interface for uploading files and viewing AI-generated results.

---

## Project Workflow

```
C/C++ Source File
        │
        ▼
GCC / G++ Compiler
        │
        ▼
Compiler Diagnostics
        │
        ▼
Fine-tuned CodeT5 Model
        │
        ▼
Security-focused Explanation
        │
        ▼
Flask Web Interface
```

---

## Project Structure

```
AI_Enhanced_Secure_Diagnostics/
│
├── app.py                 # Flask web application
├── train.py               # Model fine-tuning
├── infer.py               # AI inference
├── integrate.py           # End-to-end pipeline
├── mini_compiler.py       # Compiler diagnostic extraction
├── eval_model.py          # Model evaluation
│
├── templates/
│   └── index.html
│
├── train_data.jsonl
├── test_data.jsonl
├── secure_error_guidelines_dataset.jsonl
│
├── requirements.txt
└── README.md
```

---

## Technologies Used

- Python
- Flask
- PyTorch
- Hugging Face Transformers
- CodeT5-small
- Hugging Face Datasets
- Matplotlib

---

## Installation

Clone the repository

```bash
git clone https://github.com/nithish-970/AI-Enhanced-Secure-Diagnostics.git
```

Move into the project directory

```bash
cd AI-Enhanced-Secure-Diagnostics
```

Install the required packages

```bash
pip install -r requirements.txt
```

---

## Training the Model

Train the CodeT5 model using the prepared dataset.

```bash
python train.py
```

The trained model will be saved inside:

```
code_guideline_model/
```

> The trained model checkpoints are not included in this repository due to their large size.

---

## Running the Application

Start the Flask server

```bash
python app.py
```

Open your browser and upload a `.c` or `.cpp` file.

The application will:

1. Analyze the source code using GCC/G++.
2. Extract compiler errors and warnings.
3. Generate AI-based explanations.
4. Display categorized results through the web interface.

---

## Example Output

```
Compiler Message

warning: variable 'x' set but not used

↓

AI Rewrite

Unused variables may indicate unnecessary code or hidden logic errors. Consider removing the variable or using it appropriately to improve code quality and maintainability.
```

---

## Future Improvements

- Support additional programming languages.
- Improve handling of multi-line compiler diagnostics.
- Deploy the application online.
- Train using larger and more diverse compiler datasets.

---

## Author

**Onteddu Sai Nithish Reddy**

B.Tech – Computer Science Engineering (AI & DS)

National Institute of Technology Warangal