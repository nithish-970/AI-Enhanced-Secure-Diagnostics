import subprocess
import shutil
import re
from typing import List

def clean_compiler_message(msg: str) -> str:
    msg = msg.strip()
    m = re.search(r"(error): (.*?)( \[.*\])?$", msg)
    if m:
        return f"{m.group(1)}: {m.group(2).strip()}"
    return None

def analyze_with_compiler(file_path: str) -> List[str]:
    if file_path.endswith((".cpp", ".cc", ".cxx")):
        compiler = shutil.which("g++") or shutil.which("clang++")
        std_flag = "-std=c++17"
    else:
        compiler = shutil.which("gcc") or shutil.which("clang")
        std_flag = "-std=c11"

    if not compiler:
        return ["error: gcc/g++ or clang/clang++ not found on system"]

    proc = subprocess.run(
        [
            compiler,
            "-Wall",
            "-Wextra",
            "-Wshadow",
            "-Wconversion",
            "-Wformat-security",
            "-Wdeprecated-declarations",
            std_flag,
            "-O2",
            "-c",
            file_path,
        ],
        capture_output=True,
        text=True
    )

    raw_msgs = proc.stderr.strip().splitlines()
    cleaned = [m for m in (clean_compiler_message(msg) for msg in raw_msgs) if m]
    return cleaned if cleaned else ["(no warnings/errors from compiler)"]

def analyze_file(file_path: str, mode: str = "auto") -> List[str]:
    compiler_available = shutil.which("gcc") or shutil.which("clang") or shutil.which("g++") or shutil.which("clang++")
    if mode == "gcc" or (mode == "auto" and compiler_available):
        return analyze_with_compiler(file_path)
    else:
        return ["(no warnings/errors from compiler)"]

if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python mini_compiler.py <file.c|file.cpp> [mode]")
        print("mode: auto (default), gcc")
        sys.exit(1)

    file_path = sys.argv[1]
    mode = sys.argv[2] if len(sys.argv) > 2 else "auto"
    msgs = analyze_file(file_path, mode)

    print("=== Compiler-like messages ===")
    for m in msgs:
        print(m)
