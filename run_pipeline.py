"""
run_pipeline.py
----------------
Runs the full project workflow end-to-end, in order:
    01. Collection    -> src/generate_data.py   (swap for a real scraper/API later)
    02. Preprocess     -> src/preprocess.py
    03. EDA & Visuals  -> src/eda.py
    (+) Model training -> src/train_model.py
Then tells you how to launch the dashboard (04. Dashboard).

Run:
    python run_pipeline.py
"""

import subprocess
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
SRC = BASE_DIR / "src"

STEPS = [
    ("01. Collection", SRC / "generate_data.py"),
    ("02. Preprocess", SRC / "preprocess.py"),
    ("03. EDA & Visuals", SRC / "eda.py"),
    ("Model Training (Budget-to-Revenue Mapping)", SRC / "train_model.py"),
]


def main():
    for label, script in STEPS:
        print(f"\n{'=' * 60}\n▶ {label}\n{'=' * 60}")
        result = subprocess.run([sys.executable, str(script)], cwd=BASE_DIR)
        if result.returncode != 0:
            print(f"❌ Step failed: {label}")
            sys.exit(result.returncode)

    print("\n" + "=" * 60)
    print("✅ Pipeline complete!")
    print("04. Dashboard -> run:  streamlit run app.py")
    print("=" * 60)


if __name__ == "__main__":
    main()
