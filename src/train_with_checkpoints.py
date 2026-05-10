"""
train_with_checkpoints.py
==========================
Fast, resumable training pipeline with checkpoints.
Skips models that are already trained.
Usage: python src/train_with_checkpoints.py data/raw/train.csv
"""

import os, sys, json, time
sys.path.insert(0, os.path.dirname(__file__))

CHECKPOINT_FILE = os.path.join("models", "checkpoint_status.json")

def load_checkpoints():
    if os.path.exists(CHECKPOINT_FILE):
        with open(CHECKPOINT_FILE) as f:
            return json.load(f)
    return {}

def save_checkpoint(name):
    ckpt = load_checkpoints()
    ckpt[name] = {"done": True, "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    os.makedirs(os.path.dirname(CHECKPOINT_FILE), exist_ok=True)
    with open(CHECKPOINT_FILE, "w") as f:
        json.dump(ckpt, f, indent=2)
    print(f"  ✅ Checkpoint saved: {name}")

def step_done(name):
    return load_checkpoints().get(name, {}).get("done", False)

def run():
    csv_path = sys.argv[1] if len(sys.argv) > 1 else "data/raw/train.csv"

    # Step 1: Preprocessing
    if not step_done("preprocessing"):
        print("\n[1/4] Running preprocessing...")
        from preprocessing import run_preprocessing_pipeline
        run_preprocessing_pipeline(csv_path, max_rows=8000, vocab_size=3000)
        save_checkpoint("preprocessing")
    else:
        print("[1/4] Preprocessing already done — skipping.")

    # Step 2: Model A
    if not step_done("model_a"):
        print("\n[2/4] Training Model A...")
        from model_a_train import main as train_a
        train_a()
        save_checkpoint("model_a")
    else:
        print("[2/4] Model A already trained — skipping.")

    # Step 3: Model B
    if not step_done("model_b"):
        print("\n[3/4] Training Model B...")
        from model_b_train import main as train_b
        train_b()
        save_checkpoint("model_b")
    else:
        print("[3/4] Model B already trained — skipping.")

    print("\n[4/4] All steps complete! Run: streamlit run ui/app.py")
    print("      Checkpoints:", load_checkpoints())

if __name__ == "__main__":
    run()
