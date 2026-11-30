# main.py
import os
import json
import numpy as np
import torch

from config import Config
from data_processor import build_samples
from train import train_one_seed


def main():
    cfg = Config()
    print(f"Device: {cfg.DEVICE}")

    train_data, val_data, test_data = build_samples(cfg)
    if len(train_data) == 0:
        raise RuntimeError("Training data is empty; please check data/ and date alignment")

    sample = train_data[0]
    tech_dim = sample["x_seq"].shape[-1]          # Option A: x_seq contains tech features only
    factor_dim = cfg.N_FACTORS
    print(f"tech_dim={tech_dim}, factor_dim={factor_dim}")

    results = []
    for seed in cfg.SEEDS:
        print("=" * 60)
        print(f"Running seed {seed}")
        print("=" * 60)
        res = train_one_seed(
            train_data, val_data, test_data,
            tech_dim, factor_dim, cfg, seed
        )
        results.append(res)
        print(f"[seed {seed}] TEST IC={res['test_ic']:.4f} "
              f"MAE={res['test_mae']:.5f} R2={res['test_r2']:.4f} "
              f"UNC={res['uncertainty']:.5f}")

    summary = {}
    for key in ["test_ic", "test_mae", "test_mse", "test_r2", "uncertainty"]:
        vals = [r[key] for r in results]
        summary[key] = {
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals)),
            "values": vals,
        }
    print("\n" + "=" * 60)
    print("Final results (mean +/- std)")
    print("=" * 60)
    for k, v in summary.items():
        print(f"{k:15s}: {v['mean']:.5f} +/- {v['std']:.5f}")

    out_path = os.path.join(cfg.LOG_DIR, "results.json")
    with open(out_path, "w") as f:
        json.dump({"summary": summary, "details": results}, f, indent=2, ensure_ascii=False)
    print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()