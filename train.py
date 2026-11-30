# train.py
import os
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from config import Config
from utils import set_seed, ic, mae, mse, r2_score, ascii_bar
from model import ESHGNM


def collate_fn(batch):
    return batch[0]


def evaluate(model, loader, device, cfg, desc="[eval]"):
    model.eval()
    preds, labels = [], []
    total_loss = 0.0
    criterion = nn.MSELoss()
    it = ascii_bar(loader, desc=desc, leave=False,
                   disable=not cfg.SHOW_PROGRESS)
    with torch.no_grad():
        for batch in it:
            batch = {k: v.to(device) for k, v in batch.items()}
            pred, _, _ = model(batch, mc_dropout=False)
            loss = criterion(pred, batch["y"])
            total_loss += loss.item()
            preds.append(pred.cpu().numpy())
            labels.append(batch["y"].cpu().numpy())
    preds = np.concatenate(preds)
    labels = np.concatenate(labels)
    return {
        "loss": total_loss / max(len(loader), 1),
        "ic": ic(labels, preds),
        "mae": mae(labels, preds),
        "mse": mse(labels, preds),
        "r2": r2_score(labels, preds),
        "preds": preds,
        "labels": labels,
    }


def train_one_seed(train_data, val_data, test_data,
                   tech_dim, factor_dim, cfg, seed):
    set_seed(seed)
    device = cfg.DEVICE

    train_loader = DataLoader(train_data, batch_size=1, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_data, batch_size=1, shuffle=False, collate_fn=collate_fn)
    test_loader = DataLoader(test_data, batch_size=1, shuffle=False, collate_fn=collate_fn)

    model = ESHGNM(tech_dim, factor_dim, cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[seed {seed}] trainable params: {n_params:,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.LR, weight_decay=cfg.WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg.EPOCHS, eta_min=cfg.MIN_LR
    )
    criterion = nn.MSELoss()

    best_val_mae = float("inf")
    best_state = None
    patience_counter = 0
    history = []

    epoch_bar = ascii_bar(range(1, cfg.EPOCHS + 1),
                          desc=f"[seed {seed}] epochs",
                          disable=not cfg.SHOW_PROGRESS)
    for epoch in epoch_bar:
        model.train()
        epoch_loss = 0.0
        t0 = time.time()

        train_iter = ascii_bar(
            train_loader, desc=f"  ep{epoch:03d} train", leave=False,
            disable=not cfg.SHOW_PROGRESS
        )
        for batch in train_iter:
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad()
            pred, alpha, lam = model(batch)
            loss_main = criterion(pred, batch["y"])
            residual = batch["y"] - pred.detach()
            loss_aux = criterion(alpha, residual)
            loss = loss_main + cfg.AUX_LOSS_WEIGHT * loss_aux
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            epoch_loss += loss.item()
            if cfg.SHOW_PROGRESS:
                train_iter.set_postfix(loss=f"{loss.item():.5f}")
        scheduler.step()

        val_metrics = evaluate(model, val_loader, device, cfg,
                               desc=f"  ep{epoch:03d} val")
        history.append({
            "epoch": epoch,
            "train_loss": epoch_loss / len(train_loader),
            "val_mae": val_metrics["mae"],
            "val_ic": val_metrics["ic"],
            "lr": scheduler.get_last_lr()[0],
        })

        if val_metrics["mae"] < best_val_mae:
            best_val_mae = val_metrics["mae"]
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1

        if cfg.SHOW_PROGRESS:
            epoch_bar.set_postfix({
                "train": f"{epoch_loss/len(train_loader):.5f}",
                "val_MAE": f"{val_metrics['mae']:.5f}",
                "val_IC": f"{val_metrics['ic']:.4f}",
                "best": f"{best_val_mae:.5f}",
            })
        else:
            if epoch % 5 == 0 or epoch == 1:
                print(f"[seed {seed}] ep {epoch:3d} | train {epoch_loss/len(train_loader):.5f} "
                      f"| val MAE {val_metrics['mae']:.5f} | val IC {val_metrics['ic']:.4f} "
                      f"| {time.time()-t0:.1f}s")

        if patience_counter >= cfg.PATIENCE:
            print(f"\n[seed {seed}] early stopping at epoch {epoch}")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    test_metrics = evaluate(model, test_loader, device, cfg, desc="[test]")

    # MC Dropout uncertainty
    model.train()
    mc_preds = []
    mc_bar = ascii_bar(range(cfg.MC_DROPOUT_SAMPLES),
                       desc="[mc-dropout]", leave=False,
                       disable=not cfg.SHOW_PROGRESS)
    with torch.no_grad():
        for _ in mc_bar:
            fold_preds = []
            for batch in test_loader:
                batch = {k: v.to(device) for k, v in batch.items()}
                pred, _, _ = model(batch, mc_dropout=True)
                fold_preds.append(pred.cpu().numpy())
            mc_preds.append(np.concatenate(fold_preds))
    mc_preds = np.stack(mc_preds, axis=0)
    uncertainty = float(np.std(mc_preds, axis=0).mean())

    ckpt_path = os.path.join(cfg.CKPT_DIR, f"eshgnm_seed{seed}.pt")
    torch.save({
        "model": best_state,
        "test_metrics": {k: v for k, v in test_metrics.items()
                         if k not in ("preds", "labels")},
    }, ckpt_path)

    return {
        "seed": seed,
        "test_ic": test_metrics["ic"],
        "test_mae": test_metrics["mae"],
        "test_mse": test_metrics["mse"],
        "test_r2": test_metrics["r2"],
        "uncertainty": uncertainty,
        "history": history,
    }