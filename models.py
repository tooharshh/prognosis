from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

import config as cfg
from utils import inverse_log

log = logging.getLogger("cooling")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class InterpolationBaseline:

    def __init__(self):
        self.lookup = {}

    def fit(self, df):
        for rid, grp in df.groupby("run_id"):
            g = grp.copy()
            g["tbin"] = (g["temp"] * 4).round() / 4
            agg = g.groupby("tbin")["elapsed_time"].mean().sort_index()
            et = np.maximum.accumulate(agg.values)
            self.lookup[rid] = dict(
                T_start=grp["temp"].iloc[0],
                temps=agg.index.values.astype(float),
                elapsed_times=et.astype(float),
            )
        return self

    def _match_run(self, starting_temp):
        return min(self.lookup.values(), key=lambda d: abs(d["T_start"] - starting_temp))

    def predict_single(self, temp, starting_temp):
        ref = self._match_run(starting_temp)
        return float(np.interp(temp, ref["temps"], ref["elapsed_times"]))

    def predict(self, df):
        preds = np.empty(len(df))
        for i, (_, row) in enumerate(df.iterrows()):
            preds[i] = self.predict_single(row["temp"], row["starting_temp"])
        return preds


class TemporalAttention(nn.Module):

    def __init__(self, hidden_size):
        super().__init__()
        self.W = nn.Linear(hidden_size, hidden_size, bias=True)
        self.v = nn.Linear(hidden_size, 1, bias=False)

    def forward(self, h):
        score = self.v(torch.tanh(self.W(h)))
        alpha = torch.softmax(score, dim=1)
        return (alpha * h).sum(dim=1)


class PhysicsInformedBiLSTM(nn.Module):

    def __init__(self, n_features):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=cfg.LSTM_HIDDEN,
            num_layers=cfg.LSTM_LAYERS,
            dropout=cfg.LSTM_DROPOUT,
            batch_first=True,
            bidirectional=True,
        )
        h_out = cfg.LSTM_HIDDEN * 2
        self.attention = TemporalAttention(h_out)
        self.head = nn.Sequential(
            nn.Linear(h_out, 64),
            nn.GELU(),
            nn.Dropout(cfg.MLP_DROPOUT),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        h, _ = self.lstm(x)
        ctx = self.attention(h)
        return self.head(ctx).squeeze(-1)


class BiLSTMTrainer:

    def __init__(self, n_features, epochs=cfg.LSTM_EPOCHS, patience=cfg.LSTM_PATIENCE,
                 physics_lambda=cfg.PHYSICS_LAMBDA):
        self.model = PhysicsInformedBiLSTM(n_features).to(DEVICE)
        self.epochs = epochs
        self.patience = patience
        self.physics_lambda = physics_lambda
        self.train_losses = []
        self.val_losses = []

    def fit(self, X_train, y_train, phys_train, X_val, y_val):
        train_ds = TensorDataset(
            torch.tensor(X_train, dtype=torch.float32),
            torch.tensor(y_train, dtype=torch.float32),
            torch.tensor(phys_train, dtype=torch.float32),
        )
        train_dl = DataLoader(train_ds, batch_size=cfg.LSTM_BATCH_SIZE,
                              shuffle=True, drop_last=False)
        X_val_t = torch.tensor(X_val, dtype=torch.float32).to(DEVICE)
        y_val_t = torch.tensor(y_val, dtype=torch.float32).to(DEVICE)

        optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=cfg.LSTM_LR,
            weight_decay=cfg.LSTM_WEIGHT_DECAY,
        )
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=cfg.LSTM_LR,
            epochs=self.epochs, steps_per_epoch=len(train_dl),
            pct_start=0.1,
        )
        data_criterion = nn.SmoothL1Loss(beta=1.0)

        best_val = float("inf")
        patience_ctr = 0
        best_state = None

        for epoch in range(1, self.epochs + 1):
            self.model.train()
            epoch_loss = 0.0
            for xb, yb, pb in train_dl:
                xb, yb, pb = xb.to(DEVICE), yb.to(DEVICE), pb.to(DEVICE)
                pred = self.model(xb)
                data_loss = data_criterion(pred, yb)
                phys_loss = torch.mean((pred - pb) ** 2)
                loss = data_loss + self.physics_lambda * phys_loss
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                epoch_loss += loss.item() * len(xb)
            epoch_loss /= len(train_ds)
            self.train_losses.append(epoch_loss)

            self.model.eval()
            with torch.no_grad():
                vp = self.model(X_val_t)
                val_loss = nn.functional.smooth_l1_loss(vp, y_val_t, beta=1.0).item()
            self.val_losses.append(val_loss)

            if val_loss < best_val:
                best_val = val_loss
                patience_ctr = 0
                best_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
            else:
                patience_ctr += 1

            log.info("  BiLSTM epoch %3d/%d  train=%.5f  val=%.5f  best=%.5f  patience=%d/%d",
                     epoch, self.epochs, epoch_loss, val_loss, best_val,
                     patience_ctr, self.patience)

            if patience_ctr >= self.patience:
                log.info("  BiLSTM early stop at epoch %d", epoch)
                break

        if best_state:
            self.model.load_state_dict(best_state)
        self.model.eval()
        return self

    def predict(self, X):
        self.model.eval()
        t = torch.tensor(X, dtype=torch.float32).to(DEVICE)
        preds = []
        with torch.no_grad():
            for i in range(0, len(t), 512):
                preds.append(self.model(t[i : i + 512]).cpu().numpy())
        return np.concatenate(preds)
