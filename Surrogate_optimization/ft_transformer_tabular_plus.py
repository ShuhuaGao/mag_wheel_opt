
# -*- coding: utf-8 -*-
"""
FT-Transformer for Tabular 4->3 Regression (CSV) — Plus Version
---------------------------------------------------------------
Features:
- Multi-task weighted loss (per-output weights)
- Ratio consistency loss: (Fy_N / G_N) ≈ Fy_over_G (configurable indices)
- EMA (Exponential Moving Average of weights) for stabler validation
- Schedulers: onecycle / cosine / cosine_wr (warm restarts) / plateau
- Standardize X and y on train; save scalers, best model, config
- Report MAE/RMSE per output in original units

Typical usage:
python ft_transformer_tabular_plus.py --csv data.csv --out_dir runs/ftt_plus \
  --inputs d w n1 R --outputs Fy_N G_N Fy_over_G \
  --task_weights 1.5 1.0 1.2 --loss huber \
  --consis_lambda 0.5 --scheduler onecycle --lr 5e-4 --epochs 400 --patience 60 \
  --ema_decay 0.999 --batch_size 256
"""

import math
import argparse
from pathlib import Path
import typing as ty
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as nn_init
from torch.utils.data import Dataset, DataLoader

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib
import random

Tensor = torch.Tensor

# ------------------------- Utils -------------------------

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True

def mae(y_true, y_pred):
    return np.mean(np.abs(y_true - y_pred), axis=0)

def rmse(y_true, y_pred):
    return np.sqrt(np.mean((y_true - y_pred) ** 2, axis=0))

class NpDataset(Dataset):
    def __init__(self, x: np.ndarray, y: np.ndarray):
        self.x = x.astype(np.float32)
        self.y = y.astype(np.float32)
    def __len__(self):
        return len(self.x)
    def __getitem__(self, i):
        return torch.from_numpy(self.x[i]), torch.from_numpy(self.y[i])

# --------------------- FT-Transformer ---------------------

class Tokenizer(nn.Module):
    category_offsets: ty.Optional[Tensor]

    def __init__(
        self,
        d_numerical: int,
        categories: ty.Optional[ty.List[int]],
        d_token: int,
        bias: bool,
    ) -> None:
        super().__init__()
        if categories is None:
            d_bias = d_numerical
            self.category_offsets = None
            self.category_embeddings = None
        else:
            d_bias = d_numerical + len(categories)
            category_offsets = torch.tensor([0] + categories[:-1]).cumsum(0)
            self.register_buffer('category_offsets', category_offsets)
            self.category_embeddings = nn.Embedding(sum(categories), d_token)
            nn_init.kaiming_uniform_(self.category_embeddings.weight, a=math.sqrt(5))

        # take [CLS] token into account
        self.weight = nn.Parameter(torch.empty(d_numerical + 1, d_token))
        self.bias = nn.Parameter(torch.empty(d_bias, d_token)) if bias else None
        nn_init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            nn_init.kaiming_uniform_(self.bias, a=math.sqrt(5))

    @property
    def n_tokens(self) -> int:
        return len(self.weight) + (
            0 if self.category_offsets is None else len(self.category_offsets)
        )

    def forward(self, x_num: Tensor, x_cat: ty.Optional[Tensor]) -> Tensor:
        x_some = x_num if x_cat is None else x_cat
        assert x_some is not None
        x_num = torch.cat(
            [torch.ones(len(x_some), 1, device=x_some.device)]  # [CLS]
            + ([] if x_num is None else [x_num]),
            dim=1,
        )
        x = self.weight[None] * x_num[:, :, None]
        if x_cat is not None:
            x = torch.cat(
                [x, self.category_embeddings(x_cat + self.category_offsets[None])],
                dim=1,
            )
        if self.bias is not None:
            bias = torch.cat(
                [
                    torch.zeros(1, self.bias.shape[1], device=x.device),
                    self.bias,
                ]
            )
            x = x + bias[None]
        return x


class MultiheadAttention(nn.Module):
    def __init__(
        self, d: int, n_heads: int, dropout: float, initialization: str
    ) -> None:
        if n_heads > 1:
            assert d % n_heads == 0
        assert initialization in ['xavier', 'kaiming']

        super().__init__()
        self.W_q = nn.Linear(d, d)
        self.W_k = nn.Linear(d, d)
        self.W_v = nn.Linear(d, d)
        self.W_out = nn.Linear(d, d) if n_heads > 1 else None
        self.n_heads = n_heads
        self.dropout = nn.Dropout(dropout) if dropout else None

        for m in [self.W_q, self.W_k, self.W_v]:
            if initialization == 'xavier' and (n_heads > 1 or m is not self.W_v):
                nn_init.xavier_uniform_(m.weight, gain=1 / math.sqrt(2))
            nn_init.zeros_(m.bias)
        if self.W_out is not None:
            nn_init.zeros_(self.W_out.bias)

    def _reshape(self, x: Tensor) -> Tensor:
        batch_size, n_tokens, d = x.shape
        d_head = d // self.n_heads
        return (
            x.reshape(batch_size, n_tokens, self.n_heads, d_head)
            .transpose(1, 2)
            .reshape(batch_size * self.n_heads, n_tokens, d_head)
        )

    def forward(
        self,
        x_q: Tensor,
        x_kv: Tensor,
        key_compression: ty.Optional[nn.Linear],
        value_compression: ty.Optional[nn.Linear],
    ) -> Tensor:
        q, k, v = self.W_q(x_q), self.W_k(x_kv), self.W_v(x_kv)
        for tensor in [q, k, v]:
            assert tensor.shape[-1] % self.n_heads == 0
        if key_compression is not None:
            assert value_compression is not None
            k = key_compression(k.transpose(1, 2)).transpose(1, 2)
            v = value_compression(v.transpose(1, 2)).transpose(1, 2)
        else:
            assert value_compression is None

        batch_size = len(q)
        d_head_key = k.shape[-1] // self.n_heads
        d_head_value = v.shape[-1] // self.n_heads
        n_q_tokens = q.shape[1]

        q = self._reshape(q)
        k = self._reshape(k)
        attention = F.softmax(q @ k.transpose(1, 2) / math.sqrt(d_head_key), dim=-1)
        if self.dropout is not None:
            attention = self.dropout(attention)
        x = attention @ self._reshape(v)
        x = (
            x.reshape(batch_size, self.n_heads, n_q_tokens, d_head_value)
            .transpose(1, 2)
            .reshape(batch_size, n_q_tokens, self.n_heads * d_head_value)
        )
        if self.W_out is not None:
            x = self.W_out(x)
        return x


def get_activation_fn(name: str):
    name = name.lower()
    if name in ['relu', 'gelu', 'silu', 'elu', 'tanh']:
        return getattr(F, name) if name != 'silu' else (lambda x: F.silu(x))
    if name in ['reglu', 'geglu']:
        def reglu(x):
            a, b = x.chunk(2, dim=-1)
            return F.relu(a) * b
        def geglu(x):
            a, b = x.chunk(2, dim=-1)
            return F.gelu(a) * b
        return reglu if name == 'reglu' else geglu
    raise ValueError(f'Unknown activation {name}')

def get_nonglu_activation_fn(name: str):
    name = name.lower()
    if name.endswith('glu'):
        return F.gelu
    return get_activation_fn(name)

class Transformer(nn.Module):
    def __init__(
        self,
        *,
        d_numerical: int,
        categories: ty.Optional[ty.List[int]],
        token_bias: bool,
        n_layers: int,
        d_token: int,
        n_heads: int,
        d_ffn_factor: float,
        attention_dropout: float,
        ffn_dropout: float,
        residual_dropout: float,
        activation: str,
        prenormalization: bool,
        initialization: str,
        kv_compression: ty.Optional[float],
        kv_compression_sharing: ty.Optional[str],
        d_out: int,
    ) -> None:
        assert (kv_compression is None) ^ (kv_compression_sharing is not None)

        super().__init__()
        self.tokenizer = Tokenizer(d_numerical, categories, d_token, token_bias)
        n_tokens = self.tokenizer.n_tokens

        def make_kv_compression():
            assert kv_compression
            compression = nn.Linear(
                n_tokens, int(n_tokens * kv_compression), bias=False
            )
            if initialization == 'xavier':
                nn_init.xavier_uniform_(compression.weight)
            return compression

        self.shared_kv_compression = (
            make_kv_compression()
            if kv_compression and kv_compression_sharing == 'layerwise'
            else None
        )

        def make_normalization():
            return nn.LayerNorm(d_token)

        d_hidden = int(d_token * d_ffn_factor)
        self.layers = nn.ModuleList([])
        for layer_idx in range(n_layers):
            layer = nn.ModuleDict(
                {
                    'attention': MultiheadAttention(
                        d_token, n_heads, attention_dropout, initialization
                    ),
                    'linear0': nn.Linear(
                        d_token, d_hidden * (2 if activation.endswith('glu') else 1)
                    ),
                    'linear1': nn.Linear(d_hidden, d_token),
                    'norm1': make_normalization(),
                }
            )
            if not prenormalization or layer_idx:
                layer['norm0'] = make_normalization()
            if kv_compression and self.shared_kv_compression is None:
                layer['key_compression'] = make_kv_compression()
                if kv_compression_sharing == 'headwise':
                    layer['value_compression'] = make_kv_compression()
                else:
                    assert kv_compression_sharing == 'key-value'
            self.layers.append(layer)

        self.activation = get_activation_fn(activation)
        self.last_activation = get_nonglu_activation_fn(activation)
        self.prenormalization = prenormalization
        self.last_normalization = make_normalization() if prenormalization else None
        self.ffn_dropout = ffn_dropout
        self.residual_dropout = residual_dropout
        self.head = nn.Linear(d_token, d_out)

    def _get_kv_compressions(self, layer):
        return (
            (self.shared_kv_compression, self.shared_kv_compression)
            if self.shared_kv_compression is not None
            else (layer['key_compression'], layer['value_compression'])
            if 'key_compression' in layer and 'value_compression' in layer
            else (layer['key_compression'], layer['key_compression'])
            if 'key_compression' in layer
            else (None, None)
        )

    def _start_residual(self, x, layer, norm_idx):
        x_residual = x
        if self.prenormalization:
            norm_key = f'norm{norm_idx}'
            if norm_key in layer:
                x_residual = layer[norm_key](x_residual)
        return x_residual

    def _end_residual(self, x, x_residual, layer, norm_idx):
        if self.residual_dropout:
            x_residual = F.dropout(x_residual, self.residual_dropout, self.training)
        x = x + x_residual
        if not self.prenormalization:
            x = layer[f'norm{norm_idx}'](x)
        return x

    def forward(self, x_num: Tensor, x_cat: ty.Optional[Tensor]=None) -> Tensor:
        x = self.tokenizer(x_num, x_cat)

        for layer_idx, layer in enumerate(self.layers):
            is_last_layer = layer_idx + 1 == len(self.layers)
            layer = ty.cast(ty.Dict[str, nn.Module], layer)

            x_residual = self._start_residual(x, layer, 0)
            x_residual = layer['attention'](
                (x_residual[:, :1] if is_last_layer else x_residual),
                x_residual,
                *self._get_kv_compressions(layer),
            )
            if is_last_layer:
                x = x[:, : x_residual.shape[1]]
            x = self._end_residual(x, x_residual, layer, 0)

            x_residual = self._start_residual(x, layer, 1)
            x_residual = layer['linear0'](x_residual)
            x_residual = self.activation(x_residual)
            if self.ffn_dropout:
                x_residual = F.dropout(x_residual, self.ffn_dropout, self.training)
            x_residual = layer['linear1'](x_residual)
            x = self._end_residual(x, x_residual, layer, 1)

        assert x.shape[1] == 1
        x = x[:, 0]
        if self.last_normalization is not None:
            x = self.last_normalization(x)
        x = self.last_activation(x)
        x = self.head(x)
        return x  # [B, d_out]


# ------------------------- Training -------------------------

def train_loop(args):
    set_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() and not args.cpu else 'cpu')
    print(f"Device: {device}")

    # Load CSV
    df = pd.read_csv(args.csv)
    print(f"Loaded CSV with shape {df.shape}")

    # Column selection
    inputs = args.inputs if len(args.inputs) else df.columns[:4].tolist()
    outputs = args.outputs if len(args.outputs) else df.columns[-3:].tolist()
    for c in inputs + outputs:
        if c not in df.columns:
            raise ValueError(f"Column '{c}' not found in CSV. Available: {df.columns.tolist()}")
    X = df[inputs].values.astype(np.float32)
    Y = df[outputs].values.astype(np.float32)

    # Drop NaNs
    mask = ~np.isnan(X).any(axis=1) & ~np.isnan(Y).any(axis=1)
    X, Y = X[mask], Y[mask]
    print(f"After dropping NaNs: X={X.shape}, Y={Y.shape}")

    # Train/Val/Test split
    X_train, X_tmp, Y_train, Y_tmp = train_test_split(X, Y, test_size=args.val_size + args.test_size,
                                                      random_state=args.seed, shuffle=True)
    rel_test = args.test_size / (args.val_size + args.test_size) if (args.val_size + args.test_size) > 0 else 0.0
    X_val, X_test, Y_val, Y_test = train_test_split(X_tmp, Y_tmp, test_size=rel_test,
                                                    random_state=args.seed, shuffle=True) if args.val_size+args.test_size > 0 else (X_tmp, X_tmp, Y_tmp, Y_tmp)

    # Standardize
    x_scaler = StandardScaler().fit(X_train)
    y_scaler = StandardScaler().fit(Y_train)
    X_train_s = x_scaler.transform(X_train).astype(np.float32)
    X_val_s   = x_scaler.transform(X_val).astype(np.float32)
    X_test_s  = x_scaler.transform(X_test).astype(np.float32)
    Y_train_s = y_scaler.transform(Y_train).astype(np.float32)
    Y_val_s   = y_scaler.transform(Y_val).astype(np.float32)
    Y_test_s  = y_scaler.transform(Y_test).astype(np.float32)

    # Dataloaders
    train_ds = NpDataset(X_train_s, Y_train_s)
    val_ds   = NpDataset(X_val_s,   Y_val_s)
    test_ds  = NpDataset(X_test_s,  Y_test_s)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=False)
    val_loader   = DataLoader(val_ds,   batch_size=args.eval_batch_size, shuffle=False)
    test_loader  = DataLoader(test_ds,  batch_size=args.eval_batch_size, shuffle=False)

    # Model
    model = Transformer(
        d_numerical=X.shape[1],
        categories=None,
        token_bias=True,
        n_layers=args.layers,
        d_token=args.d_token,
        n_heads=args.n_heads,
        d_ffn_factor=args.ffn_ratio,
        attention_dropout=args.attn_drop,
        ffn_dropout=args.ffn_drop,
        residual_dropout=args.resid_drop,
        activation=args.activation,
        prenormalization=True,
        initialization='xavier',
        kv_compression=None,
        kv_compression_sharing=None,
        d_out=Y.shape[1],
    ).to(device)

    print(model)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {n_params:,}")
    print(f"Task weights: {args.task_weights} (normalized by sum in loss)")
    if args.use_ratio_consistency:
        print(f"Ratio consistency on indices (fy_idx={args.fy_idx}, g_idx={args.g_idx}, ratio_idx={args.ratio_idx}), lambda={args.consis_lambda}")

    # EMA setup
    ema_decay = args.ema_decay
    use_ema = ema_decay > 0.0
    if use_ema:
        ema_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        def ema_update():
            with torch.no_grad():
                for k, v in model.state_dict().items():
                    ema_state[k].mul_(ema_decay).add_(v.detach(), alpha=1-ema_decay)
        def eval_with_ema(eval_fn):
            # swap to EMA weights
            current = {k: v.detach().clone() for k, v in model.state_dict().items()}
            model.load_state_dict(ema_state, strict=True)
            out = eval_fn()
            model.load_state_dict(current, strict=True)
            return out
    else:
        def ema_update(): pass
        def eval_with_ema(eval_fn): return eval_fn()

    # Optimizer & Scheduler
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    if args.scheduler == 'onecycle':
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=args.lr, steps_per_epoch=len(train_loader),
            epochs=args.epochs, pct_start=0.1, div_factor=10.0, final_div_factor=1e3
        )
    elif args.scheduler == 'cosine':
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr_min)
    elif args.scheduler == 'cosine_wr':
        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=50, T_mult=2, eta_min=args.lr_min)
    else:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=10)

    # Training
    best_val = float('inf')
    best_state = None
    patience_left = args.patience

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    def compute_weighted_loss(pred, yb):
        # base per-element loss
        if args.loss.lower() == 'mse':
            per_elem = (pred - yb) ** 2
        else:
            per_elem = F.smooth_l1_loss(pred, yb, reduction='none', beta=1.0)
        per_dim = per_elem.mean(dim=0)  # [d_out]
        w = torch.tensor(args.task_weights, dtype=per_dim.dtype, device=per_dim.device)
        if w.numel() != per_dim.numel():
            raise ValueError(f'--task_weights length {w.numel()} must equal output dims {per_dim.numel()}')
        loss_main = (w * per_dim).sum() / w.sum()

        # optional ratio consistency
        if args.use_ratio_consistency and pred.shape[1] >= 3:
            y_fy = pred[:, args.fy_idx]
            y_g  = pred[:, args.g_idx]
            y_ratio_true = yb[:, args.ratio_idx]
            eps = 1e-6
            cons_pred = y_fy / (y_g + eps)
            loss_cons = F.mse_loss(cons_pred, y_ratio_true)
            return loss_main + args.consis_lambda * loss_cons
        else:
            return loss_main

    for ep in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            pred = model(xb)            # [B, d_out]

            loss = compute_weighted_loss(pred, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            if args.scheduler == 'onecycle':
                scheduler.step()
            elif args.scheduler == 'cosine_wr':
                # Warm restarts step called per epoch iteration is okay; keeping simple:
                pass
            ema_update()

            epoch_loss += loss.item() * len(xb)
        epoch_loss /= len(train_loader.dataset)

        # Validation (with EMA weights if enabled)
        def _eval():
            model.eval()
            total = 0.0
            with torch.no_grad():
                for xb, yb in val_loader:
                    xb = xb.to(device)
                    yb = yb.to(device)
                    pred = model(xb)
                    l = compute_weighted_loss(pred, yb)
                    total += l.item() * len(xb)
            return total / len(val_loader.dataset)

        val_loss = eval_with_ema(_eval)

        # Epoch schedulers
        if args.scheduler == 'cosine':
            scheduler.step()
        elif args.scheduler == 'cosine_wr':
            scheduler.step(ep)
        elif args.scheduler == 'plateau':
            scheduler.step(val_loss)

        print(f"[{ep:03d}] train={epoch_loss:.5f}  val={val_loss:.5f}  lr={optimizer.param_groups[0]['lr']:.3e}")

        # Early stopping
        if val_loss + args.min_delta < best_val:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in (ema_state if use_ema else model.state_dict()).items()}
            patience_left = args.patience
            torch.save(best_state, out_dir / "model.pt")
            print("  ↳ New best. EMA model saved." if use_ema else "  ↳ New best. Model saved.")
        else:
            patience_left -= 1
            if patience_left <= 0:
                print("Early stopping.")
                break

    # Load best (EMA if used)
    if best_state is None and (out_dir / "model.pt").exists():
        best_state = torch.load(out_dir / "model.pt", map_location='cpu')
    if best_state is not None:
        model.load_state_dict(best_state, strict=True)

    # Save scalers and config
    joblib.dump(x_scaler, out_dir / "x_scaler.joblib")
    joblib.dump(y_scaler, out_dir / "y_scaler.joblib")
    Path(out_dir / "config.txt").write_text(str(vars(args)))

    # Evaluate on test (original scale)
    def predict(loader):
        model.eval()
        preds = []
        with torch.no_grad():
            for xb, _ in loader:
                xb = xb.to(device)
                y = model(xb).cpu().numpy()
                preds.append(y)
        return np.concatenate(preds, axis=0)

    yhat_test_s = predict(test_loader)
    yhat_test = y_scaler.inverse_transform(yhat_test_s)
    y_true = Y_test

    per_mae = mae(y_true, yhat_test)
    per_rmse = rmse(y_true, yhat_test)
    names = outputs
    print("\n==== Test Metrics (original units) ====")
    for i, name in enumerate(names):
        print(f"{name:>12s} | MAE={per_mae[i]:.6f} | RMSE={per_rmse[i]:.6f}")
    print(f"{'Average':>12s} | MAE={per_mae.mean():.6f} | RMSE={per_rmse.mean():.6f}")

    # Preview a few predictions
    preview = min(5, len(y_true))
    print("\nSample predictions (first {} rows):".format(preview))
    for i in range(preview):
        print(f"y_true={y_true[i]}  |  y_pred={yhat_test[i]}")

    print(f"\nArtifacts saved to: {out_dir.resolve()}")

def build_argparser():
    p = argparse.ArgumentParser(description="FT-Transformer Tabular 4->3 Regression — Plus")
    p.add_argument("--csv", type=str, default="data/lhs_dynamic_incremental-2mm_filtered.csv", help="Path to CSV file")
    p.add_argument("--out_dir", type=str, default="runs/ft_transformer_plus", help="Output directory")
    p.add_argument("--inputs", type=str, nargs="*", default=["d", "w", "n1", "R"], help="Input column names (4)")
    p.add_argument("--outputs", type=str, nargs="*", default=["Fy_N", "G_N", "Fy_over_G"], help="Output column names (3)")

    p.add_argument("--val_size", type=float, default=0.15, help="Validation size ratio")
    p.add_argument("--test_size", type=float, default=0.1, help="Test size ratio")
    p.add_argument("--seed", type=int, default=45)
    p.add_argument("--cpu", action="store_true", help="Force CPU")

    # Model
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--d_token", type=int, default=128)
    p.add_argument("--n_heads", type=int, default=4)
    p.add_argument("--ffn_ratio", type=float, default=4.0)
    p.add_argument("--attn_drop", type=float, default=0.1)
    p.add_argument("--ffn_drop", type=float, default=0.1)
    p.add_argument("--resid_drop", type=float, default=0.1)
    p.add_argument("--activation", type=str, default="gelu", choices=["relu", "gelu", "silu", "reglu", "geglu"])

    # Train
    p.add_argument("--epochs", type=int, default=400)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--eval_batch_size", type=int, default=1024)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--lr_min", type=float, default=1e-5)
    p.add_argument("--weight_decay", type=float, default=1e-3)
    p.add_argument("--scheduler", type=str, default="cosine", choices=["onecycle", "cosine", "cosine_wr", "plateau"])
    p.add_argument("--loss", type=str, default="huber", choices=["mse", "huber"])
    p.add_argument("--patience", type=int, default=60, help="Early stopping patience (epochs)")
    p.add_argument("--min_delta", type=float, default=1e-5, help="Minimum improvement to reset patience")

    # Multi-task weights
    p.add_argument("--task_weights", type=float, nargs="*", default=[1, 1, 1],
                   help="Per-output weights for multi-task loss; length must equal number of outputs")

    # Ratio consistency (Fy/G -> Fy_over_G)
    p.add_argument("--use_ratio_consistency", action="store_true", default=False,
                   help="Enable ratio consistency loss")
    p.add_argument("--consis_lambda", type=float, default=0.5, help="Weight for ratio consistency loss")
    p.add_argument("--fy_idx", type=int, default=0, help="Index of Fy output in outputs list")
    p.add_argument("--g_idx", type=int, default=1, help="Index of G output in outputs list")
    p.add_argument("--ratio_idx", type=int, default=2, help="Index of Fy_over_G output in outputs list")

    # EMA
    p.add_argument("--ema_decay", type=float, default=0.999, help="EMA decay; set 0 to disable")

    return p

if __name__ == "__main__":
    args = build_argparser().parse_args()
    train_loop(args)
