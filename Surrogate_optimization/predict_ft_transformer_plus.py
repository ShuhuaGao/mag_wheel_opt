# -*- coding: utf-8 -*-
"""FT-Transformer Plus 单点前向推理。

使用方法：修改“输入参数”区域的 d、w、n1、R，然后直接运行本程序。
模型、scaler 和输出文件位置均已设置，无需命令行参数。
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch


# ============================= 输入参数 =============================
INPUT_PARAMS = {
    "d": 10.0,
    "w": 20.0,
    "n1": 1.5,
    "R": 25.0,
}

# ============================= 固定配置 =============================
MODEL_DIR = Path("runs/ft_transformer_plus")
MODEL_PATH = MODEL_DIR / "model.pt"
X_SCALER_PATH = MODEL_DIR / "x_scaler.joblib"
Y_SCALER_PATH = MODEL_DIR / "y_scaler.joblib"
CORE_PROGRAM = Path(__file__).with_name("optimize_ft_transformer_plus.py")
OUTPUT_CSV = MODEL_DIR / "single_point_prediction.csv"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_core_model_definition():
    """复用优化程序中与 Plus 权重严格一致的网络定义。"""
    spec = importlib.util.spec_from_file_location("ft_plus_core", CORE_PROGRAM)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"无法加载模型定义：{CORE_PROGRAM}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def validate_files():
    for path in (MODEL_PATH, X_SCALER_PATH, Y_SCALER_PATH, CORE_PROGRAM):
        if not path.exists():
            raise FileNotFoundError(f"缺少必要文件：{path.resolve()}")


def validate_input(params):
    expected = ["d", "w", "n1", "R"]
    missing = [name for name in expected if name not in params]
    if missing:
        raise KeyError(f"缺少输入参数：{missing}")
    values = np.array([[float(params[name]) for name in expected]], dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError("输入参数必须全部是有限数值。")
    return expected, values


def predict_one(params=INPUT_PARAMS):
    validate_files()
    names, x = validate_input(params)
    core = load_core_model_definition()
    x_scaler = joblib.load(X_SCALER_PATH)
    y_scaler = joblib.load(Y_SCALER_PATH)
    model = core.load_model(str(MODEL_DIR), MODEL_PATH.name, "gelu")
    model.eval()

    x_scaled = x_scaler.transform(x).astype(np.float32)
    with torch.no_grad():
        y_scaled = model(torch.from_numpy(x_scaled).to(DEVICE)).cpu().numpy()
    y = y_scaler.inverse_transform(y_scaled[:, :3])[0]

    F = float(y[0])
    G = float(y[1])
    ratio_model = float(y[2])
    ratio_calculated = F / G if abs(G) > 1e-12 else float("nan")

    result = {name: float(x[0, i]) for i, name in enumerate(names)}
    result.update({
        "F": F,
        "G": G,
        "F_over_G_model": ratio_model,
        "F_over_G_calculated": ratio_calculated,
        "ratio_difference": ratio_model - ratio_calculated,
    })
    return result


def main():
    result = predict_one()
    pd.DataFrame([result]).to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")

    print("\n========== FT-Transformer Plus 前向推理 ==========")
    print(f"输入：d={result['d']:.6f}, w={result['w']:.6f}, "
          f"n1={result['n1']:.6f}, R={result['R']:.6f}")
    print(f"预测 F：{result['F']:.8f}")
    print(f"预测 G：{result['G']:.8f}")
    print(f"模型输出 F/G：{result['F_over_G_model']:.8f}")
    print(f"根据 F÷G 计算：{result['F_over_G_calculated']:.8f}")
    print(f"两种比值之差：{result['ratio_difference']:.8f}")
    print(f"结果 CSV：{OUTPUT_CSV.resolve()}")


if __name__ == "__main__":
    main()
