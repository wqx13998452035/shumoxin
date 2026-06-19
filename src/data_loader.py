from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pypdf import PdfReader


def read_problem_pdf(pdf_path: str | Path) -> str:
    reader = PdfReader(str(pdf_path))
    pages = [(p.extract_text() or "") for p in reader.pages]
    return "\n\n".join(pages)


def excel_inventory(excel_path: str | Path) -> list[dict[str, Any]]:
    xl = pd.ExcelFile(excel_path)
    rows: list[dict[str, Any]] = []
    for sheet in xl.sheet_names:
        df = pd.read_excel(excel_path, sheet_name=sheet)
        rows.append(
            {
                "sheet": sheet,
                "rows": len(df),
                "columns": len(df.columns),
                "column_names": list(map(str, df.columns)),
                "dtypes": {str(c): str(t) for c, t in df.dtypes.items()},
                "missing_values": int(df.isna().sum().sum()),
            }
        )
    return rows


def load_signal_sheet(excel_path: str | Path, sheet_name: str) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    df = pd.read_excel(excel_path, sheet_name=sheet_name)
    time_col = infer_time_col(df)
    signal_col = infer_signal_col(df, time_col)
    clean = df[[time_col, signal_col]].dropna().copy()
    return clean[time_col].to_numpy(float), clean[signal_col].to_numpy(float), clean


def infer_time_col(df: pd.DataFrame) -> str:
    best_col = None
    best_score = -1.0
    for col in df.columns:
        s = df[col].dropna()
        if len(s) < 3 or not pd.api.types.is_numeric_dtype(s):
            continue
        v = s.to_numpy(float)
        d = np.diff(v)
        score = float(np.mean(d > 0)) - float(np.std(d) / (abs(np.median(d)) + 1e-30))
        if score > best_score:
            best_col = str(col)
            best_score = score
    if best_col is None:
        raise ValueError("No numeric monotonic time column was found.")
    return best_col


def infer_signal_col(df: pd.DataFrame, time_col: str) -> str:
    candidates = [c for c in df.columns if str(c) != time_col and pd.api.types.is_numeric_dtype(df[c])]
    if not candidates:
        raise ValueError("No numeric signal column was found.")
    return str(max(candidates, key=lambda c: float(df[c].std(skipna=True))))


def signal_audit(t: np.ndarray, x: np.ndarray) -> dict[str, Any]:
    dt = np.diff(t)
    med_dt = float(np.median(dt))
    fs = 1.0 / med_dt
    robust_z = np.abs((x - np.median(x)) / (1.4826 * np.median(np.abs(x - np.median(x))) + 1e-30))
    return {
        "n": int(len(x)),
        "time_start": float(t[0]),
        "time_end": float(t[-1]),
        "duration": float(t[-1] - t[0]),
        "median_dt": med_dt,
        "min_dt": float(dt.min()),
        "max_dt": float(dt.max()),
        "fs": float(fs),
        "nyquist": float(fs / 2),
        "uniform_sampling": bool(np.allclose(dt, med_dt, rtol=1e-8, atol=1e-10)),
        "duplicate_time_count": int(len(t) - len(np.unique(t))),
        "mean": float(np.mean(x)),
        "std": float(np.std(x, ddof=1)),
        "min": float(np.min(x)),
        "max": float(np.max(x)),
        "peak_to_peak": float(np.ptp(x)),
        "missing_count": int(np.isnan(t).sum() + np.isnan(x).sum()),
        "robust_outlier_count_abs_z_gt_6": int(np.sum(robust_z > 6)),
    }
