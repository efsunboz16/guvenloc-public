"""M2 skorunun eğitim, değerlendirme ve canlı çıkarımda ortak öznitelikleri."""
from __future__ import annotations

import numpy as np

SPREAD_NAN_M = 50.0


def training_entropy_fill(entropy) -> float:
    values = np.asarray(entropy, dtype=float)
    finite = values[np.isfinite(values)]
    return float(finite.max()) if finite.size else 0.0


def feature_vector(row, names, entropy_fill: float) -> np.ndarray:
    """Dönüşüm tek kareyi veya sütunları aynı kurallarla işler."""
    entropy, spread = row["entropy_bits"], row["spread_m"]
    columns = {
        "log1p_support": np.log1p(np.maximum(row["support"], 0)),
        "log1p_sum_c": np.log1p(row["sum_c"]),
        "support_frac": row["support_frac"],
        "rho": row["rho"],
        "spread_m": np.where(np.isfinite(spread), spread, SPREAD_NAN_M),
        "entropy_bits": np.where(np.isfinite(entropy), entropy, entropy_fill),
        "frac_dropped": row["frac_dropped"],
    }
    if "log1p_inliers" in names:
        columns["log1p_inliers"] = np.log1p(np.maximum(row["n_inliers"], 0))
    return np.stack([np.asarray(columns[name], dtype=float) for name in names], axis=-1)
