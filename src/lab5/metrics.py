from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp


def calculate_psi(reference, generated, bins: int = 10) -> float:
    """Population Stability Index using reference quantile bins."""
    ref = np.asarray(reference, dtype=float)
    gen = np.asarray(generated, dtype=float)
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 2:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    ref_counts = np.histogram(ref, bins=edges)[0].astype(float)
    gen_counts = np.histogram(gen, bins=edges)[0].astype(float)
    ref_pct = np.clip(ref_counts / max(ref_counts.sum(), 1), 1e-6, None)
    gen_pct = np.clip(gen_counts / max(gen_counts.sum(), 1), 1e-6, None)
    return float(np.sum((gen_pct - ref_pct) * np.log(gen_pct / ref_pct)))


def compare_distributions(
    reference: pd.DataFrame,
    generated: pd.DataFrame,
    bins: int = 10,
) -> pd.DataFrame:
    rows = []
    for column in reference.columns:
        if column == "target" or column not in generated.columns:
            continue
        ref = reference[column].to_numpy(dtype=float)
        gen = generated[column].to_numpy(dtype=float)
        ks = ks_2samp(ref, gen)
        psi = calculate_psi(ref, gen, bins)
        rows.append(
            {
                "feature": column,
                "psi": psi,
                "ks_statistic": float(ks.statistic),
                "ks_pvalue": float(ks.pvalue),
            }
        )
    ref_props = (
        reference["target"].value_counts(normalize=True).reindex(range(3), fill_value=0)
    )
    gen_props = (
        generated["target"].value_counts(normalize=True).reindex(range(3), fill_value=0)
    )
    for cls in range(3):
        ref_p = max(float(ref_props.loc[cls]), 1e-6)
        gen_p = max(float(gen_props.loc[cls]), 1e-6)
        contribution = (gen_p - ref_p) * np.log(gen_p / ref_p)
        rows.append(
            {
                "feature": f"class_{cls}_proportion",
                "psi": float(contribution),
                "ks_statistic": abs(
                    float(ref_props.loc[cls]) - float(gen_props.loc[cls])
                ),
                "ks_pvalue": np.nan,
            }
        )
    return pd.DataFrame(rows)
