"""Realistic multi-round wet-lab assay corruption & drift simulators for ultra-low-N stress tests.

Models four real-world experimental assay pathologies under <=10-round low-throughput campaigns:
  1. `nonlinear_round_drift`: Distinct monotonic global-epistasis + round-specific power/scale/shift
     assay drift g_r(y) applied independently to each DBTL round r = 0..T.
  2. `lod_005_ceil_035`: Simultaneous lower limit of detection (LOD = 0.05) left-censoring and
     instrument saturation ceiling (0.35) right-censoring + background floor noise.
  3. `heavy_tail_outliers`: 10% heavy-tailed plate-swap / Student-t outliers + 15% heteroscedastic
     multiplicative assay noise.
  4. `wetlab_combined`: Simultaneous LOD (0.04) + Ceiling (0.45) + 12% heteroscedastic noise +
     monotonic round-to-round nonlinear calibration drift + 6% outliers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np


@dataclass(frozen=True)
class AssayRegime:
    """Configuration for a wet-lab assay measurement model."""

    name: str
    lod: float = 0.0
    ceiling: float = 1.0
    heteroscedastic_std: float = 0.0
    bg_noise_std: float = 0.0
    round_drift_mode: str = "none"   # 'none', 'affine', 'nonlinear'
    outlier_rate: float = 0.0
    outlier_scale: float = 0.35
    description: str = ""


ASSAY_REGIMES: Dict[str, AssayRegime] = {
    "clean": AssayRegime(
        name="clean",
        description="Unmodified normalized experimental wet-lab measurements",
    ),
    "nonlinear_round_drift": AssayRegime(
        name="nonlinear_round_drift",
        heteroscedastic_std=0.05,
        round_drift_mode="nonlinear",
        description="Distinct monotonic power/scale/offset assay drift every DBTL round",
    ),
    "lod_005_ceil_035": AssayRegime(
        name="lod_005_ceil_035",
        lod=0.05,
        ceiling=0.35,
        heteroscedastic_std=0.06,
        bg_noise_std=0.008,
        description="Simultaneous LOD=0.05 left-censoring & ceiling=0.35 saturation + floor noise",
    ),
    "heavy_tail_outliers": AssayRegime(
        name="heavy_tail_outliers",
        heteroscedastic_std=0.15,
        outlier_rate=0.10,
        outlier_scale=0.35,
        description="10% heavy-tailed plate-swap outliers + 15% heteroscedastic assay noise",
    ),
    "wetlab_combined": AssayRegime(
        name="wetlab_combined",
        lod=0.04,
        ceiling=0.45,
        heteroscedastic_std=0.12,
        bg_noise_std=0.006,
        round_drift_mode="nonlinear",
        outlier_rate=0.06,
        outlier_scale=0.30,
        description="Combined LOD + ceiling + heteroscedastic noise + nonlinear round drift + outliers",
    ),
}


class WetLabAssayOracle:
    """Stateful per-campaign noisy & drifted experimental assay oracle.

    Generates deterministic, seed-reproducible round-specific calibration drifts while
    always keeping ground-truth `y_true` hidden for fair evaluation.
    """

    def __init__(self, regime: AssayRegime, seed: int = 0, max_rounds: int = 20) -> None:
        self.regime = regime
        self.rng = np.random.default_rng(seed * 9973 + 17)
        # Pre-generate deterministic round-level monotonic calibration parameters
        self.round_gamma = self.rng.uniform(0.55, 2.20, size=max_rounds)   # monotonic power exponent
        self.round_scale = self.rng.uniform(0.55, 1.85, size=max_rounds)   # plate gain drift
        self.round_shift = self.rng.uniform(-0.08, 0.12, size=max_rounds)  # baseline offset drift
        # Keep round 0 near canonical baseline
        self.round_gamma[0] = 1.0
        self.round_scale[0] = 1.0
        self.round_shift[0] = 0.0

    def observe(self, y_true_batch: np.ndarray, round_idx: int) -> np.ndarray:
        """Transform true fitness values into realistic wet-lab assay readouts for round `round_idx`."""
        y = np.asarray(y_true_batch, dtype=np.float64).copy()
        reg = self.regime
        if reg.name == "clean":
            return y

        # 1. Heteroscedastic multiplicative + additive measurement noise
        if reg.heteroscedastic_std > 0.0:
            sigma = reg.heteroscedastic_std * (0.04 + np.abs(y))
            y = y + self.rng.normal(0.0, sigma)

        # 2. Heavy-tailed assay outliers (e.g., pipetting / well-swap / spike errors)
        if reg.outlier_rate > 0.0:
            is_out = self.rng.random(size=len(y)) < reg.outlier_rate
            if np.any(is_out):
                # Mixture of severe drop-outs and false-positive fluorescence spikes
                spikes = self.rng.standard_t(df=2.5, size=int(np.sum(is_out)))
                spikes = np.clip(spikes, -3.5, 3.5) * reg.outlier_scale
                y[is_out] = np.clip(y[is_out] + spikes, 0.0, 1.25)

        # 3. Left censoring (LOD) + dead-control background floor spread
        if reg.lod > 0.0:
            below = y <= reg.lod
            y[below] = reg.lod
            if reg.bg_noise_std > 0.0:
                y[below] = np.maximum(
                    0.0, reg.lod + self.rng.normal(0.0, reg.bg_noise_std, size=int(np.sum(below)))
                )
        else:
            y = np.maximum(0.0, y)

        # 4. Right censoring (instrument saturation ceiling)
        if reg.ceiling < 1.0:
            above = y >= reg.ceiling
            y[above] = reg.ceiling
            if reg.bg_noise_std > 0.0:
                y[above] = reg.ceiling + self.rng.normal(
                    0.0, 0.5 * reg.bg_noise_std, size=int(np.sum(above))
                )

        # 5. Inter-round monotonic calibration drift g_r(y)
        r = min(int(round_idx), len(self.round_gamma) - 1)
        if reg.round_drift_mode == "affine":
            y = self.round_scale[r] * y + self.round_shift[r]
        elif reg.round_drift_mode == "nonlinear":
            y_pos = np.maximum(0.0, y)
            # Strictly increasing power-law + gain + offset drift per round
            y = self.round_scale[r] * np.power(y_pos + 1e-4, self.round_gamma[r]) + self.round_shift[r]

        return y.astype(np.float64)
