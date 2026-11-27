#!/usr/bin/env python3
"""
PV-SLM concept prototype
Module 2: Configuration, uncertainty layer, and disproportionality statistics

- PVSLMConfig: settings for the PLANNED fine-tuned model (not trained yet).
- SplitConformalCalibrator: standard split-conformal prediction sets. Its coverage
  guarantee only holds once it is calibrated on real held-out model probabilities;
  nothing in this prototype has produced such probabilities yet.
- disproportionality(): PRR, ROR and the BCPNN Information Component (IC) with the
  closed-form credibility-interval approximation from Noren et al. (2013),
  Stat Methods Med Res 22(1):57-69.
"""

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple


@dataclass
class PVSLMConfig:
    base_model: str = "meta-llama/Llama-3.1-8B-Instruct"  # candidate backbone, not yet fine-tuned
    meddra_version: str = "demo subset (licensed MedDRA required for real use)"
    max_seq_length: int = 4096
    lora_r: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.05
    target_modules: List[str] = field(default_factory=lambda: [
        "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    conformal_alpha: float = 0.05
    signal_min_cases: int = 3


class SplitConformalCalibrator:
    """Split conformal prediction (Vovk et al.; Angelopoulos & Bates 2021).

    calibrate() takes the model's probability for the TRUE class on n held-out
    calibration cases. predict_set() returns every class whose probability is at
    least 1 - q_hat. With exchangeable data, the set contains the true class with
    probability >= 1 - alpha. A set with more than one class means "uncertain"
    and the case should go to a human reviewer.
    """

    def __init__(self, alpha: float = 0.05):
        self.alpha = alpha
        self.q_hat: float | None = None

    def calibrate(self, true_class_probs: List[float]) -> float:
        n = len(true_class_probs)
        if n == 0:
            raise ValueError("Calibration set cannot be empty.")
        scores = sorted(1.0 - p for p in true_class_probs)
        k = math.ceil((n + 1) * (1.0 - self.alpha))
        if k > n:
            raise ValueError(f"Need at least {math.ceil(1 / self.alpha) - 1} calibration cases for alpha={self.alpha}.")
        self.q_hat = scores[k - 1]
        return self.q_hat

    def predict_set(self, class_probs: Dict[str, float]) -> Tuple[List[str], bool]:
        if self.q_hat is None:
            raise RuntimeError("Calibrator has not been calibrated.")
        threshold = 1.0 - self.q_hat
        included = [c for c, p in sorted(class_probs.items(), key=lambda x: -x[1]) if p >= threshold]
        needs_review = len(included) != 1
        if not included:
            included = [max(class_probs, key=class_probs.get)]
        return included, needs_review


def disproportionality(n_drug_event: int, n_drug: int, n_event: int, n_total: int,
                       min_cases: int = 3) -> Dict[str, Any]:
    """2x2 disproportionality for one drug-event pair.

    a = reports with drug and event, b = drug without event,
    c = event without drug, d = neither.
    """
    a = n_drug_event
    b = n_drug - a
    c = n_event - a
    d = n_total - a - b - c
    expected = n_drug * n_event / n_total

    prr = (a / (a + b)) / (c / (c + d))
    ror = (a * d) / (b * c)
    ln_ror_se = math.sqrt(1 / a + 1 / b + 1 / c + 1 / d)
    ror_025 = math.exp(math.log(ror) - 1.96 * ln_ror_se)

    # BCPNN IC with +0.5 shrinkage; IC025 via Noren et al. 2013 approximation
    ic = math.log2((a + 0.5) / (expected + 0.5))
    ic_025 = ic - 3.3 * (a + 0.5) ** -0.5 - 2.0 * (a + 0.5) ** -1.5

    return {
        "observed": a,
        "expected": round(expected, 1),
        "prr": round(prr, 2),
        "ror": round(ror, 2),
        "ror_lower_95": round(ror_025, 2),
        "ic": round(ic, 2),
        "ic_025": round(ic_025, 2),
        "disproportionate": bool(ic_025 > 0 and a >= min_cases),
    }
