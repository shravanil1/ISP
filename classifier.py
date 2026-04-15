import numpy as np
import cv2
from dataclasses import dataclass
from typing import List, Tuple

from detector import FruitRegion


# ── Thresholds — tune these for your camera + fruit ──────────────────────────
#
#   ENTROPY_THRESHOLD   : Shannon entropy (bits) of the whole-fruit temp
#                         distribution. Catches broad internal rot where
#                         many pixels deviate from the mean.
#                         Typical fresh apple ≈ 3.0–4.0 bits.
#
#   STD_THRESHOLD       : Standard deviation (°C) of pixel temps inside the
#                         region. Complements entropy — catches cases where
#                         a bimodal distribution (e.g. one big cold patch)
#                         may not raise entropy much but does raise std.
#
#   COLD_RATIO_THRESHOLD: Fraction of pixels that are more than
#                         COLD_DELTA °C below the fruit's mean temperature.
#                         Bruised tissue loses moisture → evaporative cooling
#                         → localised cold patch. Even a small patch (bruise)
#                         shows up here while barely moving global entropy.
#
#   COLD_DELTA          : How many °C below t_avg counts as a "cold pixel".
#                         Keep this at 1.0–1.5°C so normal gradient noise
#                         doesn't trigger false positives.
#
# A fruit is BAD if ANY ONE of the three conditions is met.
# Lower a threshold to make the classifier stricter (more Bad calls).
# Raise it to make it more lenient (more Good calls).

ENTROPY_THRESHOLD    = 4.5   # bits
STD_THRESHOLD        = 1.2   # °C
COLD_RATIO_THRESHOLD = 0.10  # 10 % of pixels
COLD_DELTA           = 1.2   # °C below mean → counts as cold pixel


# ── Data Class ────────────────────────────────────────────────────────────────

@dataclass
class ClassifiedFruit:
    region:     FruitRegion
    temps:      np.ndarray  # 1-D array of per-pixel temperatures (°C)
    t_avg:      float
    t_min:      float
    t_max:      float
    entropy:    float       # Shannon entropy of temp distribution (bits)
    std:        float       # standard deviation of temps (°C)
    cold_ratio: float       # fraction of pixels below (t_avg - COLD_DELTA)
    reason:     str         # which rule triggered: "entropy"|"std"|"cold"|"ok"
    label:      str         # "Good" | "Bad"


# ── Temperature Extraction ────────────────────────────────────────────────────

def extract_temps_from_thdata(mask: np.ndarray,
                               thdata: np.ndarray,
                               heatmap_shape: Tuple[int, int]) -> np.ndarray:
    """Extract per-pixel °C temps from raw TC001 thermal bytes."""
    th_mask = cv2.resize(mask,
                         (thdata.shape[1], thdata.shape[0]),
                         interpolation=cv2.INTER_NEAREST)
    ys, xs = np.where(th_mask > 0)
    if len(ys) == 0:
        return np.array([])

    hi = thdata[ys, xs, 0].astype(np.float32)
    lo = thdata[ys, xs, 1].astype(np.float32) * 256
    return (hi + lo) / 64 - 273.15


def extract_temps_from_heatmap(mask: np.ndarray,
                                heatmap: np.ndarray) -> np.ndarray:
    """Fallback proxy using blue channel when raw thdata is unavailable."""
    b_channel  = heatmap[:, :, 0]
    region_pix = b_channel[mask > 0].astype(np.float32)
    return 40.0 - (region_pix / 255.0) * 30.0


# ── Entropy ───────────────────────────────────────────────────────────────────

def compute_entropy(temps: np.ndarray) -> float:
    """
    Shannon entropy (bits) of the temperature histogram.
    Uses 64 fixed-width bins. Empty bins are dropped before computing.
    """
    if len(temps) == 0:
        return 0.0
    hist, _ = np.histogram(temps, bins=64)
    hist    = hist[hist > 0]
    probs   = hist / hist.sum()
    return float(-np.sum(probs * np.log2(probs)))


# ── Classifier ────────────────────────────────────────────────────────────────

def classify_fruit(region: FruitRegion,
                   heatmap: np.ndarray,
                   thdata: np.ndarray = None) -> ClassifiedFruit:
    """
    Three-signal classifier:

    1. ENTROPY  — global spread of the temperature distribution.
                  Catches internal rot and broad defects.

    2. STD      — standard deviation of pixel temperatures.
                  Catches bimodal distributions (e.g. one large cold patch)
                  that entropy can underweight.

    3. COLD RATIO — fraction of pixels more than COLD_DELTA °C below the
                    fruit mean. Catches localised bruising: damaged tissue
                    loses moisture → evaporative cooling → cold patch.
                    This is the primary signal for your bruised apple.

    A fruit is labelled Bad if ANY signal exceeds its threshold.
    The `reason` field records which rule fired first (for debugging).
    """
    if thdata is not None:
        temps = extract_temps_from_thdata(region.mask, thdata, heatmap.shape[:2])
    else:
        temps = extract_temps_from_heatmap(region.mask, heatmap)

    if len(temps) == 0:
        return ClassifiedFruit(
            region=region, temps=temps,
            t_avg=0.0, t_min=0.0, t_max=0.0,
            entropy=0.0, std=0.0, cold_ratio=0.0,
            reason="no_pixels", label="Bad",
        )

    t_avg      = float(np.mean(temps))
    t_min      = float(np.min(temps))
    t_max      = float(np.max(temps))
    entropy    = compute_entropy(temps)
    std        = float(np.std(temps))
    cold_ratio = float(np.sum(temps < (t_avg - COLD_DELTA)) / len(temps))

    # ── Decision logic (any one rule → Bad) ──────────────────────────────────
    if entropy > ENTROPY_THRESHOLD:
        label, reason = "Bad", "entropy"
    elif std > STD_THRESHOLD:
        label, reason = "Bad", "std"
    elif cold_ratio > COLD_RATIO_THRESHOLD:
        label, reason = "Bad", "cold"
    else:
        label, reason = "Good", "ok"

    return ClassifiedFruit(
        region     = region,
        temps      = temps,
        t_avg      = round(t_avg,      2),
        t_min      = round(t_min,      2),
        t_max      = round(t_max,      2),
        entropy    = round(entropy,    3),
        std        = round(std,        3),
        cold_ratio = round(cold_ratio, 3),
        reason     = reason,
        label      = label,
    )


def classify_all(fruits: List[FruitRegion],
                 heatmap: np.ndarray,
                 thdata: np.ndarray = None) -> List[ClassifiedFruit]:
    """Run the combined classifier on every detected fruit region."""
    return [classify_fruit(f, heatmap, thdata) for f in fruits]


# ── Visualization ─────────────────────────────────────────────────────────────

def draw_results(frame: np.ndarray,
                 results: List[ClassifiedFruit]) -> np.ndarray:
    vis = frame.copy()

    for r in results:
        color = (0, 255, 80) if r.label == "Good" else (0, 0, 255)
        x, y, w, h = r.region.bbox

        # Contour
        cv2.drawContours(vis, [r.region.contour], -1, (0, 0, 0), 4)
        cv2.drawContours(vis, [r.region.contour], -1, color,    2)

        # Bounding box
        cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 0, 0), 3)
        cv2.rectangle(vis, (x, y), (x + w, y + h), color,    1)

        # Overlay — reason shown so you can see which rule fired
        lines = [
            r.label,
            f"H={r.entropy:.2f}b  std={r.std:.2f}",
            f"cold={r.cold_ratio:.2f}  [{r.reason}]",
            f"Tavg={r.t_avg:.1f}C",
        ]
        for i, line in enumerate(lines):
            cv2.putText(vis, line, (x + 1, y - 7  - i * 16),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(vis, line, (x,     y - 8  - i * 16),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, color,    1, cv2.LINE_AA)

    return vis