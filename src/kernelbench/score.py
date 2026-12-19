import numpy as np


def _valid_speedups(
    is_correct: np.ndarray, baseline_speed: np.ndarray, actual_speed: np.ndarray
) -> np.ndarray:
    """Return finite positive speedup ratios for correct, validly timed samples."""
    correct_mask = np.asarray(is_correct, dtype=bool)
    baseline = np.asarray(baseline_speed, dtype=np.float64)
    actual = np.asarray(actual_speed, dtype=np.float64)
    valid_mask = (
        correct_mask
        & np.isfinite(baseline)
        & np.isfinite(actual)
        & (baseline > 0)
        & (actual > 0)
    )
    if not np.any(valid_mask):
        return np.empty(0, dtype=np.float64)
    return baseline[valid_mask] / actual[valid_mask]


def geometric_mean_speed_ratio_correct_only(
    is_correct: np.ndarray, baseline_speed: np.ndarray, actual_speed: np.ndarray, n: int
) -> float:
    """
    Geometric mean of the speed ratio for correct samples.
    Computed in log-space to avoid float64 overflow/underflow.
    """
    speed_up = _valid_speedups(is_correct, baseline_speed, actual_speed)
    if speed_up.size == 0:
        return 0.0
    return float(np.exp(np.mean(np.log(speed_up))))


def geometric_mean_speed_ratio_correct_and_faster_only(
    is_correct: np.ndarray, baseline_speed: np.ndarray, actual_speed: np.ndarray, n: int
) -> float:
    """
    Geometric mean of the speed ratio for correct samples that have speedup > 1.
    Computed in log-space to avoid float64 overflow/underflow.
    """
    speed_up = _valid_speedups(is_correct, baseline_speed, actual_speed)
    speed_up = speed_up[speed_up > 1]
    if speed_up.size == 0:
        return 0.0
    return float(np.exp(np.mean(np.log(speed_up))))


def fastp(
    is_correct: np.ndarray, baseline_speed: np.ndarray, actual_speed: np.ndarray, n: int, p: float
) -> float:
    """
    Rate of samples within a threshold p.
    """
    if n <= 0:
        return 0.0
    speed_up = _valid_speedups(is_correct, baseline_speed, actual_speed)
    fast_p_score = int(np.sum(speed_up > p))
    return float(fast_p_score / n)
