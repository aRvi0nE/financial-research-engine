"""Frozen statistical methodology; no execution or strategy settings."""
CALIBRATION_FRACTION=0.20
ADAPTIVE_DAYS=30
CUSUM_SPAN=100
CUSUM_THRESHOLD=1.0
HORIZONS=(1,7,30,90)
N_BOOT=4999
RANDOM_STATE=42
ALPHA=0.05

INITIAL_YEARS=4
EVAL_MONTHS=6
MIN_PLATEAU=3
CORRELATION=0.80
VERSION="2.1"

def manifest(frequencies):
    return {
        "version":VERSION,"sampling_frequencies":list(frequencies),
        "calibration_fraction":CALIBRATION_FRACTION,"adaptive_days":ADAPTIVE_DAYS,
        "cusum_span":CUSUM_SPAN,"cusum_threshold":CUSUM_THRESHOLD,
        "horizons":list(HORIZONS),"n_boot":N_BOOT,"random_state":RANDOM_STATE,
        "block_days":2*max(HORIZONS),"alpha":ALPHA,
        "minimum_plateau_points":MIN_PLATEAU,"absolute_correlation_threshold":CORRELATION,
        "initial_years":INITIAL_YEARS,"evaluation_months":EVAL_MONTHS,
        "split_fraction":0.8,
    }
