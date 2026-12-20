"""First-hand well log QC: flag, review, then apply the fixes you choose."""

from .checks import (QCResult, apply_qc, badhole_check, coverage, despike, detect_spikes,
                     find_gaps, flatline_check, interpolated_check, range_check, run_qc, spike_check, unit_check)
from .normalize import curve_stats, scale_curve, two_point_normalize
from .report import flagged_samples, gate_markdown, qc_wells

__all__ = ["QCResult", "run_qc", "apply_qc", "coverage", "find_gaps", "range_check",
           "detect_spikes", "spike_check", "flatline_check", "interpolated_check", "badhole_check", "unit_check",
           "despike", "curve_stats", "two_point_normalize", "scale_curve", "qc_wells",
           "flagged_samples", "gate_markdown"]
