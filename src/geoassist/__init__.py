"""geoassist: transparent, step-by-step tools for seismic inversion workflows.

Module 1 (this release): well log import and first-hand QC.

    >>> from geoassist.wells import load_well
    >>> from geoassist.qc import run_qc
    >>> well = load_well("BNK-4.las")
    >>> qc = run_qc(well)
    >>> qc.coverage
"""

__version__ = "0.1.0"
