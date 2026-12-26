"""geoassist: transparent, step-by-step tools for seismic inversion workflows.

In this release: well log import and QC, and net-to-gross from a facies volume.

    >>> from geoassist.wells import load_well
    >>> from geoassist.qc import run_qc
    >>> well = load_well("BNK-4.las")
    >>> qc = run_qc(well)
    >>> qc.coverage
"""

__version__ = "0.2.0a1"
