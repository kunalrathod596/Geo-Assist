"""Net-to-gross maps from a most-likely-facies SEG-Y volume.

    >>> from geoassist.ntg import count_facies, net_to_gross
    >>> counts = count_facies("facies.sgy", tmin=582, tmax=1670)
    >>> ng = net_to_gross(counts, mixed="exclude")
    >>> ng.ng_clean                      # one value per trace
"""

from .compute import (GROSS, MIXED, FaciesCounts, NetToGross, classify, compare_mixed,
                      count_facies, net_to_gross)
from .report import write_report

__all__ = ["GROSS", "MIXED", "FaciesCounts", "NetToGross", "classify", "compare_mixed",
           "count_facies", "net_to_gross", "write_report"]
