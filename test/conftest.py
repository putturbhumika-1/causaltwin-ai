"""Pytest bootstrap configuration for Windows Python 3.14 + scikit-learn OpenMP compatibility."""

import faulthandler
import os

# Disable faulthandler before pytest imports scikit-learn's vcomp140.dll on Windows
if faulthandler.is_enabled():
    faulthandler.disable()

os.environ.setdefault("OMP_NUM_THREADS", "1")

# Pre-load numpy/scipy/sklearn in deterministic order during conftest initialization
import numpy  # noqa: E402, F401
import scipy  # noqa: E402, F401
import sklearn  # noqa: E402, F401
