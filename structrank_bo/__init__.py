"""StructRank-BO: Structure-Guided Multi-Prior Rank-Consistent Bayesian Optimization
for Ultra-Low-N Directed Evolution.
"""

import os

# Prevent Windows Anaconda MKL + PyTorch duplicate OpenMP runtime abort
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

__version__ = "0.1.0"
