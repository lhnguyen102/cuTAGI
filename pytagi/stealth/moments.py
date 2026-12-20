from dataclasses import dataclass

import numpy as np


@dataclass
class Moments:
    """Mean and variance of one tensor."""

    mu: np.ndarray
    var: np.ndarray


@dataclass
class MomentsDelta:
    """Corrections of the mean and variance of one tensor."""

    dmu: np.ndarray
    dvar: np.ndarray
