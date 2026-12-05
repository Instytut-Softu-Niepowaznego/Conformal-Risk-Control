"""Conformal Risk Control dla ryzyka pominięcia etykiet (FNR).

Opracowanie własne publikacji Angelopoulos i in., *Conformal Risk Control*,
ICLR 2024. To nie jest oficjalna implementacja autorów.
"""

from crc.calibration import (
    LAMBDA_MAX,
    crc_lambda,
    crc_lambda_reference,
    crc_objective,
    empirical_risk_curve,
    fnr_loss,
    naive_lambda,
    set_size,
)
from crc.protocol import Config

__all__ = [
    "LAMBDA_MAX",
    "Config",
    "crc_lambda",
    "crc_lambda_reference",
    "crc_objective",
    "empirical_risk_curve",
    "fnr_loss",
    "naive_lambda",
    "set_size",
]
