"""Feature KD modules: one per distilled (teacher, student) layer pair, picked by ``distill.method``.

Common interface: ``forward(student_feat, teacher_feat, weight=None, **kwargs)`` returns
``(student_feat, teacher_feat, kd_loss, aux_loss)``. ``weight`` is an optional (B, 1, H, W) spatial weight,
``kwargs`` may carry ``targets`` (FGD) and ``cond`` (DiffKD), and ``aux_loss`` is ``None`` or an extra loss
added unweighted (DiffKD's autoencoder reconstruction).
"""

from .diffkd import DiffKD
from .feature import FeatureKD
from .fgd import FGD

KD_METHODS = {"diffkd": DiffKD, "feature": FeatureKD, "fgd": FGD}


def build_kd_module(method, student_channels, teacher_channels, **kwargs):
    """``kwargs``: method-specific hyper-parameters (``distill.args`` in the config)."""
    if method not in KD_METHODS:
        raise ValueError(f"Unknown distill.method '{method}', expected one of {list(KD_METHODS)}")
    if method == "diffkd":
        # Wider teacher maps are compressed by DiffKD's autoencoder unless the config says otherwise
        kwargs.setdefault("use_ae", teacher_channels > student_channels)
    return KD_METHODS[method](student_channels=student_channels, teacher_channels=teacher_channels, **kwargs)
