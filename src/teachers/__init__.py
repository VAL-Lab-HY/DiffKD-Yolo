import importlib

import torch
from torch import nn

# name → (module, class). Imported lazily so each teacher only needs its own dependencies.
TEACHERS = {
    "retinexformer": (".retinexformer", "RetinexFormer"),
    "irformer": (".irformer", "Model"),
    "mbllen": (".mbllen", "MBLLEN"),
}


def build_teacher(name, **kwargs):
    if name not in TEACHERS:
        raise KeyError(f"Unknown teacher '{name}'. Available: {list(TEACHERS)}")
    module_name, class_name = TEACHERS[name]
    return getattr(importlib.import_module(module_name, __name__), class_name)(**kwargs)


def load_teacher(checkpoint, name=None, args=None):
    """Teacher model from ``checkpoint`` (the config's ``teacher.checkpoint`` / ``type`` / ``args``).

    - Ultralytics checkpoint (``model`` / ``ema`` hold the pickled model): returned as is, ``name`` unused.
    - State dict (BasicSR ``params`` / ``params_ema``, ``state_dict`` or raw): loaded with ``strict=True`` into
      ``build_teacher(name, **args)``.
    """
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if isinstance(ckpt, nn.Module):
        return ckpt
    if "model" in ckpt or "ema" in ckpt:
        return ckpt.get("model") or ckpt.get("ema")
    for key in ("params", "params_ema", "state_dict"):
        if key in ckpt:
            ckpt = ckpt[key]
            break
    if name is None:
        raise ValueError(f"'{checkpoint}' holds only a state_dict: set 'teacher.type' in the config to build the model")
    model = build_teacher(name, **(args or {}))
    model.load_state_dict(ckpt, strict=True)
    return model
