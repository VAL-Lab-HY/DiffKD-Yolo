"""Teacher → student feature distillation: forward hooks on paired modules + one KD module per pair."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from ultralytics.utils import LOGGER
from ultralytics.utils.ops import xywh2xyxy

from src.kd import build_kd_module
from src.modules.lce import COND_CHANNELS, find_lce_stem, fuse_light_conditions


def _first_tensor(out):
    if isinstance(out, torch.Tensor):
        return out
    items = out.values() if isinstance(out, dict) else out if isinstance(out, (list, tuple)) else ()
    return next((t for t in map(_first_tensor, items) if t is not None), None)


def _out_channels(module):
    # Ultralytics C2f-like blocks: output = cv2 (the first Conv2d found below would be cv1)
    if hasattr(module, "cv2") and hasattr(module.cv2, "conv"):
        return module.cv2.conv.out_channels
    for attr in ("out_channels", "num_features"):
        if hasattr(module, attr):
            return getattr(module, attr)
    if hasattr(module, "conv") and hasattr(module.conv, "out_channels"):
        return module.conv.out_channels
    for m in module.modules():
        if isinstance(m, nn.Conv2d):
            return m.out_channels
        if isinstance(m, nn.BatchNorm2d):
            return m.num_features
    return None


class FeatureHooks:
    """Forward hooks keeping the latest output of each named module, in the order of ``names``."""

    def __init__(self, model, names, detach=False):
        named = dict(model.named_modules())
        missing = [n for n in names if n not in named]
        if missing:
            raise KeyError(
                f"modules {missing} not found in {type(model).__name__}; "
                "list the names with tools/inspect_model.py or tools/inspect_teacher.py"
            )
        self.modules = [named[n] for n in names]
        self.detach = detach
        self.outputs = {}  # pair index → feature
        self._handles = []

    def register(self):
        self.remove()
        for i, module in enumerate(self.modules):
            self._handles.append(module.register_forward_hook(self._hook(i)))

    def _hook(self, i):
        def hook(module, inputs, output):
            feat = _first_tensor(output)
            if feat is not None:
                self.outputs[i] = feat.detach() if self.detach else feat

        return hook

    def remove(self):
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self.outputs.clear()

    def pop(self):
        """Features of the last forward pass in ``names`` order, or ``None`` if some module did not run."""
        feats = [self.outputs.get(i) for i in range(len(self.modules))]
        self.outputs.clear()
        return None if any(f is None for f in feats) else feats


class Distiller:
    """Feature distillation from a frozen ``teacher`` into ``student``.

    The constructor arguments after ``teacher`` are the keys of the config's ``distill`` section:

    - ``layers``: list of ``{teacher, student}`` module names, with optional ``teacher_channels`` /
      ``student_channels`` (default: inferred from the module) and ``weight`` (default 1.0).
    - ``method`` / ``args``: KD module per layer pair and its hyper-parameters (src/kd/__init__.py).
    - ``loss_weight``: multiplies the summed KD loss.
    - ``darkness_weight``: weight the KD loss spatially with the student LCE's darkness map (needs ``student.lce``).
    - ``lce_guidance`` / ``lce_fusion_mode``: condition DiffKD on ``LCE(I_low) ⨁ LCE(I_enh)`` when the student
      has an LCE (src/modules/lce.py:fuse_light_conditions); the darkness map is then the fused weight.
    """

    def __init__(
        self,
        student,
        teacher,
        layers=None,
        method="diffkd",
        args=None,
        loss_weight=0.1,
        darkness_weight=False,
        lce_guidance=True,
        lce_fusion_mode="residual",
        teacher_input_size=None,
        device=None,
    ):
        if not layers:
            raise ValueError("distill.layers is empty: list the teacher / student module pairs to distill")
        self.student, self.teacher = student, teacher
        self.layers = layers
        self.method = method
        self.kd_args = dict(args or {})
        self.loss_weight = loss_weight
        self.darkness_weight = darkness_weight
        self.lce_guidance = lce_guidance
        self.lce_fusion_mode = lce_fusion_mode
        self.teacher_input_size = teacher_input_size
        self.lce_stem = find_lce_stem(student)

        if self.lce_stem is not None and lce_guidance:
            if lce_fusion_mode not in COND_CHANNELS:
                raise ValueError(f"Unknown distill.lce_fusion_mode '{lce_fusion_mode}', expected one of {list(COND_CHANNELS)}")
            if method == "diffkd":
                self.kd_args.setdefault("cond_channels", COND_CHANNELS[lce_fusion_mode])

        self.teacher_hooks = FeatureHooks(teacher, [layer["teacher"] for layer in layers], detach=True)
        self.student_hooks = FeatureHooks(student, [layer["student"] for layer in layers])
        channels_t = [l.get("teacher_channels") or _out_channels(m) for l, m in zip(layers, self.teacher_hooks.modules)]
        channels_s = [l.get("student_channels") or _out_channels(m) for l, m in zip(layers, self.student_hooks.modules)]
        self.layer_weights = [layer.get("weight", 1.0) for layer in layers]
        self.kd_modules = nn.ModuleList(
            build_kd_module(method, s, t, **self.kd_args) for s, t in zip(channels_s, channels_t)
        ).to(device or next(student.parameters()).device)

        for layer, s, t in zip(layers, channels_s, channels_t):
            LOGGER.info(f"  ✓ KD pair teacher '{layer['teacher']}' ({t} ch) → student '{layer['student']}' ({s} ch)")

    def register_hooks(self):
        self.teacher_hooks.register()
        self.student_hooks.register()

    def remove_hooks(self):
        self.teacher_hooks.remove()
        self.student_hooks.remove()

    def loss(self, batch):
        """Weighted KD loss of ``batch``; call it after the student forward pass on ``batch``."""
        images = batch["img"]
        enhanced = self._teacher_forward(images)
        feats_s, feats_t = self.student_hooks.pop(), self.teacher_hooks.pop()
        if feats_s is None or feats_t is None:
            return torch.zeros((), device=images.device, requires_grad=True)

        cond, darkness = self._light_condition(enhanced)
        targets = (xywh2xyxy(batch["bboxes"]), batch["batch_idx"]) if self.method == "fgd" else None
        loss = self._feature_loss(feats_s, feats_t, darkness=darkness, targets=targets, cond=cond) * self.loss_weight
        if self.method == "fgd":
            # FGD losses are per-image means (as in mmdet); Ultralytics sums the detection loss over the batch,
            # so scale alike to keep the paper's loss balance
            loss = loss * images.shape[0]
        return loss

    @torch.no_grad()
    def _teacher_forward(self, images):
        if self.teacher_input_size:
            size = (self.teacher_input_size, self.teacher_input_size)
            images = F.interpolate(images, size=size, mode="bilinear", align_corners=False, antialias=True)
        out = self.teacher(images)
        if isinstance(out, (tuple, list)):
            return out[0]
        if isinstance(out, dict):
            return next(iter(out.values()))
        return out

    def _light_condition(self, enhanced):
        """``(cond, darkness)`` from the student LCE: ``cond`` conditions DiffKD, ``darkness`` weights the KD loss."""
        stem = self.lce_stem
        if stem is None or stem.lce.illumination is None:
            return None, None
        l_low = stem.lce.illumination.detach()
        if not self.lce_guidance:
            return None, (1.0 - l_low) if self.darkness_weight else None
        with torch.no_grad():
            l_enh = stem.estimate(enhanced)
        cond, delta = fuse_light_conditions(l_low, l_enh, mode=self.lce_fusion_mode)
        return cond, delta if self.darkness_weight else None

    def _feature_loss(self, feats_s, feats_t, darkness=None, targets=None, cond=None):
        """``darkness``: optional (B, 1, H, W) map, darker regions get a larger KD weight.
        ``targets``: optional ``(boxes, batch_idx)`` GT, normalized ``xyxy`` (used by FGD).
        ``cond``: optional (B, C_cond, H, W) light condition (used by DiffKD)."""
        total = 0.0
        for i, (kd, s, t) in enumerate(zip(self.kd_modules, feats_s, feats_t)):
            if s.shape[2:] != t.shape[2:]:
                # antialias avoids aliasing when the teacher map is downsampled (e.g. 4x for P5)
                t = F.interpolate(t, size=s.shape[2:], mode="bilinear", align_corners=False, antialias=True)
            weight = None
            if darkness is not None:
                weight = F.adaptive_avg_pool2d(darkness.float(), s.shape[2:])
                weight = weight / (weight.mean() + 1e-6)  # mean weight 1 keeps the KD loss scale

            # fp32 outside AMP: the KD convs (FGD GcBlock / attention masks, adapters) are unbounded by BN and
            # their weights can grow large enough that fp16 activations overflow → inf → NaN every step
            with torch.autocast(device_type=s.device.type, enabled=False):
                _, _, kd_loss, aux_loss = kd(s.float(), t.float(), weight=weight, targets=targets, cond=cond)

            loss = self.layer_weights[i] * kd_loss
            if aux_loss is not None:
                loss = loss + aux_loss
            if not torch.isfinite(loss):
                LOGGER.warning(f"KD loss of '{self.layers[i]['student']}' is not finite, set to 0")
                loss = torch.zeros_like(loss)
            total = total + loss
        return total

    def transfer_state(self):
        """What tools/visualize_features.py needs to rebuild the trained KD modules."""
        return {
            "kd_modules": {k: v.detach().cpu() for k, v in self.kd_modules.state_dict().items()},
            "method": self.method,
            "kd_args": self.kd_args,
            "layers": self.layers,
            "teacher_input_size": self.teacher_input_size,
        }
