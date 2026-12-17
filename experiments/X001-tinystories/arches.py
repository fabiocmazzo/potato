"""The language-model arms of the X experiments, by name. Old checkpoints carry no name: they are X001's."""
import sys
from pathlib import Path


def build(arch="b-lm", **kw):
    if arch == "b-lm":
        from model import PotatoBLM
        return PotatoBLM(**kw)
    if arch == "b-lm-bias":
        sys.path.insert(0, str(Path(__file__).parents[1] / "X002-slot-attention-bias"))
        from biased import PotatoBLMBias
        return PotatoBLMBias(**kw)
    if arch == "b-lm-bias-only":
        sys.path.insert(0, str(Path(__file__).parents[1] / "X002-slot-attention-bias"))
        from biased import PotatoBLMBias
        return PotatoBLMBias(content=False, center=True, scale_init=[0.1, -0.1, 0.1, -0.1], **kw)
    raise ValueError(arch)


def modes(model):
    return getattr(model, "modes", ("on", "off", "other"))


def extras(model):
    """What to log about how much the memory is let in."""
    out = {"gates": model.gates()}
    if hasattr(model, "scales"):
        out["bias_scales"] = model.scales()
    return out
