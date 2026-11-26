"""Model kinds: a registry from the `kind` named in a config's `[models] kinds` to its class.

A new architecture is one module here with a Model subclass, one entry in KINDS and one TOML config (its settings in a
table of its own). Entries are "module:Class" strings so that importing the registry does not import torch.
"""

import importlib

from rogue_authorship.models.base import Model

KINDS = {
    "probes": "rogue_authorship.models.probes:Probe",
    "tfidf": "rogue_authorship.models.tfidf:Tfidf",
    "hf_classifier": "rogue_authorship.models.hf_classifier:HFClassifier",
    "setfit": "rogue_authorship.models.setfit:SetFit",
    "char_cnn": "rogue_authorship.models.char_cnn:CharCNN",
}
SERVING_KIND = "hf_classifier"  # what runs without a recorded serving kind (all releases so far) serve


def get(kind: str) -> type[Model]:
    """The Model subclass registered as `kind`."""
    if kind not in KINDS:
        raise ValueError(f"unknown model kind {kind!r}; known: {', '.join(KINDS)}")
    module, name = KINDS[kind].split(":")
    cls = getattr(importlib.import_module(module), name)
    assert issubclass(cls, Model) and cls.kind == kind, f"{KINDS[kind]} is not the Model of kind {kind}"
    return cls


def instances(config: dict, kinds: list[str]) -> list[Model]:
    """One Model per (unit, name) of each kind, in the order of `kinds`."""
    return [get(kind)(config, unit, name) for kind in kinds for unit, name in get(kind).names(config)]


__all__ = ["KINDS", "SERVING_KIND", "Model", "get", "instances"]
