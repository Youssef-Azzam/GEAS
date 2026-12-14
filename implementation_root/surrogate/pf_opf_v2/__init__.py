"""PF/OPF surrogate v2 helpers.

Keep this package initializer lightweight. Compact Kaggle worker bundles only
ship the class-policy helper from this package, so importing a submodule must
not eagerly import training-only modules.
"""

__all__ = ["ExperimentConfig"]


def __getattr__(name: str):
    if name == "ExperimentConfig":
        from .config import ExperimentConfig

        return ExperimentConfig
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
