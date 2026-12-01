"""Helper modules for the Machine Learning course assignment (HK1 2026-2027).

Sub-modules are imported lazily by the notebooks, e.g.
``from modules import config, utils, data, eda, evaluate, tabular``.
Heavy dependencies (torch, timm, transformers) are only imported inside the
functions that need them, so the tabular notebook runs on a CPU-only machine.
"""
