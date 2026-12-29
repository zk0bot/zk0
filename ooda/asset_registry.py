#!/usr/bin/env python3
"""Thin shim forwarding to the canonical plugin asset_registry.py (zero duplication)."""

from __future__ import annotations

import importlib.util
import pathlib
import runpy
import sys

_CANONICAL = (
    pathlib.Path(__file__).resolve().parent.parent
    / "plugins"
    / "zk0-operator"
    / "skills"
    / "zk0-certified-asset-and-privacy-gate"
    / "scripts"
    / "asset_registry.py"
)

_spec = importlib.util.spec_from_file_location("_zk0_canonical_asset_registry", _CANONICAL)
assert _spec is not None and _spec.loader is not None
_mod = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = _mod
_spec.loader.exec_module(_mod)

for _name in dir(_mod):
    if not _name.startswith("__"):
        globals()[_name] = getattr(_mod, _name)

if __name__ == "__main__":
    runpy.run_path(str(_CANONICAL), run_name="__main__")
