"""Parts shared by ``pattern.to_dxf`` and ``heading.to_dxf`` (private)."""

from __future__ import annotations

import math

import numpy as np


def _error(name: str, detail: str) -> ValueError:
    return ValueError(f"Domain error [BlastingPy]: parameter '{name}' {detail}")


def _number(v) -> bool:
    return isinstance(v, (int, float, np.number)) and not isinstance(v, (bool, np.bool_)) and math.isfinite(v)


def layer_names(defaults: dict, given: dict | None) -> dict:
    """``defaults`` updated with ``given``; an unknown key or an invalid DXF layer name raises ValueError."""
    from ezdxf.lldxf.validator import is_valid_layer_name
    names = dict(defaults)
    for key, value in (given or {}).items():
        if key not in names:
            raise _error("layer_names", f"has an unknown key {key!r}. Keys: {list(names)}")
        if not (isinstance(value, str) and value and is_valid_layer_name(value)):
            raise _error("layer_names", f"[{key!r}]: {value!r} is not a valid DXF layer name (no <>/\\\":;?*|=`)")
        names[key] = value
    return names


def diameters(holes, diameter_mm) -> np.ndarray:
    """Hole diameters in mm: the ``diameter_mm`` column, else the argument (an error if neither)."""
    if "diameter_mm" in holes.columns:
        return holes["diameter_mm"].to_numpy(dtype=float)
    if diameter_mm is not None and _number(diameter_mm) and diameter_mm > 0:
        return np.full(len(holes), float(diameter_mm))
    raise _error("diameter_mm", "is required when holes has no 'diameter_mm' column (finite and > 0)")


def finish(doc, msp, path) -> None:
    """Create the layer table entries and save. Sorted so the same input gives the same layers and entities in the
    same order (ezdxf still stamps a new date and GUIDs on each file)."""
    for name in sorted({e.dxf.layer for e in msp}):
        if name not in doc.layers:
            doc.layers.add(name)
    doc.saveas(path)
