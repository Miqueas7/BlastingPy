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
    import pandas as pd
    if "diameter_mm" in holes.columns:
        d = pd.to_numeric(holes["diameter_mm"], errors="coerce").to_numpy(dtype=float)
        if not (np.isfinite(d) & (d > 0)).all():
            raise _error("diameter_mm", "must be finite and > 0 in every hole of the DataFrame")
        return d
    if diameter_mm is not None and _number(diameter_mm) and diameter_mm > 0:
        return np.full(len(holes), float(diameter_mm))
    raise _error("diameter_mm", "is required when holes has no 'diameter_mm' column (finite and > 0)")


def require_finite_xy(holes) -> None:
    """A ValueError if any hole has a NaN or infinite ``x_m`` / ``y_m`` (ezdxf would write ``nan`` into the file)."""
    import pandas as pd
    xy = holes[["x_m", "y_m"]].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    bad = ~np.isfinite(xy).all(axis=1)
    if bad.any():
        raise _error("holes", f"has {int(bad.sum())} hole(s) without finite x_m / y_m (first hole_id: "
                     f"{holes['hole_id'].to_numpy()[bad][0]!r})")


def finish(doc, msp, path) -> None:
    """Create the layer table entries and save. Sorted so the same input gives the same layers and entities in the
    same order (ezdxf still stamps a new date and GUIDs on each file)."""
    for name in sorted({e.dxf.layer for e in msp}):
        if name not in doc.layers:
            doc.layers.add(name)
    doc.saveas(path)
