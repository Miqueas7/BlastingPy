"""Underground heading round by gas pressure: pressures, damage radius and contour spacing.

Method of Hustrulid & Johnson (2008), "Drift round design based on gas pressure", NIOSH (HJ). Units are SI: lengths
in m, hole and charge diameters in mm, densities in kg/m3, detonation velocity in km/s, pressures and strengths in MPa.

* :func:`explosion_pressure` and :func:`detonation_pressure`: Pe = rho D^2 / 8 and Pd = rho D^2 / 4 (eqs. 1, 3).
* :func:`wall_pressure`: pressure on the borehole wall of a decoupled charge, ideal gas (eq. 8) or with the co-volume
  correction (eq. 10, relation of Hustrulid 2007; outside its range it gives NaN and a warning).
* :func:`damage_radius_methods`: damage radius Rd by Ash's K_B, by energy and by pressure (eqs. 17, 19, 20), side by
  side; they are different methods, nothing here picks one.
* :func:`contour_spacing`: contour hole spacing (eq. 27) and its maximum (eq. 28), with a crushing warning.
* :func:`section`, :func:`layout` and :func:`coverage`: the drift section, the face layout by zones (relief, cut,
  stoping, buffer, contour, lifters) and the damage-circle coverage of the section. Design decisions, not formulas.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pandas as pd

from ._blastingpy_core import _heading as _hd

DAMAGE_RADIUS_METHODS = ("ash", "energy", "pressure")
ZONES = ("relief", "cut", "stoping", "buffer", "contour", "lifter")

__all__ = ["DAMAGE_RADIUS_METHODS", "explosion_pressure", "detonation_pressure", "wall_pressure",
           "damage_radius_methods", "contour_spacing", "ZONES", "section", "layout", "coverage"]


def _error(name: str, detail: str) -> ValueError:
    return ValueError(f"Domain error [BlastingPy]: parameter '{name}' {detail}")


def _number(v) -> bool:
    """A finite real number (a bool is not one)."""
    return isinstance(v, (int, float, np.number)) and not isinstance(v, (bool, np.bool_)) and math.isfinite(v)


def _need_numbers(**values) -> None:
    for name, v in values.items():
        if not _number(v):
            raise _error(name, f"must be a finite number. Received: {v!r}")


def explosion_pressure(*, density_kg_m3: float, vod_km_s: float) -> float:
    """Explosion pressure Pe = rho D^2 / 8 in MPa (HJ p. 7, eq. 3); density in kg/m3, VOD in km/s."""
    return _hd.explosion_pressure_mpa(density_kg_m3, vod_km_s)


def detonation_pressure(*, density_kg_m3: float, vod_km_s: float) -> float:
    """Detonation pressure Pd = rho D^2 / 4 in MPa (HJ p. 7, eq. 1); density in kg/m3, VOD in km/s."""
    return _hd.detonation_pressure_mpa(density_kg_m3, vod_km_s)


def wall_pressure(*, hole_diameter_mm: float, charge_diameter_mm: float, density_kg_m3: float,
                  explosion_pressure_mpa: float | None = None, vod_km_s: float | None = None,
                  co_volume: bool = True) -> dict:
    """Pressure on the borehole wall of a charge of ``charge_diameter_mm`` in a hole of ``hole_diameter_mm``.

    Give exactly one of ``explosion_pressure_mpa`` or ``vod_km_s`` (then Pe comes from eq. 3). ``wall_pressure_mpa`` is
    the co-volume value (HJ eq. 10) when ``co_volume`` is True, else the ideal-gas value (eq. 8). The co-volume relation
    (Hustrulid 2007) is out of range for dense explosives (above about 1300 kg/m3): the co-volume value is then NaN and
    a ``UserWarning`` says so. Returns ``wall_pressure_mpa``, ``ideal_wall_pressure_mpa``, the specific volumes
    ``v_e``, ``v_h`` and co-volumes ``alpha_e``, ``alpha_h`` (cm3/g), ``method_id``, ``verification`` and ``source``.
    """
    if (explosion_pressure_mpa is None) == (vod_km_s is None):
        raise _error("explosion_pressure_mpa", "and 'vod_km_s': give exactly one of them")
    pe = explosion_pressure_mpa if vod_km_s is None else _hd.explosion_pressure_mpa(density_kg_m3, vod_km_s)
    w = _hd.wall_pressure(pe, density_kg_m3, hole_diameter_mm, charge_diameter_mm)
    pw = w.pw_mpa if co_volume else w.pw_ideal_mpa
    if co_volume and math.isnan(pw):
        warnings.warn("the co-volume relation (Hustrulid 2007) is outside its range for this density "
                      f"({density_kg_m3:g} kg/m3); wall_pressure_mpa is NaN. co_volume=False gives the ideal-gas value "
                      f"({w.pw_ideal_mpa:.0f} MPa)", UserWarning, stacklevel=2)
    return {"wall_pressure_mpa": pw, "ideal_wall_pressure_mpa": w.pw_ideal_mpa, "v_e": w.v_e, "v_h": w.v_h,
            "alpha_e": w.alpha_e, "alpha_h": w.alpha_h, "method_id": w.info.method_id,
            "verification": w.info.verification.name, "source": w.info.source}


def _row(result) -> dict:
    """A table row: the core result, or NaN and a note (a str) saying what is missing."""
    if isinstance(result, str):
        return {"rd_m": math.nan, "rd_over_rh": math.nan, "method_id": None, "verification": None, "source": None,
                "note": result}
    return {"rd_m": result.rd_m, "rd_over_rh": result.rd_over_rh, "method_id": result.info.method_id,
            "verification": result.info.verification.name, "source": result.info.source, "note": ""}


def damage_radius_methods(*, hole_diameter_mm: float, rock_density_kg_m3: float, k_b: float | None = None,
                          explosive_density_kg_m3: float | None = None, weight_strength_anfo: float | None = None,
                          anfo_density_kg_m3: float = 820.0, explosive_pressure_mpa: float | None = None,
                          anfo_pressure_mpa: float | None = None) -> pd.DataFrame:
    """Damage radius Rd (m) by each method in :data:`DAMAGE_RADIUS_METHODS`, one row each (index ``method``).

    ``ash`` (HJ eq. 17) needs ``k_b``; ``energy`` (eq. 19) needs ``explosive_density_kg_m3`` and
    ``weight_strength_anfo`` (``anfo_density_kg_m3`` defaults to 820); ``pressure`` (eq. 20, the one the source
    recommends) needs ``explosive_pressure_mpa`` and ``anfo_pressure_mpa``. A method whose input is missing has NaN
    numbers and a ``note`` saying which. Densities are in kg/m3 (rock 1000 to 6000, e.g. 2650, not 2.65).

    Columns: ``rd_m``, ``rd_over_rh``, ``method_id``, ``verification``, ``source`` and ``note``.
    """
    def missing(**needs):
        absent = [k for k, v in needs.items() if v is None]
        return f"needs {', '.join(absent)}" if absent else None

    _hd._require_hole_diameter(hole_diameter_mm)  # la tabla valida lo común aunque falte el dato de un método
    _hd._require_rock_density(rock_density_kg_m3)
    rows = {
        "ash": missing(k_b=k_b) or _hd.rd_ash(hole_diameter_mm, k_b),
        "energy": missing(explosive_density_kg_m3=explosive_density_kg_m3, weight_strength_anfo=weight_strength_anfo)
        or _hd.rd_energy(hole_diameter_mm, explosive_density_kg_m3, weight_strength_anfo, rock_density_kg_m3,
                         anfo_density_kg_m3),
        "pressure": missing(explosive_pressure_mpa=explosive_pressure_mpa, anfo_pressure_mpa=anfo_pressure_mpa)
        or _hd.rd_pressure(hole_diameter_mm, explosive_pressure_mpa, anfo_pressure_mpa, rock_density_kg_m3),
    }
    return pd.DataFrame([_row(rows[m]) for m in DAMAGE_RADIUS_METHODS],
                        index=pd.Index(DAMAGE_RADIUS_METHODS, name="method"))


def contour_spacing(*, hole_diameter_mm: float, tensile_strength_mpa: float, wall_pressure_mpa: float | None = None,
                    ucs_mpa: float | None = None) -> dict:
    """Contour hole spacing (HJ p. 14): ``spacing_m`` = 2 rh (Pw + st) / st (eq. 27) from ``wall_pressure_mpa``, and
    ``max_spacing_m`` (eq. 28, Pw = sc) from ``ucs_mpa``. A value whose input is missing is NaN; give at least one.

    With both given and Pw above the UCS, a ``UserWarning`` says the rock crushes around the hole.
    """
    if wall_pressure_mpa is None and ucs_mpa is None:
        raise _error("wall_pressure_mpa", "and 'ucs_mpa': give at least one of them")
    spacing = math.nan if wall_pressure_mpa is None else _hd.contour_spacing_m(
        hole_diameter_mm, wall_pressure_mpa, tensile_strength_mpa)
    smax = math.nan if ucs_mpa is None else _hd.contour_spacing_max_m(hole_diameter_mm, ucs_mpa, tensile_strength_mpa)
    if wall_pressure_mpa is not None and ucs_mpa is not None and wall_pressure_mpa > ucs_mpa:
        warnings.warn(f"crushing around the hole: wall pressure {wall_pressure_mpa:.0f} MPa exceeds the UCS "
                      f"{ucs_mpa:g} MPa; change the explosive, the hole or the charge diameter (HJ p. 10)",
                      UserWarning, stacklevel=2)
    return {"spacing_m": spacing, "max_spacing_m": smax}


def _xy(name: str, values) -> list:
    try:
        a = np.asarray(values, dtype=float)
    except (TypeError, ValueError):
        raise _error(name, "must be an (N, 2) array of numbers") from None
    if a.ndim != 2 or a.shape[1] != 2:
        raise _error(name, f"must be an (N, 2) array of numbers. Received shape: {a.shape}")
    if not np.isfinite(a).all():
        raise _error(name, "must have finite coordinates (no NaN or inf)")
    return a.tolist()


def section(width_m: float, height_m: float, *, crown_radius_m: float | None = None, shape: str = "arched",
            resolution_m: float = 0.05) -> np.ndarray:
    """Drift section as an (n, 2) array in m: floor on y = 0, axis on x = 0, counter-clockwise, open (no repeated point).

    ``shape="arched"``: two quarter circles of ``crown_radius_m`` (default width / 2, a semicircle) joined by a
    straight stretch; ``"rectangular"`` ignores the crown radius. ``resolution_m`` is the arc chord step.
    """
    if shape not in ("arched", "rectangular"):
        raise _error("shape", f"must be one of ['arched', 'rectangular']. Received: {shape!r}")
    _need_numbers(width_m=width_m, height_m=height_m, resolution_m=resolution_m)
    if crown_radius_m is not None:
        _need_numbers(crown_radius_m=crown_radius_m)
    r = width_m / 2 if crown_radius_m is None else crown_radius_m
    return np.array(_hd.section(width_m, height_m, r, shape == "arched", resolution_m), dtype=float)


_CUT_KEYS = ("center", "relief_diameter_mm", "squares_m")


def layout(outline, *, hole_diameter_mm: float, buffer_rd_m: float, buffer_spacing_m: float, lifter_rd_m: float,
           lifter_spacing_m: float, stoping_rd_m: float, contour_spacing_m: float | None = None,
           cut: dict | None = None, fill_cap: int = 100) -> pd.DataFrame:
    """Face layout inside ``outline`` (an (n, 2) polygon in m, any orientation, open or closed; its lowest side must
    be horizontal: the floor), one row per hole.

    ``cut`` is ``{"center": (x, y), "relief_diameter_mm": d, "squares_m": [a0, a1, ...]}`` (squares of growing side,
    each turned 45 degrees from the last); an unknown or missing key raises ValueError. Without a cut the face has no
    free surface to break to and a warning says so. Columns: ``hole_id``, ``zone`` (one of :data:`ZONES`), ``square``
    (-1 outside the cut), ``x_m``, ``y_m``, ``rd_m`` (damage radius), ``diameter_mm`` (the relief diameter on the relief
    hole, else ``hole_diameter_mm``), ``charged`` and ``fill`` (a stoping hole added to close a gap). ``attrs``:
    ``area_m2``, ``coverage``, ``uncovered_m2``, ``outline``, ``cut_center`` (the section centroid without a cut),
    ``cut_square`` (corners of the last cut square, only with a cut) and ``warnings`` (a tuple; each is also a
    ``UserWarning``). Warns when the coverage is below 1, with the uncovered area in m2.
    """
    pts = _xy("outline", outline)
    _need_numbers(hole_diameter_mm=hole_diameter_mm, buffer_rd_m=buffer_rd_m, buffer_spacing_m=buffer_spacing_m,
                  lifter_rd_m=lifter_rd_m, lifter_spacing_m=lifter_spacing_m, stoping_rd_m=stoping_rd_m)
    if contour_spacing_m is not None:  # NaN es el «sin dato» de C++: aquí no puede colarse
        _need_numbers(contour_spacing_m=contour_spacing_m)
    if not isinstance(fill_cap, (int, np.integer)) or isinstance(fill_cap, (bool, np.bool_)):
        raise _error("fill_cap", f"must be an integer. Received: {fill_cap!r}")
    _hd._require_hole_diameter(hole_diameter_mm)
    center, relief_d, squares = None, 0.0, []
    if cut is not None:
        if not isinstance(cut, dict):
            raise _error("cut", f"must be a dict with keys {list(_CUT_KEYS)}")
        bad = sorted(set(cut) - set(_CUT_KEYS)) + [f"{k} (missing)" for k in _CUT_KEYS if k not in cut]
        if bad:
            raise _error("cut", f"has unknown or missing keys: {bad}. Expected keys: {list(_CUT_KEYS)}")
        try:
            center = tuple(float(v) for v in cut["center"])
            relief_d, squares = float(cut["relief_diameter_mm"]), [float(v) for v in cut["squares_m"]]
        except (TypeError, ValueError):
            raise _error("cut", "values must be numbers: center (x, y), relief_diameter_mm, squares_m list") from None
        if len(center) != 2:
            raise _error("cut", "center must be (x, y)")
        if not all(map(math.isfinite, (*center, relief_d, *squares))):
            raise _error("cut", "values must be finite numbers")
    lay = _hd.layout(pts, buffer_rd_m, buffer_spacing_m, lifter_rd_m, lifter_spacing_m, stoping_rd_m,
                     contour_spacing_m, center, relief_d, squares, fill_cap)
    names = {h: z for z, h in zip(ZONES, ("Relief", "Cut", "Stoping", "Buffer", "Contour", "Lifter"))}
    rows = [{"hole_id": h.id, "zone": names[h.zone.name], "square": h.square, "x_m": h.x, "y_m": h.y, "rd_m": h.rd_m,
             "diameter_mm": relief_d if h.zone.name == "Relief" else hole_diameter_mm, "charged": h.charged,
             "fill": h.fill} for h in lay.holes]
    df = pd.DataFrame(rows)
    notes = []
    if cut is None:
        notes.append("no cut: the face has no free surface to break to; give cut={'center': ..., "
                     "'relief_diameter_mm': ..., 'squares_m': [...]}")
    if lay.contour_over_ids:
        notes.append(f"contour holes {list(lay.contour_over_ids)} are farther from a neighbour than "
                     f"contour_spacing_m = {contour_spacing_m:g} m")
    if lay.fill_cap_hit:
        notes.append(f"fill_cap = {fill_cap} reached with {lay.uncovered_m2:.3f} m2 of the section still uncovered")
    if lay.coverage < 1:
        notes.append(f"coverage {lay.coverage:.4f}: {lay.uncovered_m2:.3f} m2 of the section is not covered by any "
                     "damage circle")
    for n in notes:
        warnings.warn(n, UserWarning, stacklevel=2)
    poly = np.array(pts, dtype=float)
    df.attrs.update(area_m2=lay.area_m2, coverage=lay.coverage, uncovered_m2=lay.uncovered_m2, outline=poly,
                    cut_center=np.array(center if cut is not None else _centroid(poly)), warnings=tuple(notes))
    if cut is not None:
        df.attrs["cut_square"] = np.array(lay.cut_square, dtype=float)
    return df


def _centroid(p: np.ndarray) -> tuple[float, float]:
    q = p - p[0]
    x, y, x2, y2 = q[:, 0], q[:, 1], np.roll(q[:, 0], -1), np.roll(q[:, 1], -1)
    c = x * y2 - x2 * y
    a = c.sum()
    return (p[0, 0] + ((x + x2) * c).sum() / (3 * a), p[0, 1] + ((y + y2) * c).sum() / (3 * a))


def coverage(holes: pd.DataFrame, outline=None, *, resolution_m: float = 0.02) -> dict:
    """Share of the section inside a damage circle (``x_m``, ``y_m``, ``rd_m``; circles with rd = 0 do not count).

    ``outline`` defaults to ``holes.attrs["outline"]`` (a ValueError if neither exists). The last cut square of a
    :func:`layout` result (``attrs["cut_square"]``) counts as covered: the cut breaks toward the relief hole. Returns
    ``fraction``, ``uncovered_m2`` and ``uncovered`` (an (n, 2) array of the uncovered grid points).
    """
    if outline is None:
        outline = holes.attrs.get("outline")
        if outline is None:
            raise _error("outline", "is required: give it or use the DataFrame returned by layout()")
    missing = [c for c in ("x_m", "y_m", "rd_m") if c not in holes.columns]
    if missing:
        raise _error("holes", f"must have the columns x_m, y_m, rd_m. Missing: {missing}")
    circles = list(zip(holes["x_m"].astype(float), holes["y_m"].astype(float), holes["rd_m"].astype(float)))
    square = holes.attrs.get("cut_square")
    frac, unc_m2, unc = _hd.coverage(_xy("outline", outline), circles, resolution_m,
                                     [] if square is None else _xy("cut_square", square))
    return {"fraction": frac, "uncovered_m2": unc_m2, "uncovered": np.array(unc, dtype=float).reshape(-1, 2)}
