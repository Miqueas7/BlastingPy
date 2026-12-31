"""Underground heading round by gas pressure: pressures, damage radius and contour spacing.

Method of Hustrulid & Johnson (2008), "Drift round design based on gas pressure", NIOSH (HJ). Units are SI: lengths
in m, hole and charge diameters in mm, densities in kg/m3, detonation velocity in km/s, pressures and strengths in MPa.

* :func:`explosion_pressure` and :func:`detonation_pressure`: Pe = rho D^2 / 8 and Pd = rho D^2 / 4 (eqs. 1, 3).
  Every formula result carries ``method_id``, ``verification`` and ``source`` (page and equation of HJ).
* :func:`wall_pressure`: pressure on the borehole wall of a decoupled charge, ideal gas (eq. 8) or with the co-volume
  correction (eq. 10, relation of Hustrulid 2007; outside its range it gives NaN and a warning).
* :func:`damage_radius_methods`: damage radius Rd by Ash's K_B, by energy and by pressure (eqs. 17, 19, 20), side by
  side; they are different methods, nothing here picks one.
* :func:`contour_spacing`: contour hole spacing (eq. 27) and its maximum (eq. 28), with a crushing warning.
* :func:`section`, :func:`layout` and :func:`coverage`: the drift section, the face layout by zones (relief, cut,
  stoping, buffer, contour, lifters) and the damage-circle coverage of the section. Design decisions, not formulas.
* :func:`sequence` and :func:`charge`: delay times by ring from the cut outward, and the charge per zone with its wall
  pressure. Also design decisions: the times and charges are the user's, the functions only distribute and add them.
* :func:`to_dxf`: the face as a DXF (section, holes by zone, tie-in by delay, damage circles).
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pandas as pd

from . import _dxf, flyrock
from ._blastingpy_core import _heading as _hd

DAMAGE_RADIUS_METHODS = ("ash", "energy", "pressure")
ZONES = ("relief", "cut", "stoping", "buffer", "contour", "lifter")

__all__ = ["DAMAGE_RADIUS_METHODS", "explosion_pressure", "detonation_pressure", "wall_pressure",
           "damage_radius_methods", "contour_spacing", "ZONES", "section", "layout", "coverage", "sequence", "charge", "to_dxf"]


def _error(name: str, detail: str) -> ValueError:
    return ValueError(f"Domain error [BlastingPy]: parameter '{name}' {detail}")


def _number(v) -> bool:
    """A finite real number (a bool is not one)."""
    return isinstance(v, (int, float, np.number)) and not isinstance(v, (bool, np.bool_)) and math.isfinite(v)


def _need_numbers(*, optional: bool = False, **values) -> None:
    """Every value a finite real number; with ``optional``, None ("not given") is skipped."""
    for name, v in values.items():
        if not (optional and v is None) and not _number(v):
            raise _error(name, f"must be a finite number. Received: {v!r}")


def _with_info(values: dict, info) -> dict:
    return {**values, "method_id": info.method_id, "verification": info.verification.name, "source": info.source}


def explosion_pressure(*, density_kg_m3: float, vod_km_s: float) -> dict:
    """Explosion pressure Pe = rho D^2 / 8 (HJ p. 7, eq. 3); density in kg/m3, VOD in km/s.

    Returns ``pressure_mpa``, ``method_id``, ``verification`` and ``source``.
    """
    _need_numbers(density_kg_m3=density_kg_m3, vod_km_s=vod_km_s)
    return _with_info({"pressure_mpa": _hd.explosion_pressure_mpa(density_kg_m3, vod_km_s)},
                      _hd.explosion_pressure_info())


def detonation_pressure(*, density_kg_m3: float, vod_km_s: float) -> dict:
    """Detonation pressure Pd = rho D^2 / 4 (HJ p. 7, eq. 1); density in kg/m3, VOD in km/s.

    Returns ``pressure_mpa``, ``method_id``, ``verification`` and ``source``.
    """
    _need_numbers(density_kg_m3=density_kg_m3, vod_km_s=vod_km_s)
    return _with_info({"pressure_mpa": _hd.detonation_pressure_mpa(density_kg_m3, vod_km_s)},
                      _hd.detonation_pressure_info())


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
    _need_numbers(hole_diameter_mm=hole_diameter_mm, charge_diameter_mm=charge_diameter_mm, density_kg_m3=density_kg_m3)
    _need_numbers(optional=True, explosion_pressure_mpa=explosion_pressure_mpa, vod_km_s=vod_km_s)
    pe = explosion_pressure_mpa if vod_km_s is None else _hd.explosion_pressure_mpa(density_kg_m3, vod_km_s)
    w = _hd.wall_pressure(pe, density_kg_m3, hole_diameter_mm, charge_diameter_mm)
    pw = w.pw_mpa if co_volume else w.pw_ideal_mpa
    if co_volume and math.isnan(pw):
        warnings.warn("the co-volume relation (Hustrulid 2007) is outside its range for this density "
                      f"({density_kg_m3:g} kg/m3); wall_pressure_mpa is NaN. co_volume=False gives the ideal-gas value "
                      f"({w.pw_ideal_mpa:.0f} MPa)", UserWarning, stacklevel=2)
    return _with_info({"wall_pressure_mpa": pw, "ideal_wall_pressure_mpa": w.pw_ideal_mpa, "v_e": w.v_e, "v_h": w.v_h,
                       "alpha_e": w.alpha_e, "alpha_h": w.alpha_h}, w.info)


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

    _need_numbers(hole_diameter_mm=hole_diameter_mm, rock_density_kg_m3=rock_density_kg_m3,
                  anfo_density_kg_m3=anfo_density_kg_m3)
    _need_numbers(optional=True, k_b=k_b, explosive_density_kg_m3=explosive_density_kg_m3,
                  weight_strength_anfo=weight_strength_anfo, explosive_pressure_mpa=explosive_pressure_mpa,
                  anfo_pressure_mpa=anfo_pressure_mpa)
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

    With both given and Pw above the UCS, a ``UserWarning`` says the rock crushes around the hole. Also returns
    ``method_id``, ``verification`` and ``source``.
    """
    if wall_pressure_mpa is None and ucs_mpa is None:
        raise _error("wall_pressure_mpa", "and 'ucs_mpa': give at least one of them")
    _need_numbers(hole_diameter_mm=hole_diameter_mm, tensile_strength_mpa=tensile_strength_mpa)
    _need_numbers(optional=True, wall_pressure_mpa=wall_pressure_mpa, ucs_mpa=ucs_mpa)
    spacing = math.nan if wall_pressure_mpa is None else _hd.contour_spacing_m(
        hole_diameter_mm, wall_pressure_mpa, tensile_strength_mpa)
    smax = math.nan if ucs_mpa is None else _hd.contour_spacing_max_m(hole_diameter_mm, ucs_mpa, tensile_strength_mpa)
    if wall_pressure_mpa is not None and ucs_mpa is not None and wall_pressure_mpa > ucs_mpa:
        warnings.warn(f"crushing around the hole: wall pressure {wall_pressure_mpa:.0f} MPa exceeds the UCS "
                      f"{ucs_mpa:g} MPa; change the explosive, the hole or the charge diameter (HJ p. 10)",
                      UserWarning, stacklevel=2)
    return _with_info({"spacing_m": spacing, "max_spacing_m": smax}, _hd.contour_spacing_info())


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
            resolution_m: float = 0.05, rise_m: float | None = None) -> np.ndarray:
    """Drift section as an (n, 2) array in m: floor on y = 0, axis on x = 0, counter-clockwise, open (no repeated point).

    ``shape="arched"``: two quarter circles of ``crown_radius_m`` (default width / 2, a semicircle) joined by a
    straight stretch; ``"rectangular"`` ignores the crown radius. ``"segmental"``: walls of ``height_m - rise_m`` and
    one circular arc through their tops and the crown at ``height_m``, of radius (width^2 / 4 + rise^2) / (2 rise);
    ``rise_m`` is required there (0 < rise_m <= width / 2, rise_m < height_m) and refused for the other shapes, and
    ``crown_radius_m`` is refused for it. ``resolution_m`` is the arc chord step.
    """
    if shape not in ("arched", "rectangular", "segmental"):
        raise _error("shape", f"must be one of ['arched', 'rectangular', 'segmental']. Received: {shape!r}")
    _need_numbers(width_m=width_m, height_m=height_m, resolution_m=resolution_m)
    if shape == "segmental":
        if crown_radius_m is not None:
            raise _error("crown_radius_m", "is not used by shape='segmental': give rise_m")
        if rise_m is None:
            raise _error("rise_m", "is required for shape='segmental'")
        _need_numbers(rise_m=rise_m)
    elif rise_m is not None:
        raise _error("rise_m", f"is only for shape='segmental'. Received shape: {shape!r}")
    if crown_radius_m is not None:
        _need_numbers(crown_radius_m=crown_radius_m)
    r = width_m / 2 if crown_radius_m is None else crown_radius_m
    return np.array(_hd.section(width_m, height_m, r, shape, resolution_m, math.nan if rise_m is None else rise_m),
                    dtype=float)


_CUT_KEYS = ("center", "relief_diameter_mm", "squares_m")


def layout(outline, *, hole_diameter_mm: float, buffer_rd_m: float, buffer_spacing_m: float, lifter_rd_m: float,
           lifter_spacing_m: float, stoping_rd_m: float, contour_spacing_m: float | None = None,
           cut: dict | None = None, fill_cap: int = 100, stoping: str = "grid") -> pd.DataFrame:
    """Face layout inside ``outline`` (an (n, 2) polygon in m, any orientation, open or closed; its lowest side must
    be horizontal: the floor), one row per hole.

    ``cut`` is ``{"center": (x, y), "relief_diameter_mm": d, "squares_m": [a0, a1, ...]}`` (squares of growing side,
    each turned 45 degrees from the last); an unknown or missing key raises ValueError. Without a cut the face has no
    free surface to break to and a warning says so. Columns: ``hole_id``, ``zone`` (one of :data:`ZONES`), ``square``
    (-1 outside the cut), ``x_m``, ``y_m``, ``rd_m`` (damage radius), ``diameter_mm`` (the relief diameter on the relief
    hole, else ``hole_diameter_mm``), ``charged`` and ``fill`` (a stoping hole added to close a gap). ``attrs``:
    ``area_m2``, ``coverage``, ``uncovered_m2``, ``outline``, ``cut_center`` (the section centroid without a cut),
    ``cut_square`` (corners of the last cut square, only with a cut) and ``warnings`` (a tuple; each is also a
    ``UserWarning``). ``stoping`` places the stoping holes on a triangular ``"grid"`` from the cut centre (default)
    or in ``"rows"`` parallel to the buffer curve, each about sqrt(3) * ``stoping_rd_m`` along the row and
    1.5 * ``stoping_rd_m`` apart; fill holes close what either leaves uncovered. Warns when the coverage is below 1,
    with the uncovered area in m2, and when the two closest holes (relief included) are nearer than 2
    ``hole_diameter_mm``, naming them; nothing is moved or deleted.
    """
    pts = _xy("outline", outline)
    _need_numbers(hole_diameter_mm=hole_diameter_mm, buffer_rd_m=buffer_rd_m, buffer_spacing_m=buffer_spacing_m,
                  lifter_rd_m=lifter_rd_m, lifter_spacing_m=lifter_spacing_m, stoping_rd_m=stoping_rd_m)
    if contour_spacing_m is not None:  # NaN es el «sin dato» de C++: aquí no puede colarse
        _need_numbers(contour_spacing_m=contour_spacing_m)
    if not isinstance(fill_cap, (int, np.integer)) or isinstance(fill_cap, (bool, np.bool_)):
        raise _error("fill_cap", f"must be an integer. Received: {fill_cap!r}")
    if stoping not in ("grid", "rows"):
        raise _error("stoping", f"must be 'grid' or 'rows'. Received: {stoping!r}")
    _hd._require_hole_diameter(hole_diameter_mm)
    center, relief_d, squares = None, 0.0, []
    if cut is not None:
        if not isinstance(cut, dict):
            raise _error("cut", f"must be a dict with keys {list(_CUT_KEYS)}")
        bad = sorted(set(cut) - set(_CUT_KEYS)) + [f"{k} (missing)" for k in _CUT_KEYS if k not in cut]
        if bad:
            raise _error("cut", f"has unknown or missing keys: {bad}. Expected keys: {list(_CUT_KEYS)}")
        try:
            raw = [*cut["center"], cut["relief_diameter_mm"], *cut["squares_m"]]
            if not all(_number(v) for v in raw):  # a bool or NaN is not a number here
                raise TypeError
            center = tuple(float(v) for v in cut["center"])
            relief_d, squares = float(cut["relief_diameter_mm"]), [float(v) for v in cut["squares_m"]]
        except (TypeError, ValueError):
            raise _error("cut", "values must be numbers: center (x, y), relief_diameter_mm, squares_m list") from None
        if len(center) != 2:
            raise _error("cut", "center must be (x, y)")
        if not all(map(math.isfinite, (*center, relief_d, *squares))):
            raise _error("cut", "values must be finite numbers")
    lay = _hd.layout(pts, buffer_rd_m, buffer_spacing_m, lifter_rd_m, lifter_spacing_m, stoping_rd_m,
                     contour_spacing_m, center, relief_d, squares, fill_cap, stoping == "rows")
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
    limit = 2 * hole_diameter_mm / 1000
    dist, a, b = _closest_pair(df[["x_m", "y_m"]].to_numpy(dtype=float), limit)
    if dist < limit:
        a, b = sorted((a, b))
        notes.append(f"holes {df['hole_id'].iat[a]} ({df['zone'].iat[a]}) and {df['hole_id'].iat[b]} "
                     f"({df['zone'].iat[b]}) are {dist:.3f} m apart, closer than 2 hole diameters ({limit:g} m): "
                     "move the cut or change its squares")
    for n in notes:
        warnings.warn(n, UserWarning, stacklevel=2)
    poly = np.array(pts, dtype=float)
    df.attrs.update(area_m2=lay.area_m2, coverage=lay.coverage, uncovered_m2=lay.uncovered_m2, outline=poly,
                    cut_center=np.array(center if cut is not None else _centroid(poly)), warnings=tuple(notes))
    if cut is not None:
        df.attrs["cut_square"] = np.array(lay.cut_square, dtype=float)
    return df


def _closest_pair(xy: np.ndarray, limit: float) -> tuple[float, int, int]:
    """The closest pair of points (distance, i, j) if it is nearer than ``limit``, else (inf, -1, -1). Sorted by x,
    the k-th neighbour is compared while some pair is still within ``limit`` in x: no n x n matrix."""
    order = np.argsort(xy[:, 0], kind="stable")
    p = xy[order]
    best = (math.inf, -1, -1)
    for k in range(1, len(p)):
        near = p[k:, 0] - p[:-k, 0] < limit
        if not near.any():
            break
        d = np.where(near, np.hypot(*(p[k:] - p[:-k]).T), np.inf)
        i = int(d.argmin())
        if d[i] < best[0]:
            best = (float(d[i]), int(order[i]), int(order[i + k]))
    return best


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
    _need_numbers(resolution_m=resolution_m)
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


_ORDER = ("cut", "stoping", "buffer", "contour", "lifter")


def _need_frame(holes: pd.DataFrame, *cols: str) -> None:
    missing = [c for c in cols if c not in holes.columns]
    if missing:
        raise _error("holes", f"must be the DataFrame returned by layout(); missing columns: {missing}")


def _times(zone: str, raw) -> list:
    vals = [raw.item() if isinstance(raw, np.ndarray) else raw] if np.ndim(raw) == 0 else list(raw)  # 0-d array: one time
    if not vals or not all(_number(v) and v >= 0 for v in vals):
        raise _error("delays_s", f"['{zone}'] must be a time or a non-empty list of times, finite and >= 0 s. "
                                 f"Received: {raw!r}")
    return [float(v) for v in vals]


def sequence(holes: pd.DataFrame, *, delays_s: dict) -> pd.DataFrame:
    """Delay times by ring, from the cut outward. Returns a copy of ``holes`` plus ``ring``, ``delay_s`` and
    ``firing_time_s`` (equal to ``delay_s``).

    ``delays_s[zone]`` is a list of times in s (a single number counts as a list of one); every zone with charged holes
    must be there. Cut: one time per square (``ring`` = ``square``). Other zones: with k times, the holes sorted by
    distance to ``attrs["cut_center"]`` (ties by ``hole_id``) are split into k rings of near-equal size, the nearest
    first. Relief holes get ``ring`` = -1 and NaN times. A ``UserWarning`` (also in ``attrs["warnings"]``) names a pair
    of zones whose first times do not follow cut, stoping, buffer, contour, lifter.
    """
    _need_frame(holes, "hole_id", "zone", "square", "x_m", "y_m", "charged")
    if not isinstance(delays_s, dict):
        raise _error("delays_s", "must be a dict {zone: [times in s]}")
    bad = sorted(set(delays_s) - set(_ORDER))
    if bad:
        raise _error("delays_s", f"has unknown zones: {bad}. Zones: {list(_ORDER)}")
    out = holes.copy()
    out.attrs = dict(holes.attrs)
    out["ring"], out["delay_s"] = -1, np.nan
    if "cut_center" not in holes.attrs:
        raise _error("holes", "must be the DataFrame returned by layout(): attrs['cut_center'] is missing")
    center = np.asarray(holes.attrs["cut_center"], dtype=float)
    first = {}
    for zone in _ORDER:
        sel = (out["zone"] == zone) & out["charged"]
        if not sel.any():
            continue
        if zone not in delays_s:
            raise _error("delays_s", f"must have the zone '{zone}' (it has charged holes)")
        times = _times(zone, delays_s[zone])
        idx = out.index[sel]
        if zone == "cut":
            squares = int(out.loc[idx, "square"].max()) + 1
            if len(times) != squares:
                raise _error("delays_s", f"['cut'] must have one time per cut square ({squares}). Received: {len(times)}")
            rings = out.loc[idx, "square"].to_numpy()
        else:
            z = out.loc[idx]
            # rounded so mirror-symmetric holes tie exactly and the tie falls to hole_id
            dist = np.round(np.hypot(z["x_m"].to_numpy() - center[0], z["y_m"].to_numpy() - center[1]), 9)
            rank = np.empty(len(z), dtype=int)
            rank[np.lexsort((z["hole_id"].to_numpy(), dist))] = np.arange(len(z))
            rings = rank * len(times) // len(z)
        out.loc[idx, "ring"] = rings
        out.loc[idx, "delay_s"] = np.asarray(times)[rings]
        first[zone] = min(times)
    out["firing_time_s"] = out["delay_s"]
    present = [z for z in _ORDER if z in first]
    notes = [f"delay order: the first time of '{a}' ({first[a]:g} s) is after the one of '{b}' ({first[b]:g} s); "
             f"expected {' <= '.join(present)}" for a, b in zip(present, present[1:]) if first[a] > first[b]]
    for n in notes:
        warnings.warn(n, UserWarning, stacklevel=2)
    out.attrs["warnings"] = tuple(holes.attrs.get("warnings", ())) + tuple(notes)
    return out


_CHARGE_KEYS = ("charge_length_m", "charge_diameter_mm", "explosive_density_kg_m3", "explosion_pressure_mpa",
                "vod_km_s")


def charge(holes: pd.DataFrame, *, hole_length_m: float, advance_m: float, charges: dict,
           rock_ucs_mpa: float | None = None) -> pd.DataFrame:
    """Charge per hole by zone. Returns a copy of ``holes`` plus ``charge_length_m``, ``charge_diameter_mm``,
    ``linear_charge_kg_m`` (:func:`blastingpy.flyrock.linear_charge`), ``charge_kg`` and ``wall_pressure_mpa``.

    ``charges[zone]`` is ``{"charge_length_m", "charge_diameter_mm", "explosive_density_kg_m3"}`` plus, optionally,
    ``"explosion_pressure_mpa"`` or ``"vod_km_s"``; every zone with charged holes must be there. The charge cannot be
    longer than ``hole_length_m`` nor wider than the hole. Relief holes carry 0. ``wall_pressure_mpa`` (co-volume,
    :func:`wall_pressure`) is NaN in a zone with neither pressure nor VOD. With ``rock_ucs_mpa``, a ``UserWarning`` (also
    in ``attrs["warnings"]``) lists the contour holes whose wall pressure exceeds it, and another names the zones it
    could not check (NaN wall pressure). ``advance_m`` cannot exceed ``hole_length_m``. ``attrs`` gains
    ``charge_by_zone_kg``, ``total_charge_kg``, ``powder_factor_kg_m3`` (total / (``area_m2`` x ``advance_m``)) and,
    only when ``delay_s`` exists (after :func:`sequence`), ``max_charge_per_delay_kg`` (holes with the same time fire
    together); on a frame without ``delay_s`` that key is absent.
    """
    _need_frame(holes, "hole_id", "zone", "diameter_mm", "charged")
    _need_numbers(hole_length_m=hole_length_m, advance_m=advance_m)
    if hole_length_m <= 0 or advance_m <= 0:
        raise _error("hole_length_m", f"and 'advance_m' must be > 0. Received: {hole_length_m!r}, {advance_m!r}")
    if advance_m > hole_length_m:
        raise _error("advance_m", f"must not exceed hole_length_m ({hole_length_m:g} m). Received: {advance_m!r}")
    _need_numbers(optional=True, rock_ucs_mpa=rock_ucs_mpa)
    if rock_ucs_mpa is not None and rock_ucs_mpa <= 0:
        raise _error("rock_ucs_mpa", f"must be > 0 MPa. Received: {rock_ucs_mpa!r}")
    if not isinstance(charges, dict):
        raise _error("charges", "must be a dict {zone: {charge_length_m, charge_diameter_mm, explosive_density_kg_m3}}")
    if "area_m2" not in holes.attrs:
        raise _error("holes", "must be the DataFrame returned by layout(): attrs['area_m2'] is missing")
    unknown = sorted(set(charges) - set(_ORDER))
    if unknown:
        raise _error("charges", f"has unknown zones: {unknown}. Zones: {list(_ORDER)}")
    out = holes.copy()
    out.attrs = dict(holes.attrs)
    notes = []
    for col in ("charge_length_m", "charge_diameter_mm", "linear_charge_kg_m", "charge_kg"):
        out[col] = 0.0
    out["wall_pressure_mpa"] = np.nan
    for zone in _ORDER:
        sel = (out["zone"] == zone) & out["charged"]
        if not sel.any():
            continue
        c = charges.get(zone)
        if not isinstance(c, dict):
            raise _error("charges", f"must have the zone '{zone}' (it has charged holes) as a dict")
        extra = sorted(set(c) - set(_CHARGE_KEYS))
        miss = [k for k in _CHARGE_KEYS[:3] if k not in c]
        if extra or miss:
            raise _error("charges", f"['{zone}'] has unknown keys {extra} or lacks {miss}. Keys: {list(_CHARGE_KEYS)}")
        _need_numbers(**{f"charges['{zone}']['{k}']": v for k, v in c.items()})
        if not 0 < c["charge_length_m"] <= hole_length_m:
            raise _error("charge_length_m", f"of zone '{zone}' must be > 0 and <= hole_length_m ({hole_length_m:g}). "
                                            f"Received: {c['charge_length_m']!r}")
        diam = out.loc[sel, "diameter_mm"]
        if not 0 < c["charge_diameter_mm"] <= diam.min():
            raise _error("charge_diameter_mm", f"of zone '{zone}' must be > 0 and <= the hole diameter "
                                               f"({diam.min():g} mm). Received: {c['charge_diameter_mm']!r}")
        lin = flyrock.linear_charge(c["charge_diameter_mm"], c["explosive_density_kg_m3"])
        out.loc[sel, ["charge_length_m", "charge_diameter_mm", "linear_charge_kg_m"]] = [
            c["charge_length_m"], c["charge_diameter_mm"], lin]
        out.loc[sel, "charge_kg"] = lin * c["charge_length_m"]
        if "explosion_pressure_mpa" in c or "vod_km_s" in c:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")  # one warning per zone below, not one per hole diameter
                for d in diam.unique():  # one value per hole diameter in the zone
                    pw = wall_pressure(hole_diameter_mm=d, charge_diameter_mm=c["charge_diameter_mm"],
                                       density_kg_m3=c["explosive_density_kg_m3"],
                                       explosion_pressure_mpa=c.get("explosion_pressure_mpa"),
                                       vod_km_s=c.get("vod_km_s"))["wall_pressure_mpa"]
                    out.loc[sel & (out["diameter_mm"] == d), "wall_pressure_mpa"] = pw
            if out.loc[sel, "wall_pressure_mpa"].isna().any():
                notes.append(f"zone '{zone}': the co-volume relation (Hustrulid 2007) is outside its range for "
                             f"{c['explosive_density_kg_m3']:g} kg/m3; wall_pressure_mpa is NaN")
    if rock_ucs_mpa is not None:
        contour = out[(out["zone"] == "contour") & out["charged"]]
        over = contour[contour["wall_pressure_mpa"] > rock_ucs_mpa]
        if len(over):
            notes.append(f"crushing around contour holes {over['hole_id'].tolist()}: wall pressure exceeds the UCS "
                         f"{rock_ucs_mpa:g} MPa (max {over['wall_pressure_mpa'].max():.0f} MPa)")
        unchecked = sorted(set(contour.loc[contour["wall_pressure_mpa"].isna(), "zone"]))
        if unchecked:
            notes.append(f"crushing not checked in zones {unchecked}: their wall_pressure_mpa is NaN (no "
                         "explosion_pressure_mpa or vod_km_s, or the co-volume relation out of range)")
    for n in notes:
        warnings.warn(n, UserWarning, stacklevel=2)
    by_zone = {z: float(v) for z, v in out.groupby("zone")["charge_kg"].sum().items()}
    total = float(out["charge_kg"].sum())
    out.attrs.update(charge_by_zone_kg=by_zone, total_charge_kg=total,
                     powder_factor_kg_m3=total / (holes.attrs["area_m2"] * advance_m),
                     warnings=tuple(holes.attrs.get("warnings", ())) + tuple(notes))
    if "delay_s" in out.columns:
        out.attrs["max_charge_per_delay_kg"] = float(out.groupby("delay_s")["charge_kg"].sum().max())
    return out


def to_dxf(holes: pd.DataFrame, path, *, outline=None, text_height_m: float = 0.1, damage_circles: bool = False,
           layer_names: dict | None = None) -> None:
    """Write the face to a DXF R2010 file, in the same coordinates as ``holes`` (m). Needs ``pip install
    blastingpy[dxf]``.

    Layers ``SECCION`` (``outline``, default ``holes.attrs["outline"]``, closed), one per zone (``ALIVIO``,
    ``ARRANQUE``, ``AYUDAS``, ``BUFFER``, ``CONTORNO``, ``ARRASTRES``) with a circle of ``diameter_mm`` per hole,
    ``TEXTO`` (``"id / t s"``, or only the id without a sequence), ``AMARRE`` (only with ``delay_s``: one open
    polyline per zone and delay with more than one hole, joining them by angle around ``attrs["cut_center"]``,
    counter-clockwise from the side opposite the group's mean direction from the center, so the chain opens away from the group; a ring opens at the floor) and ``DANO`` (with ``damage_circles``: a
    circle of radius ``rd_m`` per hole with rd > 0). ``layer_names`` renames them: keys ``section``, the names in
    :data:`ZONES`, ``text``, ``tie`` and ``damage``; an unknown key or an invalid DXF layer name raises ValueError.
    """
    from .io import _require_ezdxf
    ezdxf = _require_ezdxf()
    if not isinstance(holes, pd.DataFrame):
        raise _error("holes", "must be a pandas DataFrame")
    _need_frame(holes, "hole_id", "zone", "x_m", "y_m", "diameter_mm")
    if outline is None:
        outline = holes.attrs.get("outline")
        if outline is None:
            raise _error("outline", "is required: give it or use the DataFrame returned by layout()")
    if not _number(text_height_m) or text_height_m <= 0:
        raise _error("text_height_m", f"must be finite and > 0. Received: {text_height_m!r}")
    defaults = {"section": "SECCION", "relief": "ALIVIO", "cut": "ARRANQUE", "stoping": "AYUDAS", "buffer": "BUFFER",
                "contour": "CONTORNO", "lifter": "ARRASTRES", "text": "TEXTO", "tie": "AMARRE", "damage": "DANO"}
    names = _dxf.layer_names(defaults, layer_names)
    pts = _xy("outline", outline)
    unknown = sorted(set(holes["zone"]) - set(ZONES))
    if unknown:
        raise _error("holes", f"has unknown zones: {unknown}. Zones: {list(ZONES)}")
    seq = "delay_s" in holes.columns
    if seq and "cut_center" not in holes.attrs:
        raise _error("holes", "must be the DataFrame returned by layout(): attrs['cut_center'] is missing")
    diam = pd.to_numeric(holes["diameter_mm"], errors="coerce")
    if not (np.isfinite(diam) & (diam > 0)).all():
        raise _error("diameter_mm", "must be finite and > 0 in every hole of the DataFrame")
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()
    msp.add_lwpolyline(pts, close=True, dxfattribs={"layer": names["section"]})
    for _, h in holes.iterrows():
        x, y, r = float(h["x_m"]), float(h["y_m"]), float(h["diameter_mm"]) / 2000.0
        msp.add_circle((x, y), r, dxfattribs={"layer": names[h["zone"]]})
        label = f"{int(h['hole_id'])}"
        if seq and math.isfinite(h["delay_s"]):
            label += f" / {h['delay_s']:g} s"
        msp.add_text(label, height=text_height_m, dxfattribs={"layer": names["text"], "insert": (x + r, y)})
        if damage_circles and h.get("rd_m", 0.0) > 0:
            msp.add_circle((x, y), float(h["rd_m"]), dxfattribs={"layer": names["damage"]})
    if seq:
        c = np.asarray(holes.attrs["cut_center"], dtype=float)
        for _, g in holes[holes["delay_s"].notna()].groupby(["zone", "delay_s"]):
            if len(g) > 1:
                # counter-clockwise from the side opposite the group's mean direction, so the chain opens away from it
                # (lifters: from above); a ring around the center has no clear direction: it opens at the floor
                d = g[["x_m", "y_m"]].to_numpy() - c
                m = d.mean(axis=0)
                start = -np.pi / 2 if np.hypot(*m) < 0.5 * np.hypot(d[:, 0], d[:, 1]).mean() else np.arctan2(m[1], m[0]) + np.pi
                ang = (np.arctan2(d[:, 1], d[:, 0]) - start) % (2 * np.pi)
                ang = pd.Series(ang, index=g.index)
                g = g.iloc[np.lexsort((g["hole_id"].to_numpy(), np.round(ang.to_numpy(), 9)))]
                msp.add_lwpolyline(list(zip(g["x_m"], g["y_m"])), dxfattribs={"layer": names["tie"]})
    _dxf.finish(doc, msp, path)
