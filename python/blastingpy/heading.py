"""Underground heading round by gas pressure: pressures, damage radius and contour spacing.

Method of Hustrulid & Johnson (2008), "Drift round design based on gas pressure", NIOSH (HJ). Units are SI: lengths
in m, hole and charge diameters in mm, densities in kg/m3, detonation velocity in km/s, pressures and strengths in MPa.

* :func:`explosion_pressure` and :func:`detonation_pressure`: Pe = rho D^2 / 8 and Pd = rho D^2 / 4 (eqs. 1, 3).
* :func:`wall_pressure`: pressure on the borehole wall of a decoupled charge, ideal gas (eq. 8) or with the co-volume
  correction (eq. 10, relation of Hustrulid 2007; outside its range it gives NaN and a warning).
* :func:`damage_radius_methods`: damage radius Rd by Ash's K_B, by energy and by pressure (eqs. 17, 19, 20), side by
  side; they are different methods, nothing here picks one.
* :func:`contour_spacing`: contour hole spacing (eq. 27) and its maximum (eq. 28), with a crushing warning.
"""

from __future__ import annotations

import math
import warnings

import pandas as pd

from ._blastingpy_core import _heading as _hd

DAMAGE_RADIUS_METHODS = ("ash", "energy", "pressure")

__all__ = ["DAMAGE_RADIUS_METHODS", "explosion_pressure", "detonation_pressure", "wall_pressure",
           "damage_radius_methods", "contour_spacing"]


def _error(name: str, detail: str) -> ValueError:
    return ValueError(f"Domain error [BlastingPy]: parameter '{name}' {detail}")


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

    rows = {
        "ash": missing(k_b=k_b) or _hd.rd_ash(hole_diameter_mm, k_b),
        "energy": missing(explosive_density_kg_m3=explosive_density_kg_m3, weight_strength_anfo=weight_strength_anfo)
        or _hd.rd_energy(hole_diameter_mm, explosive_density_kg_m3, weight_strength_anfo, rock_density_kg_m3,
                         anfo_density_kg_m3),
        "pressure": missing(explosive_pressure_mpa=explosive_pressure_mpa, anfo_pressure_mpa=anfo_pressure_mpa)
        or _hd.rd_pressure(hole_diameter_mm, explosive_pressure_mpa, anfo_pressure_mpa, rock_density_kg_m3),
    }
    # Con k_b faltante el rock_density no se valida en ash; se valida siempre aquí para que 2.65 falle con cualquier método.
    _hd.rd_pressure(hole_diameter_mm, 1.0, 1.0, rock_density_kg_m3)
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
