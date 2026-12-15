"""heading: presiones, radio de daño y espaciamiento del contorno (Hustrulid y Johnson, 2008)."""

import math
import warnings

import pytest

from blastingpy import heading


def _wall(**kw):
    args = dict(hole_diameter_mm=54, charge_diameter_mm=30, density_kg_m3=820, explosion_pressure_mpa=1560)
    return heading.wall_pressure(**{**args, **kw})


def test_pressures_from_vod():
    assert heading.explosion_pressure(density_kg_m3=820, vod_km_s=3.9) == pytest.approx(1559.025, rel=1e-12)
    assert heading.detonation_pressure(density_kg_m3=820, vod_km_s=3.9) == pytest.approx(2 * 1559.025, rel=1e-12)


def test_wall_pressure_example():
    w = _wall()
    assert w["ideal_wall_pressure_mpa"] == pytest.approx(482, rel=0.005)
    assert w["alpha_h"] == pytest.approx(0.17, rel=0.01)
    assert w["wall_pressure_mpa"] > 0
    assert w["method_id"] == "HJ2008-wall-pressure"
    assert w["verification"] == "PrimaryLaterAuthors"
    assert "Hustrulid" in w["source"]
    assert _wall(co_volume=False)["wall_pressure_mpa"] == w["ideal_wall_pressure_mpa"]


def test_wall_pressure_from_vod():
    w = _wall(explosion_pressure_mpa=None, vod_km_s=3.9)
    assert w["ideal_wall_pressure_mpa"] == pytest.approx(482, rel=0.005)


def test_wall_pressure_needs_one_pressure():
    with pytest.raises(ValueError, match="explosion_pressure_mpa"):
        _wall(explosion_pressure_mpa=None)
    with pytest.raises(ValueError, match="explosion_pressure_mpa"):
        _wall(vod_km_s=3.9)


def test_wall_pressure_out_of_covolume_range_warns_and_gives_nan():
    with pytest.warns(UserWarning, match="co_volume=False"):
        w = _wall(density_kg_m3=1500, hole_diameter_mm=38, charge_diameter_mm=38)
    assert math.isnan(w["wall_pressure_mpa"])
    assert w["ideal_wall_pressure_mpa"] > 0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ideal = _wall(density_kg_m3=1500, hole_diameter_mm=38, charge_diameter_mm=38, co_volume=False)
    assert ideal["wall_pressure_mpa"] == ideal["ideal_wall_pressure_mpa"]


def test_damage_radius_methods_table():
    t = heading.damage_radius_methods(hole_diameter_mm=38, rock_density_kg_m3=2650, k_b=25,
                                      explosive_density_kg_m3=1150, weight_strength_anfo=0.88,
                                      explosive_pressure_mpa=3150, anfo_pressure_mpa=1550)
    assert list(t.index) == list(heading.DAMAGE_RADIUS_METHODS)
    assert t.loc["energy", "rd_m"] == pytest.approx(0.53, rel=0.01)
    assert t.loc["pressure", "rd_m"] == pytest.approx(0.68, rel=0.01)
    assert t.loc["ash", "rd_m"] == pytest.approx(0.475, rel=1e-12)
    assert t.loc["pressure", "rd_over_rh"] == pytest.approx(35.6, rel=0.005)
    assert t.loc["ash", "verification"] == "Primary"


def test_damage_radius_missing_input_leaves_note():
    t = heading.damage_radius_methods(hole_diameter_mm=38, rock_density_kg_m3=2650)
    assert math.isnan(t.loc["ash", "rd_m"])
    assert "k_b" in t.loc["ash", "note"]
    assert math.isnan(t.loc["energy", "rd_m"]) and "weight_strength_anfo" in t.loc["energy", "note"]
    assert math.isnan(t.loc["pressure", "rd_m"]) and "explosive_pressure_mpa" in t.loc["pressure", "note"]


def test_damage_radius_rejects_grams_per_cc():
    with pytest.raises(ValueError, match="kg/m3"):
        heading.damage_radius_methods(hole_diameter_mm=38, rock_density_kg_m3=2.65, k_b=25)


def test_contour_spacing_and_max():
    c = heading.contour_spacing(hole_diameter_mm=54, tensile_strength_mpa=10, wall_pressure_mpa=100, ucs_mpa=200)
    assert c["spacing_m"] == pytest.approx(0.054 * 110 / 10)
    assert c["max_spacing_m"] == pytest.approx(0.054 * 210 / 10)
    assert math.isnan(heading.contour_spacing(hole_diameter_mm=54, tensile_strength_mpa=10, ucs_mpa=200)["spacing_m"])


def test_contour_crushing_warns():
    pw = heading.wall_pressure(hole_diameter_mm=54, charge_diameter_mm=30, density_kg_m3=820,
                               explosion_pressure_mpa=1560)["wall_pressure_mpa"]
    with pytest.warns(UserWarning, match="crushing"):
        heading.contour_spacing(hole_diameter_mm=54, tensile_strength_mpa=10, wall_pressure_mpa=pw, ucs_mpa=200)


def test_damage_radius_validates_common_inputs_names_them():
    with pytest.raises(ValueError, match="rock_density_kg_m3"):
        heading.damage_radius_methods(hole_diameter_mm=38, rock_density_kg_m3=2.65)
    with pytest.raises(ValueError, match="hole_diameter_mm"):
        heading.damage_radius_methods(hole_diameter_mm=0, rock_density_kg_m3=2650)


def test_contour_spacing_rejects_nan_wall_pressure():
    with pytest.raises(ValueError, match="wall_pressure_mpa"):
        heading.contour_spacing(hole_diameter_mm=54, tensile_strength_mpa=10, wall_pressure_mpa=float("nan"))


def test_contour_needs_a_pressure():
    with pytest.raises(ValueError, match="wall_pressure_mpa"):
        heading.contour_spacing(hole_diameter_mm=54, tensile_strength_mpa=10)


def test_public_names():
    assert set(heading.__all__) == {"DAMAGE_RADIUS_METHODS", "explosion_pressure", "detonation_pressure",
                                    "wall_pressure", "damage_radius_methods", "contour_spacing"}
