"""heading: presiones, radio de daño y espaciamiento del contorno (Hustrulid y Johnson, 2008)."""

import math
import warnings

import pandas as pd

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
                                    "wall_pressure", "damage_radius_methods", "contour_spacing", "ZONES", "section", "layout",
                                    "coverage"}


# --- sección, malla y cobertura -------------------------------------------------------------------------------------

import numpy as np  # noqa: E402

from blastingpy import io  # noqa: E402

PAPER = dict(hole_diameter_mm=45, buffer_rd_m=0.5, buffer_spacing_m=0.7, lifter_rd_m=0.7, lifter_spacing_m=1.0,
             stoping_rd_m=0.5)
CUT = {"center": (0.0, 1.4), "relief_diameter_mm": 102.0, "squares_m": [0.3, 0.55, 0.9, 1.4]}


def test_layout_paper_drift():
    out = heading.section(4.5, 4.0, crown_radius_m=2.25)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        h = heading.layout(out, cut=CUT, **PAPER)
    assert set(h["zone"]) == set(heading.ZONES)
    assert h.attrs["coverage"] >= 0.999
    assert h.attrs["cut_square"].shape == (4, 2)
    assert h.attrs["warnings"] == ()
    relief = h[h["zone"] == "relief"]
    assert (relief["diameter_mm"] == 102.0).all() and (h[h["zone"] != "relief"]["diameter_mm"] == 45).all()
    assert list(h["hole_id"]) == list(range(1, len(h) + 1))


def test_layout_small_stoping_rd_has_no_gap_in_last_square():
    out = heading.section(4.5, 4.0, crown_radius_m=2.25)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        h = heading.layout(out, cut=CUT, **{**PAPER, "stoping_rd_m": 0.3})
    assert h.attrs["coverage"] >= 0.999
    assert heading.coverage(h)["fraction"] == pytest.approx(h.attrs["coverage"])
    h.attrs.pop("cut_square")
    assert heading.coverage(h)["fraction"] < h.attrs["coverage"]


def test_layout_cut_keys():
    out = heading.section(4.5, 4.0)
    with pytest.raises(ValueError, match="centre"):
        heading.layout(out, cut={"centre": (0, 1.4), "relief_diameter_mm": 102, "squares_m": [0.3]}, **PAPER)
    with pytest.raises(ValueError, match="squares_m"):
        heading.layout(out, cut={"center": (0, 1.4), "relief_diameter_mm": 102}, **PAPER)


def test_layout_without_cut_warns():
    out = heading.section(4.5, 4.0)
    with pytest.warns(UserWarning, match="no free surface"):
        h = heading.layout(out, **PAPER)
    assert "cut_square" not in h.attrs
    assert any("no cut" in w for w in h.attrs["warnings"])
    p = np.vstack([out, out[:1]])  # centroide de área por la fórmula del cordón, calculado aparte
    cr = p[:-1, 0] * p[1:, 1] - p[1:, 0] * p[:-1, 1]
    cy = ((p[:-1, 1] + p[1:, 1]) * cr).sum() / (3 * cr.sum())
    assert h.attrs["cut_center"] == pytest.approx((0.0, cy), abs=1e-6)
    with pytest.warns(UserWarning):
        g = heading.layout(out, cut=CUT, **{**PAPER, "stoping_rd_m": 2.0}, fill_cap=0)
    assert tuple(g.attrs["cut_center"]) == CUT["center"]


@pytest.mark.parametrize("call", [
    lambda o: heading.section("4.5", 4.0),
    lambda o: heading.section(True, 4.0),
    lambda o: heading.section(4.5, float("inf")),
    lambda o: heading.section(4.5, 4.0, resolution_m=float("nan")),
    lambda o: heading.layout(o, **{**PAPER, "contour_spacing_m": float("nan")}),
    lambda o: heading.layout(o, **{**PAPER, "buffer_rd_m": "0.5"}),
    lambda o: heading.layout(o, fill_cap="100", **PAPER),
    lambda o: heading.layout(o, fill_cap=True, **PAPER),
    lambda o: heading.layout(np.array([[0, 0], [1, 0], [1, np.nan], [0, 1]]), **PAPER),
])
def test_layout_and_section_validate_numbers(call):
    with pytest.raises(ValueError, match=r"Domain error \[BlastingPy\]"):
        call(heading.section(4.5, 4.0))


def test_layout_warns_when_not_covered():
    out = heading.section(4.5, 4.0, crown_radius_m=2.25)
    with pytest.warns(UserWarning) as rec:
        h = heading.layout(out, cut=CUT, fill_cap=0, **{**PAPER, "stoping_rd_m": 2.0})
    assert any("not covered" in str(w.message) for w in rec) and any("fill_cap" in str(w.message) for w in rec)
    assert h.attrs["coverage"] < 1 and h.attrs["uncovered_m2"] > 0


def test_coverage_of_hand_pattern():
    square = [(0, 0), (2, 0), (2, 2), (0, 2)]
    h = pd.DataFrame({"x_m": [0.5, 1.5, 1.0], "y_m": [0.5, 0.5, 1.5], "rd_m": [0.5] * 3})
    c = heading.coverage(h, square)
    assert c["fraction"] == pytest.approx(3 * math.pi * 0.25 / 4, rel=0.05)
    assert c["uncovered_m2"] == pytest.approx(4 - 3 * math.pi * 0.25, rel=0.05)
    assert c["uncovered"].shape[1] == 2


def test_coverage_needs_outline():
    h = pd.DataFrame({"x_m": [0.5], "y_m": [0.5], "rd_m": [0.5]})
    with pytest.raises(ValueError, match="outline"):
        heading.coverage(h)


def test_section_shapes():
    assert heading.section(4.0, 3.0, shape="rectangular").tolist() == [[-2, 0], [2, 0], [2, 3], [-2, 3]]
    with pytest.raises(ValueError, match="shape"):
        heading.section(4.0, 3.0, shape="round")


def test_read_dxf_outline_without_crest(tmp_path):
    ezdxf = pytest.importorskip("ezdxf")
    doc = ezdxf.new("R2010")
    doc.layers.add("SECCION")
    doc.modelspace().add_lwpolyline([(-2, 0), (2, 0), (2, 3), (-2, 3)], close=True, dxfattribs={"layer": "SECCION"})
    f = tmp_path / "seccion.dxf"
    doc.saveas(f)
    outline, crest = io.read_dxf_outline(f, outline_layer="SECCION")
    assert crest is None
    np.testing.assert_allclose(outline, [[-2, 0], [2, 0], [2, 3], [-2, 3]])
