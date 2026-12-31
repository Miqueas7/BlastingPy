"""heading: presiones, radio de daño y espaciamiento del contorno (Hustrulid y Johnson, 2008)."""

import math
import re
import warnings

import pandas as pd

import pytest

from blastingpy import heading


def _wall(**kw):
    args = dict(hole_diameter_mm=54, charge_diameter_mm=30, density_kg_m3=820, explosion_pressure_mpa=1560)
    return heading.wall_pressure(**{**args, **kw})


def test_pressures_from_vod():
    pe = heading.explosion_pressure(density_kg_m3=820, vod_km_s=3.9)
    pd_ = heading.detonation_pressure(density_kg_m3=820, vod_km_s=3.9)
    assert pe["pressure_mpa"] == pytest.approx(1559.025, rel=1e-12)
    assert pd_["pressure_mpa"] == pytest.approx(2 * 1559.025, rel=1e-12)
    assert pe == {"pressure_mpa": pe["pressure_mpa"], "method_id": "HJ2008-explosion-pressure",
                  "verification": "Primary", "source": "Hustrulid & Johnson (2008), NIOSH, PDF p. 7, eq. 3"}
    assert (pd_["method_id"], pd_["verification"]) == ("HJ2008-detonation-pressure", "Primary")
    assert pd_["source"].endswith("PDF p. 7, eq. 1")


def test_wall_pressure_example():
    w = _wall()
    assert w["ideal_wall_pressure_mpa"] == pytest.approx(482, rel=0.005)
    # alpha = 1.1*exp(-0.473/v) (HJ eq. 11, Hustrulid 2007 eqs. 55-57); HJ prints 0.17, 0.56 and 272 MPa: errata
    assert (w["alpha_h"], w["alpha_e"]) == (pytest.approx(0.976, rel=0.005), pytest.approx(0.746, rel=0.005))
    assert w["wall_pressure_mpa"] == pytest.approx(248.1, rel=0.002)
    assert w["method_id"] == "HJ2008-wall-pressure"
    assert w["verification"] == "Primary"
    assert "Hustrulid (2007)" in w["source"]
    assert _wall(co_volume=False)["wall_pressure_mpa"] == w["ideal_wall_pressure_mpa"]


def test_wall_pressure_from_vod():
    w = _wall(explosion_pressure_mpa=None, vod_km_s=3.9)
    assert w["ideal_wall_pressure_mpa"] == pytest.approx(482, rel=0.005)


def test_wall_pressure_needs_one_pressure():
    with pytest.raises(ValueError, match="explosion_pressure_mpa"):
        _wall(explosion_pressure_mpa=None)
    with pytest.raises(ValueError, match="explosion_pressure_mpa"):
        _wall(vod_km_s=3.9)


def test_wall_pressure_hustrulid_2007_kleen_cut_c():
    # Hustrulid (2007), PDF pp. 22-23: 920 kg/m3, 4.268 km/s, 28.7 mm charge in a 50.8 mm hole -> 321 MPa
    w = _wall(hole_diameter_mm=50.8, charge_diameter_mm=28.7, density_kg_m3=920, explosion_pressure_mpa=None,
              vod_km_s=4.268)
    assert w["wall_pressure_mpa"] == pytest.approx(321, rel=0.003)


def test_wall_pressure_of_dense_explosives_has_no_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        coupled = _wall(density_kg_m3=1500, hole_diameter_mm=38, charge_diameter_mm=38)
        emulsion = _wall(density_kg_m3=1200, hole_diameter_mm=45, charge_diameter_mm=22, explosion_pressure_mpa=None,
                         vod_km_s=4.5)
    assert coupled["wall_pressure_mpa"] == coupled["ideal_wall_pressure_mpa"] == 1560
    assert emulsion["wall_pressure_mpa"] == pytest.approx(252, rel=0.005)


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
    assert (c["method_id"], c["verification"]) == ("HJ2008-contour-spacing", "Primary")
    assert c["source"] == "Hustrulid & Johnson (2008), NIOSH, PDF p. 14, eq. 27-28"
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
                                    "coverage", "sequence", "charge", "to_dxf"}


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


def test_layout_stoping_rows_on_paper_section():
    out = heading.section(4.5, 4.5, shape="segmental", rise_m=0.5)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        grid = heading.layout(out, cut=CUT, **PAPER)
        rows = heading.layout(out, cut=CUT, stoping="rows", **PAPER)
    assert rows.attrs["coverage"] >= 0.999 and rows.attrs["warnings"] == ()
    assert rows["fill"].sum() < grid["fill"].sum()
    assert set(rows["zone"]) == set(heading.ZONES)
    same = ["buffer", "contour", "lifter", "cut", "relief"]  # solo cambian las ayudas
    pd.testing.assert_frame_equal(grid[grid["zone"].isin(same)][["zone", "x_m", "y_m"]].reset_index(drop=True),
                                  rows[rows["zone"].isin(same)][["zone", "x_m", "y_m"]].reset_index(drop=True))


@pytest.mark.parametrize("bad", ["row", "", None, 1])
def test_layout_stoping_must_be_grid_or_rows(bad):
    with pytest.raises(ValueError, match="parameter 'stoping'"):
        heading.layout(heading.section(4.5, 4.0), cut=CUT, stoping=bad, **PAPER)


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


def test_layout_warns_on_holes_closer_than_two_diameters():
    out = heading.section(2.4, 2.7)  # the cut at y = 1.2 lands one of its holes about 1 cm from a buffer hole
    with pytest.warns(UserWarning, match="closer than 2 hole diameters") as rec:
        h = heading.layout(out, cut={**CUT, "center": (0.0, 1.2)}, **PAPER)
    msg = next(str(w.message) for w in rec if "hole diameters" in str(w.message))
    assert msg in h.attrs["warnings"]
    xy = h[["x_m", "y_m"]].to_numpy()
    d = np.hypot(*(xy[:, None] - xy[None]).transpose(2, 0, 1))
    np.fill_diagonal(d, np.inf)
    a, b = sorted(np.unravel_index(d.argmin(), d.shape))
    assert d[a, b] < 0.09
    ids, zones = h["hole_id"].to_numpy(), h["zone"].to_numpy()
    assert f"holes {ids[a]} ({zones[a]}) and {ids[b]} ({zones[b]})" in msg and f"{d[a, b]:.3f} m" in msg
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # the 4.5 x 4.0 m semicircular test section keeps every pair apart
        heading.layout(heading.section(4.5, 4.0), cut=CUT, **PAPER)


def test_layout_rejects_outline_in_mm_and_too_fine_grid():
    with pytest.raises(ValueError, match=r"check units \(mm vs m\?\)"):
        heading.layout(heading.section(60.0, 3.5, shape="rectangular"), **PAPER)
    with pytest.raises(ValueError, match="stoping_rd_m' gives too fine a grid"):
        heading.layout(heading.section(4.5, 4.0, shape="rectangular"), **{**PAPER, "stoping_rd_m": 1e-4})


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


def test_section_segmental():
    a, h, f = 4.5, 4.5, 0.5
    r = (a * a / 4 + f * f) / (2 * f)
    out = heading.section(a, h, shape="segmental", rise_m=f, resolution_m=0.005)
    segment = r * r * math.acos((r - f) / r) - (r - f) * math.sqrt(2 * r * f - f * f)
    p = np.vstack([out, out[:1]])
    area = abs((p[:-1, 0] * p[1:, 1] - p[1:, 0] * p[:-1, 1]).sum()) / 2
    assert area == pytest.approx(a * (h - f) + segment, rel=1e-4)
    assert out[:, 1].max() == pytest.approx(h, abs=1e-12) and out[2].tolist() == [a / 2, h - f]
    np.testing.assert_allclose(heading.section(4.5, 4.0, shape="segmental", rise_m=2.25), heading.section(4.5, 4.0),
                               atol=1e-12)


@pytest.mark.parametrize("kw, name", [
    (dict(shape="segmental"), "rise_m"),
    (dict(shape="segmental", rise_m=0.0), "rise_m"),
    (dict(shape="segmental", rise_m=2.3), "rise_m"),
    (dict(shape="segmental", rise_m=4.5), "rise_m"),
    (dict(shape="segmental", rise_m=True), "rise_m"),
    (dict(shape="segmental", rise_m=0.5, crown_radius_m=2.0), "crown_radius_m"),
    (dict(shape="arched", rise_m=0.5), "rise_m"),
    (dict(shape="rectangular", rise_m=0.5), "rise_m"),
])
def test_section_segmental_validation(kw, name):
    with pytest.raises(ValueError, match=f"parameter '{name}'"):
        heading.section(4.5, 4.5, **kw)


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


# --- retardos por anillos y carga -----------------------------------------------------------------------------------

DELAYS = {"cut": [0.0, 0.025, 0.05, 0.075], "stoping": [0.1, 0.15, 0.2], "buffer": [0.25], "contour": 0.3,
          "lifter": [0.35]}
CHARGES = {z: {"charge_length_m": 2.0, "charge_diameter_mm": 32.0, "explosive_density_kg_m3": 1000.0}
           for z in ("cut", "stoping", "buffer", "lifter")}
CHARGES["contour"] = {"charge_length_m": 2.0, "charge_diameter_mm": 22.0, "explosive_density_kg_m3": 1000.0,
                      "vod_km_s": 4.0}


@pytest.fixture(scope="module")
def face():
    out = heading.section(4.5, 4.0, crown_radius_m=2.25)
    return heading.layout(out, cut=CUT, **PAPER)


def test_sequence_rings_split_evenly(face):
    h = heading.sequence(face, delays_s={**DELAYS, "stoping": [0.1, 0.15, 0.2]})
    s = h[h["zone"] == "stoping"].copy()
    sizes = s.groupby("ring").size()
    assert list(sizes.index) == [0, 1, 2] and sizes.max() - sizes.min() <= 1
    cx, cy = face.attrs["cut_center"]
    s["d"] = np.hypot(s["x_m"] - cx, s["y_m"] - cy)
    assert s.groupby("ring")["d"].mean().is_monotonic_increasing
    assert (s["firing_time_s"] == s["delay_s"]).all()
    assert set(s["delay_s"]) == {0.1, 0.15, 0.2}
    assert "ring" not in face.columns  # copia


def test_sequence_one_time_per_zone(face):
    h = heading.sequence(face, delays_s=DELAYS)
    assert (h[h["zone"] == "contour"]["delay_s"] == 0.3).all() and (h[h["zone"] == "contour"]["ring"] == 0).all()
    relief = h[h["zone"] == "relief"]
    assert (relief["ring"] == -1).all() and relief["delay_s"].isna().all() and relief["firing_time_s"].isna().all()
    cut = h[h["zone"] == "cut"]
    assert (cut["ring"] == cut["square"]).all()
    assert cut.groupby("square")["delay_s"].first().tolist() == DELAYS["cut"]
    assert h.attrs["cut_center"] is not None and h.attrs["coverage"] == face.attrs["coverage"]


def test_sequence_cut_needs_one_time_per_square(face):
    with pytest.raises(ValueError, match="cut"):
        heading.sequence(face, delays_s={**DELAYS, "cut": [0.0, 0.025, 0.05]})


def test_sequence_missing_zone_raises(face):
    with pytest.raises(ValueError, match="lifter"):
        heading.sequence(face, delays_s={k: v for k, v in DELAYS.items() if k != "lifter"})
    with pytest.raises(ValueError, match="stoping"):
        heading.sequence(face, delays_s={**DELAYS, "stoping": [0.1, -0.2]})


def test_sequence_takes_a_0d_array_as_one_time(face):
    one = heading.sequence(face, delays_s={**DELAYS, "lifter": np.array(4.5)})
    assert (one.loc[one["zone"] == "lifter", "delay_s"] == 4.5).all()
    with pytest.raises(ValueError, match="delays_s"):
        heading.sequence(face, delays_s={**DELAYS, "lifter": np.array(-1.0)})


def test_sequence_out_of_order_warns(face):
    with pytest.warns(UserWarning, match=r"lifter.*cut|cut.*lifter") as rec:
        h = heading.sequence(face, delays_s={**DELAYS, "lifter": [0.0], "cut": [0.1, 0.12, 0.14, 0.16]})
    assert len(rec) >= 1 and any("lifter" in w and "cut" in w for w in h.attrs["warnings"])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert heading.sequence(face, delays_s=DELAYS).attrs["warnings"] == ()


def _expected_kg(zone):
    c = CHARGES[zone]
    return heading_linear(c) * c["charge_length_m"]


def heading_linear(c):
    from blastingpy import flyrock
    return flyrock.linear_charge(c["charge_diameter_mm"], c["explosive_density_kg_m3"])


def test_charge_totals_and_powder_factor(face):
    h = heading.charge(face, hole_length_m=2.4, advance_m=2.2, charges=CHARGES)
    n = face[face["charged"]].groupby("zone").size()
    by_zone = {z: n[z] * _expected_kg(z) for z in n.index} | {"relief": 0.0}
    assert h.attrs["charge_by_zone_kg"] == pytest.approx(by_zone)
    total = sum(by_zone.values())
    assert h.attrs["total_charge_kg"] == pytest.approx(total)
    assert h.attrs["powder_factor_kg_m3"] == pytest.approx(total / (face.attrs["area_m2"] * 2.2))
    assert "max_charge_per_delay_kg" not in h.attrs
    relief = h[h["zone"] == "relief"]
    assert (relief["charge_kg"] == 0).all() and (relief["charge_length_m"] == 0).all()
    c = h[h["zone"] == "contour"]
    assert c["wall_pressure_mpa"].notna().all() and h[h["zone"] == "buffer"]["wall_pressure_mpa"].isna().all()
    from blastingpy import flyrock
    assert c["linear_charge_kg_m"].iloc[0] == pytest.approx(flyrock.linear_charge(22.0, 1000.0))
    assert "charge_kg" not in face.columns


def test_charge_contour_crushing_warns(face):
    with pytest.warns(UserWarning, match="crush") as rec:
        h = heading.charge(face, hole_length_m=2.4, advance_m=2.2, charges=CHARGES, rock_ucs_mpa=20.0)
    ids = face[face["zone"] == "contour"]["hole_id"].tolist()
    assert str(ids) in str(rec[0].message) and h.attrs["warnings"]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        heading.charge(face, hole_length_m=2.4, advance_m=2.2, charges=CHARGES, rock_ucs_mpa=1e5)


def test_charge_longer_than_hole_raises(face):
    with pytest.raises(ValueError, match="charge_length_m"):
        heading.charge(face, hole_length_m=1.5, advance_m=1.2, charges=CHARGES)
    wide = {**CHARGES, "buffer": {**CHARGES["buffer"], "charge_diameter_mm": 50.0}}
    with pytest.raises(ValueError, match="charge_diameter_mm"):
        heading.charge(face, hole_length_m=2.4, advance_m=2.2, charges=wide)
    with pytest.raises(ValueError, match="lifter"):
        heading.charge(face, hole_length_m=2.4, advance_m=2.2, charges={k: v for k, v in CHARGES.items() if k != "lifter"})


def test_max_charge_per_delay(face):
    h = heading.charge(heading.sequence(face, delays_s=DELAYS), hole_length_m=2.4, advance_m=2.2, charges=CHARGES)
    sums = [len(face[(face["zone"] == z) & face["charged"]]) * _expected_kg(z)
            for z in ("stoping", "buffer", "contour", "lifter")]
    sums += [len(face[(face["zone"] == "cut") & (face["square"] == i)]) * _expected_kg("cut") for i in range(4)]
    assert h.attrs["max_charge_per_delay_kg"] == pytest.approx(max(sums))
    assert h.attrs["total_charge_kg"] == pytest.approx(sum(
        len(face[(face["zone"] == z) & face["charged"]]) * _expected_kg(z) for z in CHARGES))


def test_charge_dense_emulsion_in_contour_warns_crushing(face):
    # 1200 kg/m3 at 4.5 km/s, 22 mm in the contour holes: about 250 MPa on the wall, above a UCS of 150 MPa
    dense = {**CHARGES, "contour": {**CHARGES["contour"], "explosive_density_kg_m3": 1200.0, "vod_km_s": 4.5}}
    with pytest.warns(UserWarning, match="crush") as rec:
        h = heading.charge(face, hole_length_m=2.4, advance_m=2.2, charges=dense, rock_ucs_mpa=150.0)
    assert len(rec) == 1 and not [w for w in h.attrs["warnings"] if "co-volume" in w]
    c = h[h["zone"] == "contour"]
    d = float(c["diameter_mm"].iloc[0])
    assert c["wall_pressure_mpa"].iloc[0] == pytest.approx(heading.wall_pressure(
        hole_diameter_mm=d, charge_diameter_mm=22.0, density_kg_m3=1200, vod_km_s=4.5)["wall_pressure_mpa"])
    assert c["wall_pressure_mpa"].min() > 150


def test_sequence_rings_exact_with_ties_by_hole_id():
    # mirror holes around a non-zero centre: the raw distances differ by ~1e-12, only the rounding makes them tie (the nearer pair has the higher ids).
    # d = 1 for ids 7, 9, 3, 1 and 2 for ids 5, 4: ranks by (d, id) are 1, 3, 7, 9, 4, 5
    cx, cy = 3.1, 2.3
    pts = {7: (0.6, 0.8), 9: (-0.6, 0.8), 3: (0.6, -0.8), 1: (-0.6, -0.8), 5: (2.0, 0.0), 4: (0.0, 2.0)}
    pts = {k: (cx + x, cy + y) for k, (x, y) in pts.items()}  # (3.1, 2.3): the mirror distances differ by ~1e-16
    df = pd.DataFrame({"hole_id": list(pts), "zone": "stoping", "square": -1, "x_m": [p[0] for p in pts.values()],
                       "y_m": [p[1] for p in pts.values()], "charged": True})
    df.attrs["cut_center"] = np.array([cx, cy])
    raw = np.hypot(df["x_m"] - cx, df["y_m"] - cy)[:4]
    assert raw.nunique() > 1  # without the rounding the mirror holes would not tie
    h = heading.sequence(df, delays_s={"stoping": [0.1, 0.2]}).set_index("hole_id")
    assert h["ring"].to_dict() == {1: 0, 3: 0, 7: 0, 9: 1, 4: 1, 5: 1}


def test_sequence_and_charge_need_layout_attrs(face):
    bare = pd.DataFrame(face)
    bare.attrs = {}
    with pytest.raises(ValueError, match=r"Domain error \[BlastingPy\].*holes.*cut_center"):
        heading.sequence(bare, delays_s=DELAYS)
    with pytest.raises(ValueError, match=r"Domain error \[BlastingPy\].*holes.*area_m2"):
        heading.charge(bare, hole_length_m=2.4, advance_m=2.2, charges=CHARGES)


def test_charge_unknown_zone_keys_raise(face):
    for extra in ("contur", "relief"):
        with pytest.raises(ValueError, match=extra):
            heading.charge(face, hole_length_m=2.4, advance_m=2.2, charges={**CHARGES, extra: CHARGES["cut"]})


def test_layout_cut_rejects_bools():
    out = heading.section(4.5, 4.0, crown_radius_m=2.25)
    for bad in ({**CUT, "relief_diameter_mm": True}, {**CUT, "center": (True, 1.0)}, {**CUT, "squares_m": [True, 0.5]}):
        with pytest.raises(ValueError, match="cut"):
            heading.layout(out, cut=bad, **PAPER)


def test_to_dxf_needs_cut_center_and_valid_diameters(face, tmp_path):
    seq = heading.sequence(face, delays_s=DELAYS)
    bare = seq.copy()
    bare.attrs = {k: v for k, v in seq.attrs.items() if k != "cut_center"}
    with pytest.raises(ValueError, match=r"Domain error \[BlastingPy\].*holes.*cut_center"):
        heading.to_dxf(bare, tmp_path / "a.dxf")
    for bad in (0.0, -5.0, float("nan"), float("inf")):
        d = seq.copy()
        d.attrs = dict(seq.attrs)
        d.loc[d.index[0], "diameter_mm"] = bad
        with pytest.raises(ValueError, match=r"Domain error \[BlastingPy\].*diameter_mm"):
            heading.to_dxf(d, tmp_path / "b.dxf")


def test_charge_rejects_advance_longer_than_hole_and_bad_ucs(face):
    with pytest.raises(ValueError, match="parameter 'advance_m'"):
        heading.charge(face, hole_length_m=2.4, advance_m=5.0, charges=CHARGES)
    for bad in (0.0, -1.0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="parameter 'rock_ucs_mpa'"):
            heading.charge(face, hole_length_m=2.4, advance_m=2.2, charges=CHARGES, rock_ucs_mpa=bad)


def test_charge_warns_when_crushing_cannot_be_checked(face):
    no_vod = {**CHARGES, "contour": {k: v for k, v in CHARGES["contour"].items() if k != "vod_km_s"}}
    with pytest.warns(UserWarning, match="not checked") as rec:
        h = heading.charge(face, hole_length_m=2.4, advance_m=2.2, charges=no_vod, rock_ucs_mpa=200.0)
    msg = str(rec[0].message)
    assert "'contour'" in msg and msg in h.attrs["warnings"]
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # without rock_ucs_mpa there is nothing to check
        heading.charge(face, hole_length_m=2.4, advance_m=2.2, charges=no_vod)


@pytest.mark.parametrize("call, name", [
    (lambda: heading.explosion_pressure(density_kg_m3=True, vod_km_s=3.9), "density_kg_m3"),
    (lambda: heading.detonation_pressure(density_kg_m3=820, vod_km_s="3.9"), "vod_km_s"),
    (lambda: _wall(hole_diameter_mm="54"), "hole_diameter_mm"),
    (lambda: _wall(explosion_pressure_mpa=True), "explosion_pressure_mpa"),
    (lambda: heading.damage_radius_methods(hole_diameter_mm=38, rock_density_kg_m3=2650, k_b=True), "k_b"),
    (lambda: heading.damage_radius_methods(hole_diameter_mm=38, rock_density_kg_m3="2650"), "rock_density_kg_m3"),
    (lambda: heading.contour_spacing(hole_diameter_mm=54, tensile_strength_mpa=True, ucs_mpa=200), "tensile_strength_mpa"),
    (lambda: heading.coverage(pd.DataFrame({"x_m": [0.5], "y_m": [0.5], "rd_m": [0.5]}), [(0, 0), (1, 0), (1, 1)],
                              resolution_m=True), "resolution_m"),
])
def test_public_functions_reject_bools_and_strings(call, name):
    with pytest.raises(ValueError, match=rf"Domain error \[BlastingPy\]: parameter '{name}'"):
        call()


def test_to_dxf_rejects_holes_without_finite_coordinates(face, tmp_path):
    for bad in (float("nan"), float("inf")):
        d = face.copy()
        d.attrs = dict(face.attrs)
        d.loc[d.index[3], "x_m"] = bad
        with pytest.raises(ValueError, match=r"Domain error \[BlastingPy\].*'holes'.*finite x_m"):
            heading.to_dxf(d, tmp_path / "c.dxf")


def test_sequence_after_charge_recomputes_the_charge_per_delay(face):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # all at 0.5 s breaks the zone order on purpose
        charged = heading.charge(heading.sequence(face, delays_s=DELAYS), hole_length_m=2.4, advance_m=2.2,
                                 charges=CHARGES)
        again = heading.sequence(charged, delays_s={z: [0.5] * (4 if z == "cut" else 1) for z in DELAYS})
    # every hole now fires at 0.5 s: the maximum per delay is the total charge, not the old ring maximum
    assert again.attrs["max_charge_per_delay_kg"] == pytest.approx(again["charge_kg"].sum())
    assert again.attrs["max_charge_per_delay_kg"] > charged.attrs["max_charge_per_delay_kg"]


def test_sequence_with_a_repeated_index_keeps_each_hole_its_own_delay(face):
    plain = heading.sequence(face, delays_s=DELAYS)
    dup = face.copy()
    dup.attrs = dict(face.attrs)
    dup.index = np.arange(len(dup)) // 2  # labels repeat in pairs
    h = heading.sequence(dup, delays_s=DELAYS)
    np.testing.assert_array_equal(h["delay_s"].to_numpy(), plain["delay_s"].to_numpy())
    np.testing.assert_array_equal(h["ring"].to_numpy(), plain["ring"].to_numpy())


# --- mensajes de error: cada rechazo nombra su parámetro --------------------------------------------------------------


def _domain(name):
    return "^" + re.escape(f"Domain error [BlastingPy]: parameter '{name}'")


def _contour(**kw):
    args = dict(hole_diameter_mm=54, tensile_strength_mpa=10, wall_pressure_mpa=100, ucs_mpa=200)
    return heading.contour_spacing(**{**args, **kw})


@pytest.mark.parametrize("kw, name", [
    (dict(hole_diameter_mm=True), "hole_diameter_mm"),
    (dict(hole_diameter_mm=0), "hole_diameter_mm"),
    (dict(charge_diameter_mm=True), "charge_diameter_mm"),
    (dict(charge_diameter_mm=55), "charge_diameter_mm"),
    (dict(density_kg_m3="820"), "density_kg_m3"),
    (dict(explosion_pressure_mpa=0), "explosion_pressure_mpa"),
    (dict(explosion_pressure_mpa="1560"), "explosion_pressure_mpa"),
    (dict(explosion_pressure_mpa=None, vod_km_s=True), "vod_km_s"),
    (dict(explosion_pressure_mpa=None, vod_km_s=0), "vod_km_s"),
])
def test_wall_pressure_error_names_the_parameter(kw, name):
    with pytest.raises(ValueError, match=_domain(name)):
        _wall(**kw)


@pytest.mark.parametrize("vod", [None, 3.9])
def test_wall_pressure_rejects_an_explosive_density_in_g_per_cc(vod):
    kw = {} if vod is None else dict(explosion_pressure_mpa=None, vod_km_s=vod)
    # el núcleo la llama explosive_density_kg_m3 y el argumento de Python es density_kg_m3
    with pytest.raises(ValueError, match=r"parameter '(explosive_)?density_kg_m3' must be within \[300, 2500\]"):
        _wall(density_kg_m3=2.65, **kw)


@pytest.mark.parametrize("kw, name", [
    (dict(hole_diameter_mm="54"), "hole_diameter_mm"),
    (dict(hole_diameter_mm=0), "hole_diameter_mm"),
    (dict(tensile_strength_mpa=0), "tensile_strength_mpa"),
    (dict(tensile_strength_mpa=-10), "tensile_strength_mpa"),
    (dict(wall_pressure_mpa=True), "wall_pressure_mpa"),
    (dict(wall_pressure_mpa=-1), "wall_pressure_mpa"),
    (dict(ucs_mpa="200"), "ucs_mpa"),
    (dict(ucs_mpa=True), "ucs_mpa"),
    (dict(wall_pressure_mpa=None, ucs_mpa=0), "ucs_mpa"),
])
def test_contour_spacing_error_names_the_parameter(kw, name):
    with pytest.raises(ValueError, match=_domain(name)):
        _contour(**kw)


def test_damage_radius_ash_ratio_is_k_b():
    t = heading.damage_radius_methods(hole_diameter_mm=38, rock_density_kg_m3=2650, k_b=27.5)
    assert t.loc["ash", "rd_over_rh"] == 27.5


_SQUARE = [(0, 0), (4, 0), (4, 4), (0, 4)]


@pytest.mark.parametrize("call, name", [
    (lambda f: heading.damage_radius_methods(hole_diameter_mm=38, rock_density_kg_m3=2650, k_b=0), "k_b"),
    (lambda f: heading.section(4.5, 4.0, shape="round"), "shape"),
    (lambda f: heading.section(4.5, 4.0, crown_radius_m=3.0), "crown_radius_m"),
    (lambda f: heading.layout("square", **PAPER), "outline"),
    (lambda f: heading.layout([(0, 0, 0), (1, 0, 0), (1, 1, 0)], **PAPER), "outline"),
    (lambda f: heading.layout([(0, 0), (4, 0), (4, np.inf)], **PAPER), "outline"),
    (lambda f: heading.layout(_SQUARE, **{**PAPER, "buffer_rd_m": "0.5"}), "buffer_rd_m"),
    (lambda f: heading.layout(_SQUARE, contour_spacing_m=float("nan"), **PAPER), "contour_spacing_m"),
    (lambda f: heading.layout(_SQUARE, fill_cap=1.5, **PAPER), "fill_cap"),
    (lambda f: heading.layout(_SQUARE, fill_cap=True, **PAPER), "fill_cap"),
    (lambda f: heading.layout(_SQUARE, fill_cap=-1, **PAPER), "fill_cap"),
    (lambda f: heading.layout(_SQUARE, cut=[1, 2], **PAPER), "cut"),
    (lambda f: heading.layout(_SQUARE, cut={**CUT, "center": (0, 1, 2)}, **PAPER), "cut"),
    (lambda f: heading.coverage(f[["x_m", "y_m"]], _SQUARE), "holes"),
    (lambda f: heading.coverage(f, resolution_m=0), "resolution_m"),
    (lambda f: heading.sequence(f.drop(columns="square"), delays_s=DELAYS), "holes"),
    (lambda f: heading.sequence(f, delays_s=[0.1]), "delays_s"),
    (lambda f: heading.sequence(f, delays_s={**DELAYS, "relief": [0.0]}), "delays_s"),
    (lambda f: heading.sequence(f, delays_s={**DELAYS, "buffer": []}), "delays_s"),
    (lambda f: _charge(f.drop(columns="diameter_mm")), "holes"),
    (lambda f: _charge(f, hole_length_m=0), "hole_length_m"),
    (lambda f: _charge(f, charges=[]), "charges"),
    (lambda f: _charge(f, charges={**CHARGES, "cut": 2.0}), "charges"),
    (lambda f: _charge(f, charges={**CHARGES, "cut": {**CHARGES["cut"], "vod": 4.0}}), "charges"),
    (lambda f: _charge(f, charges={**CHARGES, "cut": {"charge_length_m": 2.0}}), "charges"),
    (lambda f: _charge(f, charges={**CHARGES, "cut": {**CHARGES["cut"], "charge_length_m": "2"}}),
     "charges['cut']['charge_length_m']"),
    (lambda f: _charge(f, charges={**CHARGES, "cut": {**CHARGES["cut"], "charge_length_m": 0}}), "charge_length_m"),
    (lambda f: _charge(f, charges={**CHARGES, "cut": {**CHARGES["cut"], "charge_diameter_mm": 0}}),
     "charge_diameter_mm"),
])
def test_face_errors_name_the_parameter(face, call, name):
    with pytest.raises(ValueError, match=_domain(name)):
        call(face)


def _charge(holes, **kw):
    return heading.charge(holes, **{"hole_length_m": 2.4, "advance_m": 2.2, "charges": CHARGES, **kw})


# --- contorno dado de otra forma, avisos y orden de los ids -----------------------------------------------------------


def test_layout_takes_a_closed_clockwise_outline(face):
    out = heading.section(4.5, 4.0, crown_radius_m=2.25)
    turned = np.vstack([out[::-1], out[::-1][:1]])
    h = heading.layout(turned, cut=CUT, **PAPER)
    pd.testing.assert_frame_equal(h, face, check_exact=False, atol=1e-9, rtol=0)
    assert h.attrs["coverage"] == pytest.approx(face.attrs["coverage"], abs=1e-12)
    assert heading.coverage(h, turned)["fraction"] == pytest.approx(h.attrs["coverage"], abs=1e-12)


def test_layout_warns_the_contour_holes_beyond_the_spacing():
    out = heading.section(4.5, 4.0, crown_radius_m=2.25)
    with pytest.warns(UserWarning, match="farther from a neighbour") as rec:
        h = heading.layout(out, cut=CUT, contour_spacing_m=0.1, **PAPER)
    ids = h.loc[h["zone"] == "contour", "hole_id"].tolist()
    msg = f"contour holes {ids} are farther from a neighbour than contour_spacing_m = 0.1 m"
    assert [str(w.message) for w in rec] == [msg] and h.attrs["warnings"] == (msg,)


@pytest.mark.parametrize("stoping", ["grid", "rows"])
def test_layout_numbers_each_zone_in_order(stoping):
    out = heading.section(4.5, 4.0, crown_radius_m=2.25)
    h = heading.layout(out, cut=CUT, stoping=stoping, **PAPER)
    p, q = out, np.roll(out, -1, axis=0)  # centroide de área por la fórmula del cordón
    cr = p[:, 0] * q[:, 1] - q[:, 0] * p[:, 1]
    centroid = ((p + q) * cr[:, None]).sum(axis=0) / (3 * cr.sum())
    assert [z for z in heading.ZONES if z in set(h["zone"])] == list(dict.fromkeys(h["zone"]))

    def angles(zone, center):
        z = h[h["zone"] == zone]
        return np.arctan2(z["y_m"] - center[1], z["x_m"] - center[0]).to_numpy() % (2 * np.pi)

    for zone in ("stoping", "buffer", "contour"):
        assert (np.diff(angles(zone, centroid)) >= -1e-9).all(), zone
    assert h.loc[h["zone"] == "lifter", "x_m"].is_monotonic_increasing
    cut = h[h["zone"] == "cut"]
    assert cut["square"].tolist() == sorted(cut["square"])
    a = angles("cut", CUT["center"])
    for i in range(4):
        assert (np.diff(a[cut["square"].to_numpy() == i]) > 0).all(), i
