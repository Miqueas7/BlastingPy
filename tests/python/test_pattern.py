import math
import warnings

import numpy as np
import pandas as pd
import pytest

import blastingpy as bp
from blastingpy import attenuation as at
from blastingpy import flyrock, nearfield
from blastingpy import pattern as pt
from blastingpy._blastingpy_core import _pattern as core

# Datos inventados: un rectángulo de 40 × 20 m con la cresta en el lado y = 0.
RECT = np.array([[0.0, 0.0], [40.0, 0.0], [40.0, 20.0], [0.0, 20.0]])
CREST = np.array([[0.0, 0.0], [40.0, 0.0]])
ALL = dict(diameter_mm=165.0, bench_height_m=10.0, rock_density_kg_m3=2700.0, explosive_density_kg_m3=850.0,
           initiation="delayed", ucs_mpa=100.0, explosive_class="low_density")
COLUMNS = ["burden_m", "front_burden_m", "spacing_m", "stemming_m", "subdrill_m", "method_id", "verification", "source",
           "note"]
NUMBERS = COLUMNS[:5]


def test_burden_methods_table_shape():
    t = pt.burden_methods(**ALL)
    assert tuple(t.index) == pt.BURDEN_METHODS == ("konya", "lopez_jimeno", "ash", "langefors")
    assert t.index.name == "method" and list(t.columns) == COLUMNS
    assert t.loc["konya", "verification"] == "Primary"
    assert (t.loc[["lopez_jimeno", "ash"], "verification"] == "Secondary").all()
    k = core.konya(165.0, 10.0, 2700.0, 850.0, core.Initiation.Delayed)
    assert t.loc["konya", "burden_m"] == pytest.approx(k.burden_m)
    assert t.loc["konya", "method_id"] == k.info.method_id and "p. 110" in t.loc["konya", "source"]
    assert t.loc[["konya", "lopez_jimeno", "ash"], NUMBERS].notna().all().all()
    assert t.loc["langefors", NUMBERS].isna().all()
    assert t.loc["langefors", "note"] == ("not implemented: the secondary sources disagree; pending Langefors & "
                                          "Kihlström (1978)")


def test_burden_methods_missing_input_gives_empty_row():
    t = pt.burden_methods(**{**ALL, "ucs_mpa": None})
    assert t.loc["lopez_jimeno", NUMBERS].isna().all() and "ucs_mpa" in t.loc["lopez_jimeno", "note"]
    assert t.loc[["konya", "ash"], NUMBERS].notna().all().all()
    t = pt.burden_methods(**{**ALL, "explosive_class": None})
    assert t.loc["ash", NUMBERS].isna().all() and "explosive_class" in t.loc["ash", "note"]


def test_burden_methods_requires_initiation():
    kw = {k: v for k, v in ALL.items() if k != "initiation"}
    with pytest.raises(TypeError):
        pt.burden_methods(**kw)
    with pytest.raises(ValueError, match="initiation"):
        pt.burden_methods(**kw, initiation="sometimes")
    with pytest.raises(ValueError, match="explosive_class"):
        pt.burden_methods(**{**ALL, "explosive_class": "heavy"})


def test_layout_default_staggered_spacing():
    holes = pt.layout(RECT, CREST, burden_m=4.0)
    assert list(holes.columns) == ["hole_id", "row", "x_m", "y_m", "along_m", "edge", "burden_m", "spacing_m",
                                   "crest_distance_m"]
    assert list(holes["spacing_m"]) == pytest.approx([1.15 * 4.0] * len(holes)) and (holes["burden_m"] == 4.0).all()
    assert list(holes["hole_id"]) == list(range(1, len(holes) + 1)) and holes["row"].min() == 0
    with pytest.raises(ValueError, match="spacing_m"):
        pt.layout(RECT, CREST, burden_m=4.0, arrangement="rectangular")
    with pytest.raises(ValueError, match="outline"):
        pt.layout(RECT[:, 0], CREST, burden_m=4.0)


def test_layout_warns_irregular_crest():
    bumpy = np.array([[0.0, 0.0], [20.0, 2.5], [40.0, 0.0]])  # la cresta real se mete 2,5 m: la fila 0 queda cerca
    with pytest.warns(UserWarning, match="front row"):
        pt.layout(RECT, bumpy, burden_m=4.0)


@pytest.mark.filterwarnings("ignore:front row")
def test_layout_crest_distance_is_the_real_front_burden():
    # Entrante de 2 m entre x = 15 y x = 25: frente a él la fila 0 (y = 4) queda a 2 m de la cresta, no a B = 4.
    notch = np.array([[0.0, 0.0], [15.0, 0.0], [15.0, 2.0], [25.0, 2.0], [25.0, 0.0], [40.0, 0.0]])
    holes = pt.layout(RECT, notch, burden_m=4.0, spacing_m=4.0, arrangement="square")
    front, back = holes[holes["row"] == 0], holes[holes["row"] != 0]
    assert back["crest_distance_m"].isna().all() and front["crest_distance_m"].notna().all()
    inside = front[(front["x_m"] >= 15.0) & (front["x_m"] <= 25.0)]
    assert len(inside) == 3
    np.testing.assert_allclose(inside["crest_distance_m"], 2.0, atol=1e-9)
    assert (inside["burden_m"] == 4.0).all()  # burden_m sigue siendo el de diseño
    far = front[(front["x_m"] <= 10.0) | (front["x_m"] >= 30.0)]
    np.testing.assert_allclose(far["crest_distance_m"], 4.0, atol=1e-9)
    side = front[np.isclose(front["x_m"], 12.0) | np.isclose(front["x_m"], 28.0)]  # al canto (15, 2): sqrt(9 + 4)
    assert len(side) == 2
    np.testing.assert_allclose(side["crest_distance_m"], math.sqrt(13.0), atol=1e-9)


def test_ash_delayed_front_row_at_true_burden():
    # IC 8550, Fig. 2 plan A: the front row at B from the face, the others every b = 1.4 B (165 mm, ANFO: 4.125 m)
    t = pt.burden_methods(**ALL)
    b, front = t.loc["ash", "burden_m"], t.loc["ash", "front_burden_m"]
    assert front == pytest.approx(4.125, rel=1e-3) and b == pytest.approx(1.4 * front)
    holes = pt.layout(RECT, CREST, burden_m=b, front_burden_m=front, spacing_m=b, arrangement="square")
    ys = sorted(holes.groupby("row")["y_m"].first())
    assert ys[:2] == pytest.approx([front, front + b])
    np.testing.assert_allclose(holes.loc[holes["row"] == 0, "crest_distance_m"], front)


@pytest.mark.parametrize("bad", [0.0, -1.0, math.nan, "4"])
def test_layout_rejects_bad_front_burden(bad):
    with pytest.raises(ValueError, match="front_burden_m"):
        pt.layout(RECT, CREST, burden_m=4.0, front_burden_m=bad)


def test_layout_too_large_asks_for_units():
    # Un contorno de 40 x 20 m dibujado en mm con B en m: decenas de millones de taladros. Se corta antes.
    with pytest.raises(ValueError, match=r"check units \(mm vs m\?\)"):
        pt.layout(RECT * 1000.0, CREST * 1000.0, burden_m=4.0)


@pytest.mark.parametrize("bad", ["4", None, [4.0]])
def test_layout_rejects_non_numeric_burden(bad):
    with pytest.raises(ValueError, match=r"Domain error \[BlastingPy\]: parameter 'burden_m'"):
        pt.layout(RECT, CREST, burden_m=bad)


def test_layout_rear_gap_of_one_burden_is_normal():
    # 20 m de fondo con B = 4: la última fila queda a un burden del fondo (el contorno es el límite del material)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        pt.layout(RECT, CREST, burden_m=4.0)


def test_layout_warns_rear_gap_beyond_one_burden():
    # una punta angosta atrás, hasta 30 m, que ninguna fila alcanza: hueco > B
    spike = np.array([[0, 0], [40, 0], [40, 20], [20.5, 20], [20, 30], [19.5, 20], [0, 20]], dtype=float)
    with pytest.warns(UserWarning, match="rear gap"):
        pt.layout(spike, CREST, burden_m=4.0)


def test_sequence_adds_delays_and_rejects_missing_front_row():
    holes = pt.layout(RECT, CREST, burden_m=4.0)
    out = pt.sequence(holes, scheme="row", hole_delay_ms=17.0, row_delay_ms=100.0)
    assert "delay_ms" not in holes and (out["firing_time_s"] == out["delay_ms"] / 1000).all()
    front = out[out["row"] == 0].sort_values("along_m")
    assert list(front["delay_ms"]) == [17.0 * i for i in range(len(front))]
    with pytest.raises(ValueError, match="row"):
        pt.sequence(holes[holes["row"] != 0], scheme="row", hole_delay_ms=17.0, row_delay_ms=100.0)
    with pytest.raises(ValueError, match="scheme"):
        pt.sequence(holes, scheme="diagonal", hole_delay_ms=17.0, row_delay_ms=100.0)


def test_sequence_rejects_huge_row_without_crash():
    # Una fila 2147483647 desbordaba row + 1 y escribía fuera del arreglo (segfault).
    bad = pd.DataFrame({"hole_id": [1, 2], "row": [0, 2147483647], "along_m": [0.0, 1.0]})
    with pytest.raises(ValueError, match="row"):
        pt.sequence(bad, scheme="row", hole_delay_ms=17.0, row_delay_ms=100.0)


@pytest.mark.filterwarnings("ignore::UserWarning")  # el hueco trasero y la mediana de la ley: no son el tema aquí
def test_chain_into_simulate_blast_and_flyrock():
    holes = pt.layout(RECT, CREST, burden_m=4.0)
    holes = pt.sequence(holes, scheme="v", hole_delay_ms=17.0, row_delay_ms=100.0)
    holes = pt.charge(holes, bench_height_m=10.0, subdrill_m=1.2, stemming_m=2.8, diameter_mm=165.0,
                      explosive_density_kg_m3=850.0)
    assert set(nearfield.BLAST_COLUMNS) | set(flyrock.HOLE_COLUMNS) <= set(holes.columns)
    assert holes["charge_kg"].iloc[0] == pytest.approx(flyrock.linear_charge(165.0, 850.0) * (10.0 + 1.2 - 2.8))
    t = np.arange(64) / 1000.0
    seed = np.exp(-60 * t) * np.sin(2 * math.pi * 50 * t)
    law = at.make_site_law(at.Law.SquareRoot, 1000.0, 1.6)
    res = nearfield.simulate_blast(holes, (200.0, 10.0), seed, sample_rate_hz=1000.0, law=law,
                                   wave_velocity_m_s=2500.0)
    assert res.max_charge_8ms_kg > 0
    assert flyrock.compare(holes, k=20.0)["rm_max_m"].notna().all()


def test_charge_rejects_no_column():
    holes = pt.layout(RECT, CREST, burden_m=4.0)
    with pytest.raises(ValueError, match="stemming_m"):
        pt.charge(holes, bench_height_m=10.0, subdrill_m=1.0, stemming_m=11.0, diameter_mm=165.0,
                  explosive_density_kg_m3=850.0)


def test_module_is_exported():
    assert bp.pattern is pt


@pytest.mark.filterwarnings("ignore::UserWarning")  # la fila 0 fuera de tolerancia y el ángulo: no son el tema aquí
def test_flyrock_takes_the_real_front_burden_from_crest_distance():
    notch = np.array([[0.0, 0.0], [15.0, 0.0], [15.0, 2.0], [25.0, 2.0], [25.0, 0.0], [40.0, 0.0]])
    holes = pt.layout(RECT, notch, burden_m=4.0, spacing_m=4.0, arrangement="square")
    holes = pt.charge(holes, bench_height_m=10.0, subdrill_m=1.0, stemming_m=3.0, diameter_mm=165.0,
                      explosive_density_kg_m3=850.0)
    res = flyrock.compare(holes, k=20.0)
    lin = flyrock.linear_charge(165.0, 850.0)
    want = np.where(holes["crest_distance_m"].notna(), holes["crest_distance_m"], 4.0)
    np.testing.assert_allclose(res["rm_face_burst_m"], [flyrock.rm_face_burst(20.0, lin, b) for b in want])
    inside = (holes["row"] == 0) & holes["x_m"].between(15.0, 25.0)
    assert (res.loc[inside, "rm_face_burst_m"] > res.loc[holes["row"] == 1, "rm_face_burst_m"].max()).all()
    assert any("crest_distance_m" in w for w in res.attrs["warnings"])
    assert (res["burden_m"] == 4.0).all()  # la columna de entrada no se toca


def test_layout_square_tolerates_float_noise():
    pt.layout(RECT, CREST, burden_m=4.2, spacing_m=4.2 * (1 + 1e-12), arrangement="square")
    with pytest.raises(ValueError, match="spacing_m"):
        pt.layout(RECT, CREST, burden_m=4.2, spacing_m=4.3, arrangement="square")


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_layout_rotated_utm_crest_is_the_same_pattern():
    a = math.radians(30.0)
    rot = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    shift = np.array([500000.0, 8600000.0])
    base = pt.layout(RECT, CREST, burden_m=4.0)
    moved = pt.layout(RECT @ rot.T + shift, CREST @ rot.T + shift, burden_m=4.0)
    assert len(moved) == len(base) and (moved["row"] == base["row"]).all()
    np.testing.assert_allclose(moved["along_m"], base["along_m"], atol=1e-6)
    np.testing.assert_allclose(moved[["x_m", "y_m"]], base[["x_m", "y_m"]].to_numpy() @ rot.T + shift, atol=1e-6)


def test_sequence_v_with_explicit_apex_and_right_start():
    holes = pt.layout(RECT, CREST, burden_m=4.0, spacing_m=4.0, arrangement="square")
    front = holes[holes["row"] == 0].sort_values("along_m")
    first = int(front["hole_id"].iloc[0])
    s = pt.sequence(holes, scheme="v", hole_delay_ms=17.0, row_delay_ms=42.0, apex_hole=first)
    f = s[s["row"] == 0].sort_values("along_m")
    assert list(f["delay_ms"]) == [17.0 * i for i in range(len(f))]  # vértice en un extremo: sale en abanico
    left = pt.sequence(holes, scheme="v", hole_delay_ms=17.0, row_delay_ms=42.0)
    right = pt.sequence(holes, scheme="v", hole_delay_ms=17.0, row_delay_ms=42.0, start="right")
    n = len(front)
    apex_l = left.loc[left["delay_ms"].idxmin(), "along_m"]
    apex_r = right.loc[right["delay_ms"].idxmin(), "along_m"]
    if n % 2:
        assert apex_l == apex_r
    else:  # con un número par, el central «menor» se cuenta desde el lado de inicio
        assert apex_l == front["along_m"].iloc[n // 2 - 1] and apex_r == front["along_m"].iloc[n // 2]


def test_sequence_row_rejects_an_apex():
    holes = pt.layout(RECT, CREST, burden_m=4.0)
    with pytest.raises(ValueError, match="apex_hole"):
        pt.sequence(holes, scheme="row", hole_delay_ms=17.0, row_delay_ms=42.0, apex_hole=1)
