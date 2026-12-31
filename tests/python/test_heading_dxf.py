"""heading.to_dxf: el frente en DXF (círculos por zona, amarre por retardo, círculos de daño)."""

import math
from collections import Counter

import numpy as np
import pandas as pd
import pytest

from blastingpy import heading

ezdxf = pytest.importorskip("ezdxf")

PAPER = dict(hole_diameter_mm=45, buffer_rd_m=0.5, buffer_spacing_m=0.7, lifter_rd_m=0.7, lifter_spacing_m=1.0,
             stoping_rd_m=0.5)
CUT = {"center": (0.0, 1.4), "relief_diameter_mm": 102.0, "squares_m": [0.3, 0.55, 0.9, 1.4]}
DELAYS = {"cut": [0.0, 0.025, 0.05, 0.075], "stoping": [0.1, 0.15, 0.2], "buffer": [0.25], "contour": 0.3,
          "lifter": [0.35]}
LAYER = {"relief": "ALIVIO", "cut": "ARRANQUE", "stoping": "AYUDAS", "buffer": "BUFFER", "contour": "CONTORNO",
         "lifter": "ARRASTRES"}


@pytest.fixture(scope="module")
def face():
    return heading.layout(heading.section(4.5, 4.0, crown_radius_m=2.25), cut=CUT, **PAPER)


def _read(path):
    return ezdxf.readfile(path).modelspace()


def test_heading_dxf_round_trip(face, tmp_path):
    f = tmp_path / "frente.dxf"
    heading.to_dxf(face, f)
    msp = _read(f)
    for zone, layer in LAYER.items():
        want = face[face["zone"] == zone]
        got = sorted((c.dxf.center.x, c.dxf.center.y, c.dxf.radius) for c in msp.query(f'CIRCLE[layer=="{layer}"]'))
        exp = sorted(zip(want["x_m"], want["y_m"], want["diameter_mm"] / 2000.0))
        assert len(got) == len(exp) > 0
        np.testing.assert_allclose(got, exp, atol=1e-9)
    assert len(msp.query('LWPOLYLINE[layer=="SECCION"]')) == 1
    assert len(msp.query('TEXT[layer=="TEXTO"]')) == len(face)
    assert {t.dxf.text for t in msp.query('TEXT')} == {str(i) for i in face["hole_id"]}
    assert len(msp.query('CIRCLE[layer=="DANO"]')) == 0 and len(msp.query('LWPOLYLINE[layer=="AMARRE"]')) == 0


def test_heading_dxf_damage_layer(face, tmp_path):
    f = tmp_path / "dano.dxf"
    heading.to_dxf(face, f, damage_circles=True)
    got = sorted(c.dxf.radius for c in _read(f).query('CIRCLE[layer=="DANO"]'))
    np.testing.assert_allclose(got, sorted(face["rd_m"][face["rd_m"] > 0]), atol=1e-9)
    assert len(got) < len(face)  # el alivio tiene rd = 0


def test_heading_dxf_tie_only_with_sequence(face, tmp_path):
    seq = heading.sequence(face, delays_s=DELAYS)
    f = tmp_path / "amarre.dxf"
    heading.to_dxf(seq, f)
    msp = _read(f)
    groups = seq[seq["charged"]].groupby(["zone", "delay_s"]).size()
    assert len(msp.query('LWPOLYLINE[layer=="AMARRE"]')) == (groups > 1).sum()
    assert any(" / 0.1 s" in t.dxf.text for t in msp.query("TEXT"))
    assert not any(t.dxf.text.endswith("nan s") for t in msp.query("TEXT"))


def test_heading_dxf_tie_opens_at_the_floor(face, tmp_path):
    seq = heading.sequence(face, delays_s=DELAYS)
    f = tmp_path / "amarre.dxf"
    heading.to_dxf(seq, f)
    buffer = seq[seq["zone"] == "buffer"]
    ties = [np.array(p.get_points("xy")) for p in _read(f).query('LWPOLYLINE[layer=="AMARRE"]')]
    tie = next(t for t in ties if len(t) == len(buffer))
    # From the lowest right-hand hole, up the right wall, over the crown and down to the lowest left-hand one: the
    # open gap is at the floor, so no segment jumps across the face.
    c = seq.attrs["cut_center"]
    ang = (np.arctan2(tie[:, 1] - c[1], tie[:, 0] - c[0]) + np.pi / 2) % (2 * np.pi)
    assert (np.diff(ang) > 0).all()
    assert tie[0, 0] > 0 > tie[-1, 0] and tie[0, 1] == pytest.approx(buffer["y_m"].min())
    assert np.hypot(*np.diff(tie, axis=0).T).max() <= PAPER["buffer_spacing_m"] + 1e-9


def test_heading_dxf_ties_have_no_jump_across_the_face(tmp_path):
    face = heading.layout(heading.section(4.5, 4.0, crown_radius_m=2.25), cut=CUT, contour_spacing_m=0.9, **PAPER)
    seq = heading.sequence(face, delays_s=DELAYS)
    f = tmp_path / "amarre.dxf"
    heading.to_dxf(seq, f)
    ties = [np.array(p.get_points("xy")) for p in _read(f).query('LWPOLYLINE[layer=="AMARRE"]')]
    spacing = {"lifter": PAPER["lifter_spacing_m"], "buffer": PAPER["buffer_spacing_m"], "contour": 0.9}
    for zone, nominal in spacing.items():
        pts = seq[seq["zone"] == zone]
        for _, g in pts.groupby("delay_s"):
            want = sorted(zip(g["x_m"].round(6), g["y_m"].round(6)))
            tie = next(t for t in ties if sorted(zip(t[:, 0].round(6), t[:, 1].round(6))) == want)
            assert np.hypot(*np.diff(tie, axis=0).T).max() <= 1.5 * nominal, zone


def test_heading_dxf_layer_names(face, tmp_path):
    f = tmp_path / "capas.dxf"
    heading.to_dxf(face, f, layer_names={"section": "SEC", "cut": "CUT"})
    msp = _read(f)
    assert len(msp.query('LWPOLYLINE[layer=="SEC"]')) == 1 and len(msp.query('CIRCLE[layer=="CUT"]')) > 0


def test_heading_dxf_bad_layer_name(face, tmp_path):
    with pytest.raises(ValueError, match="layer_names"):
        heading.to_dxf(face, tmp_path / "a.dxf", layer_names={"cut": "BAD:NAME"})
    with pytest.raises(ValueError, match="unknown key"):
        heading.to_dxf(face, tmp_path / "a.dxf", layer_names={"cutt": "X"})
    with pytest.raises(ValueError, match="text_height_m"):
        heading.to_dxf(face, tmp_path / "a.dxf", text_height_m=0)
    assert not (tmp_path / "a.dxf").exists()


def _xy_of(entities):
    return sorted((e.dxf.center.x, e.dxf.center.y) for e in entities)


def test_heading_dxf_damage_centres_and_outline_match_the_frame(face, tmp_path):
    f = tmp_path / "dano.dxf"
    heading.to_dxf(face, f, damage_circles=True)
    msp = _read(f)
    want = face[face["rd_m"] > 0]
    np.testing.assert_allclose(_xy_of(msp.query('CIRCLE[layer=="DANO"]')), sorted(zip(want["x_m"], want["y_m"])),
                               atol=1e-9)
    (outline,) = msp.query('LWPOLYLINE[layer=="SECCION"]')
    assert outline.closed
    np.testing.assert_allclose(outline.get_points("xy"), face.attrs["outline"], atol=1e-9)


def test_heading_dxf_renames_every_layer(face, tmp_path):
    seq = heading.sequence(face, delays_s=DELAYS)
    f, g = tmp_path / "base.dxf", tmp_path / "capas.dxf"
    heading.to_dxf(seq, f, damage_circles=True)
    names = {"section": "SECCION", **LAYER, "text": "TEXTO", "tie": "AMARRE", "damage": "DANO"}
    heading.to_dxf(seq, g, damage_circles=True, layer_names={k: f"X_{k}" for k in names})
    base = Counter(e.dxf.layer for e in _read(f))
    assert set(base) == set(names.values())
    assert Counter(e.dxf.layer for e in _read(g)) == {f"X_{k}": base[v] for k, v in names.items()}


def test_heading_dxf_needs_the_diameter_column(face, tmp_path):
    with pytest.raises(ValueError, match=r"^Domain error \[BlastingPy\]: parameter 'holes'.*diameter_mm"):
        heading.to_dxf(face.drop(columns="diameter_mm"), tmp_path / "a.dxf")
    assert not (tmp_path / "a.dxf").exists()


@pytest.mark.parametrize("section, cut, stoping", [
    (dict(width_m=4.5, height_m=4.0, shape="rectangular"), CUT, "grid"),
    (dict(width_m=4.5, height_m=4.5, shape="segmental", rise_m=0.5), CUT, "rows"),
    (dict(width_m=3.5, height_m=3.5), {**CUT, "center": (0.0, 1.3), "squares_m": [0.25, 0.45, 0.75, 1.1]}, "grid"),
    (dict(width_m=6.0, height_m=5.0), {**CUT, "center": (0.0, 1.8)}, "rows"),
])
def test_heading_dxf_tie_order_on_other_sections(section, cut, stoping, tmp_path):
    face = heading.layout(heading.section(**section), cut=cut, stoping=stoping, **PAPER)
    seq = heading.sequence(face, delays_s=DELAYS)
    f = tmp_path / "amarre.dxf"
    heading.to_dxf(seq, f)
    ties = [np.array(p.get_points("xy")) for p in _read(f).query('LWPOLYLINE[layer=="AMARRE"]')]
    groups = [g for _, g in seq[seq["charged"]].groupby(["zone", "delay_s"]) if len(g) > 1]
    assert len(ties) == len(groups)
    c = seq.attrs["cut_center"]
    for g in groups:  # cada polilínea une exactamente los taladros de su zona y retardo
        want = sorted(zip(g["x_m"].round(6), g["y_m"].round(6)))
        (tie,) = [t for t in ties if sorted(zip(t[:, 0].round(6), t[:, 1].round(6))) == want]
        zone = g["zone"].iat[0]
        if zone == "lifter":  # se abre desde arriba: de izquierda a derecha
            assert (np.diff(tie[:, 0]) > 0).all()
        elif zone in ("buffer", "contour"):  # anillo abierto en el piso: antihorario de derecha a izquierda
            ang = (np.arctan2(tie[:, 1] - c[1], tie[:, 0] - c[0]) + np.pi / 2) % (2 * np.pi)
            assert (np.diff(ang) > 0).all() and tie[0, 0] > c[0] > tie[-1, 0], zone


@pytest.mark.parametrize("ratio, first_is_right", [(0.49, True), (0.51, False)])
def test_heading_dxf_tie_fallback_threshold(ratio, first_is_right, tmp_path):
    # Dos taladros bajo el centro, a -90° ± phi: |dirección media| / radio medio = cos(phi). Bajo 0,5 el amarre se abre
    # en el piso (parte del de la derecha); sobre 0,5, del lado opuesto al grupo, arriba (parte del de la izquierda).
    phi = math.acos(ratio)
    ang = np.array([-math.pi / 2 - phi, -math.pi / 2 + phi])
    holes = pd.DataFrame({"hole_id": [1, 2], "zone": "lifter", "x_m": np.cos(ang), "y_m": 2 + np.sin(ang),
                          "diameter_mm": 45.0, "delay_s": 0.1})
    holes.attrs.update(cut_center=np.array([0.0, 2.0]), outline=np.array([(-2, 0), (2, 0), (2, 4), (-2, 4)]))
    f = tmp_path / "umbral.dxf"
    heading.to_dxf(holes, f)
    (tie,) = _read(f).query('LWPOLYLINE[layer=="AMARRE"]')
    assert bool(tie.get_points("xy")[0][0] > 0) is first_is_right
