"""heading.to_dxf: el frente en DXF (círculos por zona, amarre por retardo, círculos de daño)."""

import numpy as np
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
