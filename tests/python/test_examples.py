"""The worked example runs end to end on synthetic data and writes its outputs."""

import pathlib
import runpy
import sys
import warnings

import pytest

pytest.importorskip("matplotlib")

EXAMPLE = pathlib.Path(__file__).resolve().parents[2] / "examples" / "01-site-law-and-compliance" / "site_law.py"


def test_site_law_example(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    runpy.run_path(str(EXAMPLE), run_name="__main__")
    assert (tmp_path / "site_law.png").is_file()
    assert (tmp_path / "compliance.png").is_file()
    assert any(line.startswith("Max charge per delay") for line in capsys.readouterr().out.splitlines())


EXAMPLE_2 = pathlib.Path(__file__).resolve().parents[2] / "examples" / "02-waveform-to-events" / "waveform_to_events.py"


def test_waveform_to_events_example(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", [str(EXAMPLE_2)])  # no output directory: the current one
    with pytest.warns(UserWarning, match="units inferred") as caught:  # one summary warning for the six records
        runpy.run_path(str(EXAMPLE_2), run_name="__main__")
    assert len(caught) == 1
    assert (tmp_path / "record.png").is_file()
    lines = capsys.readouterr().out.splitlines()
    assert any(line.startswith("PPV") for line in lines)
    assert any(line.startswith("Warnings carried by the records") for line in lines)
    assert any("geophone units inferred as mm/s" in line for line in lines)
    start = next(i for i, line in enumerate(lines) if line.startswith("Events table"))
    table = []
    for line in lines[start + 1:]:
        if not line.strip():
            break
        table.append(line)
    assert len(table) - 1 == 6  # the header plus one row per record


EXAMPLE_3 = pathlib.Path(__file__).resolve().parents[2] / "examples" / "03-airblast" / "airblast.py"


def test_airblast_example(capsys):
    runpy.run_path(str(EXAMPLE_3), run_name="__main__")
    lines = capsys.readouterr().out.splitlines()
    assert any(line.startswith("Airblast site law") for line in lines)
    assert any(line.startswith("Limit") for line in lines)
    start = next(i for i, line in enumerate(lines) if line.startswith(" distance_m"))
    table = []
    for line in lines[start:]:
        if not line.strip():
            break
        table.append(line)
    assert len(table) - 1 == 8  # the header plus one row per event
    assert any("mixes measuring systems" in line for line in lines)


EXAMPLE_4 = pathlib.Path(__file__).resolve().parents[2] / "examples" / "04-flyrock" / "flyrock.py"


def test_flyrock_example(capsys):
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # the example stays within the published ranges: no UserWarning
        runpy.run_path(str(EXAMPLE_4), run_name="__main__")
    lines = capsys.readouterr().out.splitlines()
    flyrock = next(line for line in lines if line.startswith("Flyrock"))
    assert "governed by its worst hole" in flyrock and "engineer's decision" in flyrock
    assert any(line.startswith("Clearance") for line in lines)
    assert "Lundborg's diameter-only maximum" in flyrock  # R5: the envelope beside the hole-specific range
    assert any(line.startswith("For contrast") and "Lundborg" in line for line in lines)  # the contrast line
    assert any("c/m = " in line and "e-0" in line for line in lines)
    assert "max_model_m" in next(line for line in lines if "rm_max_m" in line)
    start = next(i for i, line in enumerate(lines) if line.startswith("hole "))
    table = []
    for line in lines[start + 1:]:
        if not line.strip():
            break
        table.append(line)
    assert len(table) == 6  # one row per hole, after the header and the index-name line


EXAMPLE_5 = pathlib.Path(__file__).resolve().parents[2] / "examples" / "05-nearfield" / "nearfield.py"


def test_nearfield_example(tmp_path, monkeypatch, capsys):
    elsewhere = tmp_path / "cwd"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    monkeypatch.setattr(sys, "argv", [str(EXAMPLE_5), str(tmp_path / "out")])
    with pytest.warns(UserWarning) as caught:  # the median warning (one per whole blast) and Heelan's A < 1 one
        runpy.run_path(str(EXAMPLE_5), run_name="__main__")
    messages = {str(w.message) for w in caught}
    heelan = {m for m in messages if "M^(A - 1)" in m}
    assert len(heelan) == 1 and "0.7" in next(iter(heelan))
    assert messages - heelan == {"amplitudes are the site law's median: about half of the holes exceed it"}
    assert (tmp_path / "out" / "holmberg_persson.png").is_file()
    assert not list(elsewhere.iterdir())  # nothing is written outside the directory given as argument
    lines = capsys.readouterr().out.splitlines()
    for start in ("Holmberg-Persson", "Heelan", "Monte Carlo"):
        assert any(line.startswith(start) for line in lines), start
    assert any(line.startswith("  warning:") for line in lines)  # the warnings the library returns are shown


EXAMPLE_6 = pathlib.Path(__file__).resolve().parents[2] / "examples" / "06-bench-pattern" / "bench_pattern.py"


def test_bench_pattern_example(tmp_path, monkeypatch, capsys):
    pytest.importorskip("ezdxf")
    monkeypatch.setattr(sys, "argv", [str(EXAMPLE_6), str(tmp_path)])
    with pytest.warns(UserWarning) as caught:  # only the site law's median warning: the layout raises none
        runpy.run_path(str(EXAMPLE_6), run_name="__main__")
    assert {str(w.message) for w in caught} == {"amplitudes are the site law's median: about half of the holes "
                                                "exceed it"}
    assert (tmp_path / "malla.dxf").is_file()
    lines = capsys.readouterr().out.splitlines()
    for start in ("Layout:", "Sequence:", "Charge:", "DXF written", "Simulated PPV"):
        assert any(line.startswith(start) for line in lines), start


EXAMPLE_7 = pathlib.Path(__file__).resolve().parents[2] / "examples" / "07-heading-niosh" / "heading_niosh.py"


def test_heading_niosh_example(tmp_path, monkeypatch, capsys):
    pytest.importorskip("ezdxf")
    monkeypatch.setattr(sys, "argv", [str(EXAMPLE_7), str(tmp_path)])
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # the paper's section is covered and uncrushed: no warning at all
        runpy.run_path(str(EXAMPLE_7), run_name="__main__")
    assert (tmp_path / "face.dxf").is_file()
    assert (tmp_path / "face.png").is_file()  # matplotlib is in the test environment
    lines = capsys.readouterr().out.splitlines()
    for start in ("ANFO:", "Damage radius", "Contour:", "Section:", "Holes by zone:", "Total",
                  "HJ (p. 6) report 40 holes excluding the cut; this rule gives ", "Sequence:", "Charge",
                  "DXF written", "Plot written", "Stoping in rows:"):
        assert any(line.startswith(start) for line in lines), start
    # the README quotes these counts on the paper's section: 56 with the grid, 52 with rows (5 fill instead of 14)
    assert "HJ (p. 6) report 40 holes excluding the cut; this rule gives 56" in lines
    assert any(line.startswith("Stoping in rows: 52 holes excluding the cut (5 fill instead of 14)") for line in lines)


EXAMPLE_8 = pathlib.Path(__file__).resolve().parents[2] / "examples" / "08-validation" / "run.py"


def test_validation_example(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", [str(EXAMPLE_8), str(tmp_path)])
    runpy.run_path(str(EXAMPLE_8), run_name="__main__")  # ends in assert: every case within its tolerance
    lines = capsys.readouterr().out.splitlines()
    assert "92 comparisons, 0 outside tolerance" in lines  # the README quotes 92
    assert len((tmp_path / "validation.csv").read_text(encoding="utf-8").splitlines()) == 93
