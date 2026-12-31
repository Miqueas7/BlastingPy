"""Example 8 - Validation of BlastingPy against values printed in published sources.

Each case compares a BlastingPy result with a number (table, worked example or
figure label) printed in a published document. No reference value was computed
with BlastingPy. The tolerance is absolute, in the unit of the case: half a unit
of the last printed digit, or the stated reading tolerance for values read from
a figure.

Prints the table and saves it to `validation.csv` if a folder is given:
`python run.py out/`. It ends in `assert`: if it runs without errors, every case
is within its tolerance.
"""
import csv
import math
import sys
import warnings
from pathlib import Path

import pandas as pd

from blastingpy import airblast, attenuation, criteria, flyrock, heading, io, nearfield, pattern, units, waveform
from blastingpy.events import read_events

HERE = Path(__file__).parent
FT, LB, INCH = 0.3048, 0.45359237, 25.4  # m, kg, mm
PSI = 6894.757  # Pa

cases = []


def record(module, case, source, published, value, tol):
    cases.append({"module": module, "case": case, "source": source, "published": published,
                  "blastingpy": float(value), "error": abs(float(value) - published), "tolerance": tol})


def attenuation_cases():
    csv_path = HERE / "data" / "bivdep_example.csv"
    data = pd.read_csv(csv_path, comment="#")
    imperial = data.rename(columns={"distance_ft": "distance_m", "charge_lb": "charge_kg", "ppv_in_s": "ppv_mm_s"})
    f = attenuation.fit(imperial, "sqrt")  # the fit is unit agnostic: here ft, lb, in/s
    src = "OSMRE BIVDEP (2019), PDF p. 14"
    record("attenuation", "184 events, K median [in/s]", src, 37.18, f.k, 0.005)
    record("attenuation", "184 events, K 2-sigma [in/s]", src, 112.57, f.k_upper, 0.005)
    record("attenuation", "184 events, beta", src, 1.16, f.beta, 0.005)
    record("attenuation", "184 events, R^2", src, 0.8328, f.r_squared, 5e-5)
    events = read_events(data, columns={"distance_m": "distance_ft", "charge_kg": "charge_lb",
                                        "ppv_mm_s": "ppv_in_s"}, units="imperial", ppv_kind="component_max")
    g = attenuation.fit(events, "sqrt")
    src = "OSMRE BIVDEP (2019), PDF pp. 19-22"
    record("attenuation", "184 events in SI, K median [mm/s]", src, 376.79, g.k, 0.005)
    record("attenuation", "184 events in SI, K 2-sigma [mm/s]", src, 1140.73, g.k_upper, 0.005)

    src = "USBM Bulletin 656, p. 71"
    for dist_ft, sd, charge_lb in [(500, 20, 625), (500, 50, 100), (1000, 20, 2500), (1000, 50, 400)]:
        beta = 1.6  # square-root law in in/s and ft, lb that gives 2 in/s at the scaled distance sd
        law = attenuation.make_site_law(attenuation.Law.SquareRoot,
                                        units.convert_k_to_si(2.0 * sd ** beta, beta, 0.5), beta)
        w = attenuation.max_charge(law, dist_ft * FT, 2 * INCH, attenuation.Level.Median).value
        record("attenuation", f"charge at {dist_ft} ft, SD {sd} [lb]", src, charge_lb, w / LB, 0.5)
    record("attenuation", "cube-root SD, 500 ft, 100 lb", "USBM Bulletin 656, p. 72", 108,
           units.scaled_distance(500, 100, 1 / 3), 0.5)


def criteria_cases():
    def limit(profile, criterion, freq_hz):
        ev = pd.DataFrame([{"ppv_mm_s": 1.0, "ppv_kind": "component_max", "frequency_hz": freq_hz}])
        return criteria.evaluate(ev, profile, criterion).iloc[0].limit_mm_s

    usbm, bs, din = "USBM-RI8507-1980", "BS-7385-2-1993", "DIN-4150-3-2016"
    for case, profile, criterion, freq, published, unit_mm_s, tol, src in [
        ("drywall below 40 Hz [in/s]", usbm, "table-13-drywall", 10, 0.75, INCH, 0.005, "RI 8507, Table 13, p. 59"),
        ("plaster below 40 Hz [in/s]", usbm, "table-13-plaster", 10, 0.50, INCH, 0.005, "RI 8507, Table 13, p. 59"),
        ("drywall at 40 Hz or more [in/s]", usbm, "table-13-drywall", 40, 2.0, INCH, 0.05,
         "RI 8507, Table 13, p. 59"),
        ("appendix B, drywall plateau [in/s]", usbm, "appendix-b-drywall", 10, 0.75, INCH, 0.005,
         "RI 8507, Fig. B-1, pp. 73-74"),
        ("BS line 2 at 15 Hz [mm/s]", bs, "line-2", 15, 20, 1, 0.5, "Malam, Table 4 and Fig. 9, p. 145"),
        ("BS line 2 at 40 Hz [mm/s]", bs, "line-2", 40, 50, 1, 0.5, "Malam, Table 4 and Fig. 9, p. 145"),
        ("DIN line 2 at 50 Hz [mm/s]", din, "line-2", 50, 15, 1, 0.5, "Miller, Fig. 1a, p. 282"),
        ("DIN line 3 at 100 Hz [mm/s]", din, "line-3", 100, 10, 1, 0.5, "Miller, Fig. 1a, p. 282"),
    ]:
        record("criteria", case, src, published, limit(profile, criterion, freq) / unit_mm_s, tol)
    for dist_ft, published in [(300, 1.25), (5000, 1.00), (5001, 0.75)]:
        ev = pd.DataFrame([{"ppv_mm_s": 1.0, "ppv_kind": "component_max", "distance_m": dist_ft * FT}])
        o = criteria.evaluate(ev, "OSMRE-30CFR816.67", "distance-table").iloc[0]
        record("criteria", f"distance table at {dist_ft} ft [in/s]", "30 CFR 816.67(d)(2), pp. 308-309",
               published, o.limit_mm_s / INCH, 0.005)


def waveform_cases():
    src = "Instantel Blastware manual, Fig. 24, p. 4-9"
    # Tolerance: one unit of the last digit (the inputs are printed rounded). Row 5 is an erratum (see README).
    for row, t, v, lon, published in [(1, -.34, -.33, .14, .494), (2, .38, -.47, .38, .714),
                                      (3, .29, -.31, .51, .663), (4, -.53, .23, -.31, .655),
                                      (6, -.23, -.16, -.15, .318)]:
        rec = io.from_arrays({"transverse": [t, 0.0], "vertical": [v, 0.0], "longitudinal": [lon, 0.0]}, 1024,
                             units={"geophone": "mm/s", "mic": "Pa"})
        record("waveform", f"peak vector sum, row {row}", src, published, waveform.analyze(rec).pvs_mm_s, 0.001)


def airblast_cases():
    src = "RI 8485, Table B-1, p. 84"
    for eq, k, beta in [("coal-highwall/0.1Hz", 0.162, 0.794), ("coal-highwall/c-slow", 0.015, 0.885),
                        ("coal-parting/0.1Hz", 169, 1.623), ("quarry/0.1Hz", 0.246, 0.711)]:
        e = airblast.published("USBM-RI8485/" + eq)
        record("airblast", f"{eq}, K [psi]", src, k, e.k_original, 0.0005 if k < 1 else 0.5)
        record("airblast", f"{eq}, beta", src, beta, e.beta, 0.0005)
    hi_si = airblast.published("USBM-RI8485/coal-highwall/c-slow").scaled_distance_range_si[1]
    record("airblast", "coal highwall C-slow, end of line [ft/lb^1/3]", "RI 8485, Fig. B-1, p. 78 (read)",
           350, hi_si / (FT / LB ** (1 / 3)), 0.05 * 350)
    src = "OSMRE BLEP v2.0, analysis sheet, PDF p. 39"
    for eq, sd, published in [("highwall", 214, 118), ("highwall", 188, 119), ("parting", 214, 140),
                              ("parting", 171, 143)]:
        w = 100.0  # lb; any charge gives the same level at a fixed scaled distance
        p = airblast.predict_published("OSMRE-BLEP/" + eq, sd * w ** (1 / 3) * FT, w * LB).value
        record("airblast", f"{eq}, SD {sd} [dB]", src, published, airblast.to_db(p), 0.5)
    for psi, db, src in [(0.0015, 114, "RI 8485, p. 4"), (0.030, 140, "RI 8485, p. 60")]:
        record("airblast", f"{psi} psi [dB]", src, db, airblast.to_db(psi * PSI), 0.5)
    for system, db in [("0.1Hz", 134), ("2Hz", 133), ("6Hz", 129), ("c-slow", 105)]:
        record("airblast", f"limit, {system} [dB]", "RI 8485, p. 66", db,
               airblast.limit_db("USBM-RI8485-1980", system=system).level_db, 0.5)


def flyrock_cases():
    rm = "Richards & Moore (in Moore 2005)"
    for case, src, published, value, tol in [
        ("face burst, granite, B 2.6 m [m]", "Table 1, p. 25", 140, flyrock.rm_face_burst(27, 11, 2.6), 0.5),
        ("minimum stemming, 38.8 kg/m, 50 m [m]", "p. 28", 4.3, flyrock.rm_min_confinement(13.5, 38.8, 50), 0.05),
    ]:
        record("flyrock", case, f"{rm}, {src}", published, value, tol)
    for angle, published in [(5, 17), (10, 33), (20, 62), (25, 74), (40, 95)]:
        record("flyrock", f"stemming ejection, {angle} deg [m]", f"{rm}, Table 4, p. 30", published,
               flyrock.rm_stemming_ejection(27, 11, 3.0, angle), 0.5)
    record("flyrock", "SH for 95 m range, sulphide [m]", "Moore & Richards (2005), p. 5", 3.2,
           flyrock.rm_min_confinement(17.2, 24.6, 95), 0.05)
    src = "Moore & Richards (2005)"
    record("flyrock", "launch velocity, 95 m at 45 deg [m/s]", f"{src}, p. 11", 30.5,
           flyrock.velocity_for_range(95, 45), 0.05)
    for r, angle, h, page, published, tol in [(50, 45, 10, "Table 4, p. 13", 36, 0.5),
                                              (95, 75, 10, "Table 2, p. 11", 92, 0.5),
                                              (95, 75, 30, "Table 2, p. 11", 86, 0.5),
                                              (95, 75, 80, "Table 2, p. 11", 62, 0.5)]:
        v = flyrock.velocity_for_range(r, angle)
        record("flyrock", f"range {r} m, {angle} deg, to {h} m up [m]", f"{src}, {page}", published,
               flyrock.range_to_height(v, angle, h), tol)
    for mass, published in [(24.6, 4.6), (19.7, 4.1)]:
        record("flyrock", f"minimum stemming, {mass} kg/m, 50 m [m]", f"{src}, Table 8, p. 17", published,
               flyrock.rm_min_confinement(20, mass, 50), 0.05)
    record("flyrock", "linear charge, 203 mm, 1200 kg/m3 [kg/m]", f"{rm}, Table 1", 38.8,
           flyrock.linear_charge(203, 1200), 0.05)


def nearfield_cases():
    src = "Iverson et al. (2008), NIOSH, PDF p. 9"
    h = (700, 0.7, 1.5, 1.0, -1.5, 1.5)  # K, alpha, beta, kg/m, column ends (m)
    record("nearfield", "mean distance, r 2 m [m]", src, 2.174, nearfield.hp_mean_distance(-1.5, 1.5, 2, 0), 0.0005)
    record("nearfield", "NIOSH model, r 2 m [mm/s]", src, 471, nearfield.hp_niosh(*h, 2, 0), 0.5)
    record("nearfield", "NIOSH model, r 0.5 m [mm/s]", src, 1650, nearfield.hp_niosh(*h, 0.5, 0), 5)
    # Tolerances above half a unit: the source prints its inputs (r, T, E) rounded.
    src = "Onederra & Esen (2004), Tables 4-11"
    for case, length, height, r, published, tol in [
        ("ln term, Table 7a", 4.98, 29, 17.3, -0.9129, 0.001),
        ("ln term, Table 7b", 4.98, 29, 0.047, 5.805081, 0.001),
        ("ln term, Table 11a", 10.62, 0.9, 2.04, 0.815842, 0.0005),
    ]:
        record("nearfield", case, src, published,
               math.log(nearfield.hp_term(length, 0, height, r, height / 2)), tol)
    src = "Onederra & Esen (2004), Table 1, p. 70"
    for t_mpa, vp, e_gpa, published in [(4.7, 3716, 9.6, 1819), (11.7, 5800, 80, 848), (15.8, 5180, 67, 1221),
                                        (19.3, 6103, 87, 1353)]:
        record("nearfield", f"critical PPV, T {t_mpa} MPa [mm/s]", src, published,
               nearfield.ppv_critical(t_mpa * 1e6, vp, e_gpa * 1e9), 1.0)


def pattern_cases():
    def konya(de_in, length_ft, sg_rock, sg_expl, initiation="delayed"):
        t = pattern.burden_methods(diameter_mm=de_in * INCH, bench_height_m=length_ft * FT,
                                   rock_density_kg_m3=sg_rock * 1000, explosive_density_kg_m3=sg_expl * 1000,
                                   initiation=initiation)
        return t.loc["konya"]

    src = "Konya & Walter, FHWA (1991)"
    r = konya(2.5, 20, 2.6, 1.3)
    record("pattern", "Ex. 6.2, burden [ft]", f"{src}, p. 111", 6.25, r.burden_m / FT, 0.005)
    for case, src_p, published, value in [("Ex. 6.4, stemming [ft]", "p. 115", 4.38, r.stemming_m),
                                          ("Ex. 6.5, subdrill [ft]", "p. 119", 1.88, r.subdrill_m)]:
        record("pattern", case, f"{src}, {src_p}", published, value / FT, 0.005)
    # Examples 7.1-7.4 give B = 8 ft: 4 in charge with SGe / SGr = 0.25
    for ex, page, length, init, published, tol in [
        ("7.1", 159, 15, "instantaneous", 10.33, 0.005), ("7.2", 160, 33, "instantaneous", 16, 0.5),
        ("7.3", 161, 12, "delayed", 8.5, 0.05), ("7.4", 162, 35, "delayed", 11.2, 0.05)]:
        r = konya(4, length, 3.2, 0.8, init)
        record("pattern", f"Ex. {ex}, spacing [ft]", f"{src}, p. {page}", published, r.spacing_m / FT, tol)
    for de, published in [(1, 2.19), (3, 6.58), (5, 10.96)]:
        record("pattern", f"Problem 6-1, {de} in, burden [ft]", f"{src}, p. 407", published,
               konya(de, 16, 2.6, 0.9).burden_m / FT, 0.005)
    ash = pattern.burden_methods(diameter_mm=7.25 * INCH, bench_height_m=30 * FT, rock_density_kg_m3=2700,
                                 explosive_density_kg_m3=850, initiation="instantaneous",
                                 explosive_class="low_density").loc["ash"]
    src = "USBM IC 8550, Table 4, PDF p. 21"
    record("pattern", "Ash, 7.25 in, burden [ft]", src, 15, ash.burden_m / FT, 0.5)
    record("pattern", "Ash, 7.25 in, stemming [ft]", src, 11, ash.stemming_m / FT, 0.5)


def heading_cases():
    hj = "Hustrulid & Johnson (2008), NIOSH"
    record("heading", "explosion pressure, ANFO [MPa]", f"{hj}, PDF p. 7", 1560,
           heading.explosion_pressure(density_kg_m3=820, vod_km_s=3.9)["pressure_mpa"], 5)
    for case, page, method, published, kwargs in [
        ("damage radius, ANFO, Ash [m]", 11, "ash", 0.48,
         dict(k_b=25, explosive_density_kg_m3=820, weight_strength_anfo=1, explosive_pressure_mpa=1550)),
        ("damage radius, s 0.88, energy [m]", 12, "energy", 0.53,
         dict(explosive_density_kg_m3=1150, weight_strength_anfo=0.88, explosive_pressure_mpa=3150)),
        ("damage radius, s 0.88, pressure [m]", 12, "pressure", 0.68,
         dict(explosive_density_kg_m3=1150, weight_strength_anfo=0.88, explosive_pressure_mpa=3150)),
    ]:
        t = heading.damage_radius_methods(hole_diameter_mm=38, rock_density_kg_m3=2650, anfo_pressure_mpa=1550,
                                          **kwargs)
        record("heading", case, f"{hj}, PDF p. {page}", published, t.loc[method, "rd_m"], 0.005)
    src = "Hustrulid (2007), PDF pp. 22-23"
    for name, density, vod, published in [("Kleen Cut C", 920, 4.268, 321), ("Kleen Cut E", 580, 2.805, 115),
                                          ("Kleen Cut U", 760, 2.805, 130)]:
        pw = heading.wall_pressure(hole_diameter_mm=50.8, charge_diameter_mm=28.7, density_kg_m3=density,
                                   vod_km_s=vod)["wall_pressure_mpa"]
        record("heading", f"wall pressure, {name} [MPa]", src, published, pw, 0.5)
    record("heading", "contour spacing, Pw 115 MPa [m]", "Hustrulid (2007), PDF pp. 23-24", 1.48,
           heading.contour_spacing(hole_diameter_mm=50.8, tensile_strength_mpa=4.1,
                                   wall_pressure_mpa=115)["spacing_m"], 0.005)


with warnings.catch_warnings():
    warnings.simplefilter("ignore", UserWarning)
    for run in (attenuation_cases, criteria_cases, waveform_cases, airblast_cases, flyrock_cases,
                nearfield_cases, pattern_cases, heading_cases):
        run()

print(f"{'module':12s} {'case':46s} {'published':>10s} {'BlastingPy':>11s} {'error':>9s} {'tol':>8s}  source")
for c in cases:
    print(f"{c['module']:12s} {c['case']:46s} {c['published']:10g} {c['blastingpy']:11.6g} "
          f"{c['error']:9.2g} {c['tolerance']:8.2g}  {c['source']}")
failed = [c for c in cases if not c["error"] <= c["tolerance"] * (1 + 1e-9)]  # half a unit, inclusive
print(f"\n{len(cases)} comparisons, {len(failed)} outside tolerance")

if len(sys.argv) > 1:
    out_dir = HERE / sys.argv[1]
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "validation.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(cases[0]))
        w.writeheader()
        w.writerows(cases)

assert not failed, failed
print("OK: every case is within its tolerance")
