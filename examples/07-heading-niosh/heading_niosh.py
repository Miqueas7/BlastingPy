"""Underground drift face end to end, after Hustrulid & Johnson (2008), NIOSH (HJ): pressures -> damage radius ->
contour spacing -> layout -> delays by rings -> charge -> DXF and plot.

Usage: python heading_niosh.py [output_directory]   (default: a temporary folder; the DXF and the PNG go there)
Needs the extra dxf (pip install "blastingpy[dxf]"); the plot is drawn only if matplotlib is installed (extra viz).
The drift section (HJ Fig. 1, p. 2: 4.5 m wide, 4.0 m walls and a segmental crown with a 0.5 m rise) and the damage
radii by zone are the paper's; the explosives, rock strengths and delays below are invented for the illustration
(no product data).
"""

import importlib.util
import pathlib
import sys
import tempfile

from blastingpy import heading

out = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp())
out.mkdir(parents=True, exist_ok=True)

# 1. Pressures of an invented ANFO (820 kg/m3, 3.9 km/s): explosion pressure Pe = rho D^2 / 8, detonation Pd = 2 Pe.
pe = heading.explosion_pressure(density_kg_m3=820.0, vod_km_s=3.9)
pd_ = heading.detonation_pressure(density_kg_m3=820.0, vod_km_s=3.9)
print(f"ANFO: explosion pressure {pe['pressure_mpa']:.0f} MPa, detonation pressure {pd_['pressure_mpa']:.0f} MPa "
      f"({pe['source']})")

# 2. Damage radius by the three methods side by side (38 mm holes, 2650 kg/m3 rock). They are different methods:
#    nothing here picks one. The inputs are the paper's example (emulsion 1150 kg/m3, 3150 MPa; ANFO 1550 MPa).
rd = heading.damage_radius_methods(hole_diameter_mm=38, rock_density_kg_m3=2650, k_b=25, explosive_density_kg_m3=1150,
                                   weight_strength_anfo=0.88, explosive_pressure_mpa=3150, anfo_pressure_mpa=1550)
print("\nDamage radius Rd (m):")
print(rd[["rd_m", "rd_over_rh", "verification"]].round(2).to_string())

# 3. Contour: decoupled charge (22 mm in a 45 mm hole, 1000 kg/m3, 4 km/s), invented 10 MPa tensile, 200 MPa UCS.
wall = heading.wall_pressure(hole_diameter_mm=45, charge_diameter_mm=22, density_kg_m3=1000.0, vod_km_s=4.0)
cs = heading.contour_spacing(hole_diameter_mm=45, tensile_strength_mpa=10.0,
                             wall_pressure_mpa=wall["wall_pressure_mpa"], ucs_mpa=200.0)
print(f"\nContour: wall pressure {wall['wall_pressure_mpa']:.0f} MPa, spacing {cs['spacing_m']:.2f} m "
      f"(maximum {cs['max_spacing_m']:.2f} m)")

# 4. Layout by zones in the paper's section, with the damage radii the paper uses by zone. The crown is one circular
#    arc through the wall tops and the apex: 4.5 m total height at the axis, 0.5 m rise, so 4.0 m walls.
outline = heading.section(4.5, 4.5, shape="segmental", rise_m=0.5)
cut = {"center": (0.0, 1.4), "relief_diameter_mm": 102.0, "squares_m": [0.3, 0.55, 0.9, 1.4]}
holes = heading.layout(outline, hole_diameter_mm=45, buffer_rd_m=0.5, buffer_spacing_m=0.7, lifter_rd_m=0.7,
                       lifter_spacing_m=1.0, stoping_rd_m=0.5, cut=cut)
counts = holes.groupby("zone").size().reindex(heading.ZONES)
print(f"\nSection: 4.5 m wide, 4.0 m walls, segmental crown with a 0.5 m rise, {holes.attrs['area_m2']:.1f} m2")
print("Holes by zone: " + ", ".join(f"{z} {n}" for z, n in counts.items()))
print(f"Total {len(holes)} holes ({int(holes['fill'].sum())} stoping holes added to close gaps), "
      f"coverage {holes.attrs['coverage']:.3f}")
# HJ count the holes without the cut (p. 6: 24 by Holmberg 1982, 40 by gas pressure): compare like with like.
n = int((~holes["zone"].isin(["relief", "cut"])).sum())
print(f"HJ (p. 6) report 40 holes excluding the cut; this rule gives {n}")
# 0.3.1: the same face with the stoping holes in rows parallel to the buffer instead of the grid.
rows = heading.layout(outline, hole_diameter_mm=45, buffer_rd_m=0.5, buffer_spacing_m=0.7, lifter_rd_m=0.7,
                      lifter_spacing_m=1.0, stoping_rd_m=0.5, cut=cut, stoping="rows")
n_rows = int((~rows["zone"].isin(["relief", "cut"])).sum())
print(f"Stoping in rows: {n_rows} holes excluding the cut ({int(rows['fill'].sum())} fill instead of "
      f"{int(holes['fill'].sum())}), coverage {rows.attrs['coverage']:.3f}")

# 5. Delays: half-second steps by rings, from the cut outward, as in the paper (p. 5). The times are yours.
holes = heading.sequence(holes, delays_s={"cut": [0.0, 0.5, 1.0, 1.5], "stoping": [2.0, 2.5, 3.0], "buffer": [3.5],
                                          "contour": [4.0], "lifter": [4.5]})
print(f"\nSequence: {holes['delay_s'].nunique()} different times, the last at {holes['delay_s'].max():.1f} s")

# 6. Charge by zone: invented ANFO in the stoping, an invented emulsion in the lifters, the decoupled charge in the
#    contour, and a wall-pressure check against the UCS.
anfo = {"charge_length_m": 2.0, "charge_diameter_mm": 45.0, "explosive_density_kg_m3": 820.0, "vod_km_s": 3.9}
emulsion = {"charge_length_m": 2.0, "charge_diameter_mm": 45.0, "explosive_density_kg_m3": 1150.0, "vod_km_s": 5.0}
contour = {"charge_length_m": 2.0, "charge_diameter_mm": 22.0, "explosive_density_kg_m3": 1000.0, "vod_km_s": 4.0}
holes = heading.charge(holes, hole_length_m=2.4, advance_m=2.2, rock_ucs_mpa=200.0,
                       charges={"cut": anfo, "stoping": anfo, "buffer": anfo, "contour": contour, "lifter": emulsion})
print(f"Charge {holes.attrs['total_charge_kg']:.1f} kg, powder factor {holes.attrs['powder_factor_kg_m3']:.2f} kg/m3, "
      f"maximum per delay {holes.attrs['max_charge_per_delay_kg']:.1f} kg")

# 7. DXF: section, holes by zone, labels, tie-in by delay and damage circles.
heading.to_dxf(holes, out / "face.dxf", damage_circles=True)
print(f"DXF written to {out / 'face.dxf'}")

# 8. Plot of the face (holes by zone, damage circles, last cut square), only if matplotlib is installed.
if importlib.util.find_spec("matplotlib"):
    import matplotlib

    matplotlib.use("Agg")  # file only, no window
    import matplotlib.pyplot as plt

    from blastingpy import plotting

    ax = plotting.plot_heading(holes)
    ax.figure.savefig(out / "face.png", dpi=150)
    plt.close(ax.figure)
    print(f"Plot written to {out / 'face.png'}")
