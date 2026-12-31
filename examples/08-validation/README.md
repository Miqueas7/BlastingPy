# Example 8 - Validation against published values

[English](README.md) | [Español](README.es.md)

## What it does

Compares 92 BlastingPy results with numbers printed in published sources
(tables, worked examples and figure labels) and prints the error of each one.
No reference value was computed with BlastingPy. Tolerances are absolute, in
the unit of the case.

| Cases | Reference | Tolerance |
|---|---|---|
| Site law fit of the 184 BIVDEP events (K, K 2-sigma, β, R²), in imperial and SI units | OSMRE BIVDEP (2019), PDF pp. 14 and 19-22 | half a unit of the last printed digit |
| Charge per delay from scaled distance, cube-root scaled distance | USBM Bulletin 656, pp. 71-72 | half a unit |
| Vibration limits at given frequencies and distances | RI 8507 Table 13 and Fig. B-1; BS 7385-2 (Malam, p. 145); DIN 4150-3 (Miller, p. 282); 30 CFR 816.67(d)(2) | half a unit |
| Peak vector sum, 5 rows | Instantel Blastware manual, Fig. 24, p. 4-9 | 0.001 (the inputs are printed rounded) |
| Airblast coefficients, predicted levels, psi to dB and limits | RI 8485 (Table B-1, pp. 4, 60, 66); OSMRE BLEP v2.0, PDF p. 39 | half a unit |
| End of the coal highwall C-slow line (SD 350 ft/lb^(1/3)) | RI 8485, Fig. B-1, p. 78 | 5 % (read from the figure) |
| Flyrock ranges, launch velocity, minimum stemming and linear charge | Richards & Moore (in Moore 2005), pp. 25-30; Moore & Richards (2005), pp. 5-17 | half a unit |
| Holmberg-Persson mean distance and PPV | Iverson et al. (2008), NIOSH, PDF p. 9 | half a unit ("≈1650": 5 mm/s) |
| Holmberg-Persson logarithmic term and critical PPV | Onederra & Esen (2004), Tables 1, 7 and 11 | 0.0005-0.001 and 1 mm/s (the source rounds its inputs) |
| Konya burden, stemming, subdrill and spacing; Ash for 7.25 in holes | Konya & Walter, FHWA (1991), pp. 111-119, 159-162, 407; USBM IC 8550, Table 4 | half a unit |
| Explosion pressure, damage radii, decoupled wall pressure, contour spacing | Hustrulid & Johnson (2008), NIOSH; Hustrulid (2007), PDF pp. 22-24 | half a unit (explosion pressure: 5 MPa) |

## Notes on the sources

- **Hustrulid & Johnson (2008), pp. 9-10.** The worked example prints αh 0.17,
  αe 0.56 and Pw 272 MPa. These are errata: its eqs. 12-13 multiply by υ,
  while eq. 11 (and Hustrulid 2007) divide by it. Computed correctly they are
  0.976, 0.746 and 248 MPa. BlastingPy follows eq. 11, so 272 MPa is not used
  as a reference; the wall pressure is checked against Hustrulid (2007).
- **Instantel, Fig. 24.** Row 5 prints 0.440; its own components give 0.438.
  It is left out.
- **RI 8485, Fig. B-1.** The range of each equation is read from the drawn
  line; for coal highwall C-slow it ends near SD 350 ft/lb^(1/3).

## Run it

```bash
pip install "blastingpy>=0.3.1"
python run.py          # prints the table and checks it
python run.py out/     # also saves out/validation.csv
```

It ends in `assert`: if it runs without errors, the 92 cases are within their
tolerance. `data/bivdep_example.csv` is the public OSMRE (BIVDEP) dataset.
