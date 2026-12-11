"""Cross-peak assignment table for Data/Aachmann_HSQC, transcribed from the slide labels
(FucoidanHSQCoverview.pdf, one slide per spectrum).

Writes Data/Aachmann_HSQC/assignments_from_slides.csv (or the path given as the first argument).

Each entry: label -> (1H, 13C, flag, note). The (1H, 13C) given here is the picked
local maximum chosen for the label, or a position estimated from the slide when no
peak was picked there; every position is refined to the matrix maximum within
+-SNAP_H / +-SNAP_C of it.

Columns: spectrum, label (as on the slide; * kept), residue, residue_structure (from the
slide legend; for spectrum 9 from the drawn structures, whose letters differ from the
other slides), position (1-5), starred, H_ppm, C_ppm (grid point of the maximum),
rel_intensity (to the spectrum maximum), flag, note.

flag:
  shared     the label shares one maximum with other labels (overlapping contours)
  manual     no picked local maximum; position estimated from the slide and refined
  uncertain  the slide label or the peak it points to is ambiguous; see note
Unflagged rows are labels matched to a separate local maximum.

Positions were transcribed by eye from the slide images and checked by overlaying them on
the matrix contours. They are not the authors' assignment tables.
"""
import os, sys
import numpy as np
import pandas as pd
from utils import read_hsqc_matrix

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Data", "Aachmann_HSQC")
SNAP_H, SNAP_C = 0.012, 0.2

RESIDUES = {
    "default": {
        "A": "3)-α-L-Fuc2,4S", "B": "3)-α-L-Fuc2S-(1-4)-", "C": "3)-α-L-Fuc2S-(1-",
        "D": "L-Fuc2,4S-(1-", "E": "L-Fuc4S-(1-", "F": "2)-α-L-Fuc4S-(1-",
        "G": "L-Fuc3,4S-(1-", "H": "L-Fuc2,4S-(1-", "I": "3)-α-L-Fuc2,4S-(1-",
        "J": "L-Fuc4S-(1-", "K": "L-Fuc4S-(1-", "L": "L-Fuc4S-(1-",
        "M": "3)-α-L-Fuc2S", "N": "L-Fuc2,4S-(1-",
    },
    "6_mono": {"A": "α-L-Fuc2,4S", "β": "β-L-Fuc2,4S"},
    # Spectrum 9: residues read from the structures drawn on the slide; letters differ
    # from the other slides.
    "9_tetra_tetra_mono": {
        "A": "3)-L-Fuc2,4S (reducing end, tetramer 1)", "B": "3)-α-L-Fuc2,4S-(1-",
        "C": "2,3)-α-L-Fuc4S-(1-", "D": "L-Fuc3S-(1-",
        "E": "3)-L-Fuc2,4S (reducing end, tetramer 2)", "F": "3)-α-L-Fuc2S-(1-",
        "G": "2,3)-α-L-Fuc4S-(1-", "H": "L-Fuc3S-(1-",
        "α": "α-L-Fuc2,4S (monomer)", "β": "β-L-Fuc2,4S (monomer)",
    },
}

S, M, U = "shared", "manual", "uncertain"
A = {
    "1_tetra_tetra": {
        "A1": (5.527, 92.79), "A2": (4.519, 78.02), "A3": (4.324, 75.91), "A3*": (4.392, 76.14),
        "A4": (4.90, 82.8, M, "no picked peak; slide contour next to G4"),
        "A4*": (4.92, 83.0, M, "no picked peak; small contour on slide"),
        "A5": (4.353, 69.34),
        "B1": (5.458, 101.11), "B2": (4.607, 77.78), "B3": (4.343, 80.48), "B4": (4.158, 82.82),
        "B5": (4.343, 72.15),
        "C1": (5.351, 100.65), "C2": (4.539, 77.19), "C3": (4.353, 74.50), "C4": (4.079, 70.98),
        "C5": (4.294, 70.39),
        "D1": (5.292, 101.00), "D2": (4.412, 78.13), "D3": (4.314, 68.99),
        "D4": (4.666, 84.11, S, "same contour as F4 on the slide"), "D5": (4.422, 68.99),
        "E1": (5.46, 102.0, M, "shoulder of B1, not resolved as a separate maximum"),
        "E2": (3.845, 72.27), "E3": (4.128, 70.98), "E4": (4.637, 83.88),
        "E5": (4.63, 69.2, M, "no picked peak; next to F5"),
        "F1": (5.263, 94.90), "F2": (3.942, 75.55), "F3": (4.197, 69.81),
        "F4": (4.666, 84.11, S, "same contour as D4 on the slide"), "F5": (4.598, 68.87),
        "G1": (5.165, 99.12), "G2": (4.001, 68.64), "G3": (4.666, 77.90), "G4": (4.891, 81.77),
        "G5": (4.461, 69.22),
    },
    "2_tetra": {
        "A1": (5.517, 92.81), "A2": (4.510, 78.17), "A3*": (4.382, 76.12), "A4*": (4.911, 83.00),
        "A5": (4.343, 69.39),
        "B1": (5.449, 101.15), "B2": (4.588, 77.73), "B3": (4.334, 80.51), "B4": (4.148, 82.86),
        "B5": (4.334, 72.17),
        "D1": (5.282, 101.00), "D2": (4.402, 78.03), "D3": (4.285, 68.95),
        "D5": (4.412, 69.10),
        "E1": (5.46, 102.0, M, "shoulder of B1, not resolved as a separate maximum"),
        "E2": (3.845, 72.32), "E3": (4.128, 71.00), "E4": (4.627, 83.88), "E5": (4.607, 69.24, U, "broad contour"),
    },
    "3_tri": {
        "A1": (5.517, 92.79), "A2": (4.500, 77.90), "A3": (4.314, 76.14), "A4": (4.901, 82.82),
        "A5": (4.343, 69.22),
        "C1": (5.341, 100.88), "C2": (4.500, 77.08), "C3": (4.334, 74.97), "C4": (4.050, 71.10),
        "C5": (4.285, 70.16),
        "H1": (5.341, 95.96), "H2": (4.431, 77.78), "H3": (4.206, 69.10), "H4": (4.676, 83.76),
        "H5": (4.588, 68.75),
    },
    "4_tri": {
        "A1": (5.537, 92.96), "A2": (4.529, 77.59, S, "A2 and I2 overlap; one maximum"),
        "A3": (4.373, 76.12), "A4": (4.901, 82.86), "A5": (4.363, 69.24),
        "I1": (5.439, 100.57), "I2": (4.529, 77.59, S, "A2 and I2 overlap; one maximum"),
        "I3": (4.519, 74.81), "I4": (4.842, 82.12), "I5": (4.412, 70.27),
        "J1": (5.155, 99.98), "J2": (3.776, 71.29), "J3": (4.050, 71.59), "J4": (4.627, 83.88),
        "J5": (4.578, 69.24),
    },
    "5_di": {
        "A1": (5.517, 93.26), "A2": (4.490, 76.02), "A3": (4.187, 74.85), "A4": (4.823, 81.77),
        "A5": (4.334, 68.52),
        "J1": (5.136, 100.06), "J2": (3.766, 71.21), "J3": (3.991, 71.57), "J4": (4.607, 83.53),
        "J5": (4.539, 69.34),
    },
    "6_mono": {
        "A1": (5.488, 93.02), "A2": (4.382, 78.13), "A3": (4.099, 69.22), "A4": (4.656, 83.41),
        "A5": (4.353, 68.28),
        "β1": (4.705, 97.48), "β2": (4.187, 82.59),
        "β3": (3.91, 73.5, M, "not resolved from β5 as a separate maximum"),
        "β4": (4.578, 82.71), "β5": (3.923, 72.97),
    },
    "7_tetra": {
        "A1": (5.507, 92.91), "A2": (4.500, 77.66, S, "A2 and C2 overlap; one maximum"),
        "A3": (4.314, 76.26), "A4": (4.881, 83.06), "A5": (4.343, 69.34),
        "C1": (5.331, 101.00), "C2": (4.500, 77.66, S, "A2 and C2 overlap; one maximum"),
        "C3": (4.353, 74.38), "C4": (4.050, 70.86), "C5": (4.285, 70.28),
        "F1": (5.233, 94.78), "F2": (3.913, 76.26), "F3": (4.167, 70.04), "F4": (4.666, 84.11),
        "F5": (4.568, 68.87),
        "K1": (5.077, 99.71), "K2": (3.845, 70.75), "K3": (4.021, 71.21), "K4": (4.607, 83.53),
        "K5": (4.441, 69.10),
    },
    "8_tri": {
        "A1": (5.507, 93.01), "A2": (4.487, 77.77), "A3": (4.315, 76.49), "A4": (4.878, 83.17),
        "A5": (4.325, 69.10),
        "C1": (5.326, 100.98), "C2": (4.49, 77.2, M, "no picked peak; contour joined to A2 on the slide"),
        "C3": (4.344, 74.61), "C4": (4.048, 71.33), "C5": (4.277, 70.39),
        "L1": (5.030, 97.93), "L2": (3.800, 71.09), "L3": (4.020, 71.45), "L4": (4.601, 83.75),
        "L5": (4.535, 69.10),
    },
    "9_tetra_tetra_mono": {
        "A1": (5.513, 92.89, S, "slide label A1/E1; one maximum"),
        "E1": (5.513, 92.89, S, "slide label A1/E1; one maximum"),
        "α1": (5.490, 93.01, "", "separate maximum next to A1/E1; matches α-A1 in 6_mono"),
        "B1": (5.384, 100.98), "C1": (5.408, 97.11), "D1": (5.302, 98.40), "F1": (5.337, 100.86),
        "G1": (5.255, 94.89), "H1": (5.126, 99.10), "β1": (4.715, 97.46),
        "A2": (4.504, 77.89, S, "A2, B2, E2, F2 point into one cluster"),
        "B2": (4.504, 77.89, S, "A2, B2, E2, F2 point into one cluster"),
        "E2": (4.504, 77.89, S, "A2, B2, E2, F2 point into one cluster"),
        "F2": (4.504, 77.89, S, "A2, B2, E2, F2 point into one cluster"),
        "C2": (3.940, 74.96, S, "C2 and G2 overlap"), "G2": (3.940, 74.96, S, "C2 and G2 overlap"),
        "D2": (3.964, 68.63, S, "D2 and H2 overlap"), "H2": (3.964, 68.63, S, "D2 and H2 overlap"),
        "α2": (4.398, 78.24), "β2": (4.187, 82.58),
        "A3": (4.316, 76.84), "B3": (4.422, 74.14),
        "C3": (4.410, 69.57, U, "points into the crowded 69-70 ppm cluster"),
        "D3": (4.609, 80.59, S, "D3 and H3 overlap"), "H3": (4.609, 80.59, S, "D3 and H3 overlap"),
        "E3": (4.328, 76.13), "F3": (4.363, 74.49), "G3": (4.199, 69.92), "α3": (4.105, 69.10),
        "β3": (3.917, 73.44),
        "A4": (4.903, 82.81), "B4": (4.915, 81.52),
        "C4": (4.680, 84.10, S, "C4 and G4 overlap"), "G4": (4.680, 84.10, S, "C4 and G4 overlap"),
        "D4": (4.163, 72.73, S, "D4 and H4 overlap"), "H4": (4.163, 72.73, S, "D4 and H4 overlap"),
        "E4": (4.88, 82.8, U, "slide line ends next to A4"), "F4": (4.058, 71.09),
        "α4": (4.668, 83.40), "β4": (4.586, 82.70),
        "A5": (4.339, 69.22, S, "A5, D5, E5, H5 point into one cluster"),
        "D5": (4.339, 69.22, S, "A5, D5, E5, H5 point into one cluster"),
        "E5": (4.339, 69.22, S, "A5, D5, E5, H5 point into one cluster"),
        "H5": (4.339, 69.22, S, "A5, D5, E5, H5 point into one cluster"),
        "B5": (4.351, 70.39), "C5": (4.42, 69.9, U, "points into the crowded 69-70 ppm cluster"),
        "F5": (4.292, 70.39), "G5": (4.586, 68.87),
        "α5": (4.363, 68.28, U, "labelled α4 on the slide (second α4 label); position matches α-A5 in 6_mono"),
        "β5": (3.929, 72.85),
    },
    "10_di": {
        "M1": (5.478, 93.24), "M2": (4.504, 76.25), "M3": (4.034, 75.78), "M4": (4.081, 71.56),
        "M5": (4.222, 68.75, S, "M5 and N3 overlap"),
        "N1": (5.349, 96.88), "N2": (4.457, 77.89), "N3": (4.222, 68.75, S, "M5 and N3 overlap"),
        "N4": (4.692, 83.63), "N5": (4.574, 68.98),
    },
}


def main():
    rows = []
    for spectrum, labels in A.items():
        c, h, z = read_hsqc_matrix(os.path.join(DATA, f"{spectrum}.csv"))
        names = RESIDUES.get(spectrum, RESIDUES["default"])
        for label, entry in labels.items():
            H0, C0 = entry[0], entry[1]
            flag = entry[2] if len(entry) > 2 else ""
            note = entry[3] if len(entry) > 3 else ""
            ci = np.where(np.abs(c - C0) <= SNAP_C)[0]
            hi = np.where(np.abs(h - H0) <= SNAP_H)[0]
            sub = z[np.ix_(ci, hi)]
            i, j = np.unravel_index(sub.argmax(), sub.shape)
            H, C, I = h[hi[j]], c[ci[i]], sub[i, j]
            residue = label.rstrip("*")[:-1]
            rows.append(dict(spectrum=spectrum, label=label, residue=residue,
                             residue_structure=names.get(residue, ""),
                             position=int(label.rstrip("*")[-1]), starred=label.endswith("*"),
                             H_ppm=round(float(H), 4), C_ppm=round(float(C), 3),
                             rel_intensity=round(float(I / z.max()), 4),
                             flag=flag, note=note))
    df = pd.DataFrame(rows)
    # Labels in one spectrum that landed on the same grid point.
    dup = df.duplicated(["spectrum", "H_ppm", "C_ppm"], keep=False)
    bad = df[dup & (df.flag != S)]
    if len(bad):
        print("UNFLAGGED COLLISIONS:\n", bad[["spectrum", "label", "H_ppm", "C_ppm", "flag"]])
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(DATA, "assignments_from_slides.csv")
    df.to_csv(out, index=False)
    print(df.groupby("spectrum", sort=False).agg(n=("label", "size"),
                                                 flagged=("flag", lambda f: (f != "").sum())))
    print("total", len(df), "flagged", (df.flag != "").sum())
    return df


if __name__ == "__main__":
    main()
