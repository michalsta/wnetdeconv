"""Overlay the slide assignments on the HSQC matrices of Data/Aachmann_HSQC.

For every spectrum in the assignment table (aachmann_assignments.py), draws the matrix
contours at 3, 6, 12, 25 and 50 % of the spectrum maximum and marks each assigned
cross-peak with its label, coloured by flag:
  red        no flag (label matched to its own local maximum)
  orange     shared
  green      manual
  magenta    uncertain

Writes ov_<spectrum>.png to the output folder.

Usage:
  python aachmann_overlays.py [assignments.csv] [output_dir]
Defaults: Data/Aachmann_HSQC/assignments_from_slides.csv, Results/Aachmann/assignment_overlays
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from utils import read_hsqc_matrix

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "Data", "Aachmann_HSQC")
CONTOUR_LEVELS = np.array([.03, .06, .12, .25, .5])
FLAG_COLOURS = {"": "red", "shared": "darkorange", "manual": "green", "uncertain": "magenta"}


def main():
    table = sys.argv[1] if len(sys.argv) > 1 else os.path.join(DATA, "assignments_from_slides.csv")
    out_dir = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, "Results", "Aachmann",
                                                                 "assignment_overlays")
    os.makedirs(out_dir, exist_ok=True)
    df = pd.read_csv(table)
    for spectrum, g in df.groupby("spectrum", sort=False):
        c, h, z = read_hsqc_matrix(os.path.join(DATA, f"{spectrum}.csv"))
        fig, ax = plt.subplots(figsize=(13, 7.5))
        ax.contour(h, c, z, levels=z.max() * CONTOUR_LEVELS, colors="navy", linewidths=.6)
        for _, r in g.iterrows():
            colour = FLAG_COLOURS[r.flag if isinstance(r.flag, str) else ""]
            ax.plot(r.H_ppm, r.C_ppm, "+", color=colour, ms=9)
            ax.annotate(r.label, (r.H_ppm, r.C_ppm), xytext=(3, 3), textcoords="offset points",
                        fontsize=8, color=colour)
        ax.set_xlim(5.65, 3.65)
        ax.set_ylim(105, 65)
        ax.set_title(spectrum)
        ax.grid(alpha=.2)
        path = os.path.join(out_dir, f"ov_{spectrum}.png")
        fig.savefig(path, dpi=90, bbox_inches="tight")
        plt.close(fig)
        print(path)


if __name__ == "__main__":
    main()
