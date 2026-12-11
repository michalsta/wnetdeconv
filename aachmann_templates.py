"""Residue templates for the fucoidan HSQC spectra, built from the slide assignment table.

Input: Data/Aachmann_HSQC/assignments_from_slides.csv (aachmann_assignments.py).

A template is one residue: its assigned H/C cross-peaks (positions 1-5), each with
intensity 1. Every residue contributes one CH at each ring position, so the weight a
deconvolution gives a template counts residues, not peak volumes. HSQC volumes are not
uniform across positions or residues; weights fitted against measured spectra are
relative cross-peak volumes until calibrated.

Two tables are written next to the input:

residue_templates_instances.csv
    one template per (spectrum, residue), template_id "<spectrum>:<residue>".
    A* (spectra 1 and 2): the slides label only positions 3 and 4 of the starred A
    variant. In spectrum 1, where A is also present, A* takes positions 1, 2 and 5
    from A (borrowed=True). In spectrum 2 only the starred variant is labelled, so its
    template is A* with all five positions.

residue_templates_consensus.csv
    one template per key, position = median over its instances, with the spread
    (max - min) of H and C and the spectra it was pooled from. Keys:
      letters A-N, A*  pooled over spectra 1-8 and 10 (the slides use one letter for
                       one spin system across these spectra), except:
      A(J-A)           5_di:A, the A of the J-(1-3)-A disaccharide, whose positions 2-4
                       lie 0.9-2.0 ppm lower in 13C than A in the tri- and tetrasaccharides
      mono-alpha       6_mono:A and 9_tetra_tetra_mono:alpha (free alpha-L-Fuc2,4S)
      mono-beta        6_mono:beta and 9_tetra_tetra_mono:beta (free beta-L-Fuc2,4S)
      9:<letter>       the other residues of spectrum 9, whose letters differ

load_residue_templates() returns either table as a list of Spectrum objects.

Usage:
  python aachmann_templates.py [assignments.csv]
"""
import os
import sys

import numpy as np
import pandas as pd

from wnetdeconv.spectrum import Spectrum

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "Data", "Aachmann_HSQC")
SPECTRUM_9 = "9_tetra_tetra_mono"
# A in 5_di (J-(1-3)-A) lies 0.9-2.0 ppm lower in 13C at positions 2-4 than A in the tri- and
# tetrasaccharides (neighbour C or I at O3); it is pooled separately.
SEPARATE = {("5_di", "A"): "A(J-A)"}
MONOMER = {("6_mono", "A"): "mono-alpha", ("6_mono", "β"): "mono-beta",
           (SPECTRUM_9, "α"): "mono-alpha", (SPECTRUM_9, "β"): "mono-beta"}


def consensus_key(spectrum, residue):
    if (spectrum, residue) in SEPARATE:
        return SEPARATE[(spectrum, residue)]
    if (spectrum, residue) in MONOMER:
        return MONOMER[(spectrum, residue)]
    if spectrum == SPECTRUM_9:
        return f"9:{residue}"
    return residue


def build_instances(assignments):
    df = assignments.copy()
    df["flag"] = df["flag"].fillna("")
    df["base"] = df["label"].str.rstrip("*").str[:-1]
    rows = []
    for (spectrum, base), g in df.groupby(["spectrum", "base"], sort=False):
        plain = g[~g.starred]
        starred = g[g.starred]
        variants = []
        if plain.position.duplicated().any() or starred.position.duplicated().any():
            raise ValueError(f"{spectrum}:{base}: duplicate positions")
        if len(starred) == 0:
            variants.append((base, plain, set()))
        else:
            star_pos = set(starred.position)
            plain_pos = set(plain.position)
            if star_pos & plain_pos:
                # Both variants labelled at these positions (spectrum 1): two templates.
                variants.append((base, plain, set()))
                borrowed = plain[~plain.position.isin(star_pos)]
                variants.append((base + "*", pd.concat([borrowed, starred]), set(borrowed.position)))
            else:
                # Only the starred variant is labelled at its positions (spectrum 2).
                variants.append((base + "*", pd.concat([plain, starred]), set()))
        for residue, rows_g, borrowed_pos in variants:
            for _, r in rows_g.sort_values("position").iterrows():
                rows.append(dict(
                    template_id=f"{spectrum}:{residue}",
                    key=consensus_key(spectrum, residue),
                    spectrum=spectrum, residue=residue,
                    residue_structure=r.residue_structure,
                    position=int(r.position), H_ppm=r.H_ppm, C_ppm=r.C_ppm,
                    source_label=r.label, borrowed=r.position in borrowed_pos,
                    flag=r.flag,
                ))
    inst = pd.DataFrame(rows)
    dup = inst.duplicated(["template_id", "position"])
    if dup.any():
        raise ValueError(f"duplicate positions in templates: {inst[dup].template_id.unique()}")
    return inst


def build_consensus(inst):
    rows = []
    for (key, pos), g in inst.groupby(["key", "position"], sort=False):
        rows.append(dict(
            key=key, position=int(pos),
            H_ppm=round(float(g.H_ppm.median()), 4), C_ppm=round(float(g.C_ppm.median()), 3),
            H_spread=round(float(g.H_ppm.max() - g.H_ppm.min()), 4),
            C_spread=round(float(g.C_ppm.max() - g.C_ppm.min()), 3),
            n_instances=len(g),
            spectra=";".join(g.spectrum),
            flags=";".join(sorted(set(f for f in g.flag if f))),
        ))
    return pd.DataFrame(rows).sort_values(["key", "position"], kind="stable").reset_index(drop=True)


def load_residue_templates(path, scale_nucl, template_ids=None, exclude_flags=()):
    """Templates as Spectrum objects, positions (13C, 1H), one point of intensity 1 per position.

    path: residue_templates_instances.csv (templates named by template_id) or
          residue_templates_consensus.csv (named by key).
    scale_nucl: e.g. {"13C": 10}; {} for no scaling. Required.
    template_ids: names to load, in this order (default: all, in file order).
    exclude_flags: drop points whose flag is in this set (instances table only), e.g.
          {"uncertain", "manual"}.
    Returns Spectrum objects, not normalised.
    """
    if scale_nucl is None:
        raise TypeError("load_residue_templates: scale_nucl is required; pass {} for no scaling")
    df = pd.read_csv(path)
    name = "template_id" if "template_id" in df.columns else "key"
    if exclude_flags:
        if "flag" not in df.columns:
            raise ValueError("exclude_flags needs the instances table")
        df = df[~df["flag"].fillna("").isin(set(exclude_flags))]
    names = list(dict.fromkeys(df[name])) if template_ids is None else list(template_ids)
    templates = []
    for n in names:
        g = df[df[name] == n]
        if g.empty:
            raise KeyError(f"no template {n!r} in {path}")
        positions = np.vstack([g.C_ppm.to_numpy() / scale_nucl.get("13C", 1),
                               g.H_ppm.to_numpy() / scale_nucl.get("1H", 1)])
        templates.append(Spectrum(positions=positions, intensities=np.ones(len(g)), label=n))
    return templates


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else os.path.join(DATA, "assignments_from_slides.csv")
    out_dir = os.path.dirname(os.path.abspath(src))
    inst = build_instances(pd.read_csv(src))
    cons = build_consensus(inst)
    inst.to_csv(os.path.join(out_dir, "residue_templates_instances.csv"), index=False)
    cons.to_csv(os.path.join(out_dir, "residue_templates_consensus.csv"), index=False)
    sizes = inst.groupby("template_id", sort=False).size()
    print(f"{inst.template_id.nunique()} instance templates, {cons.key.nunique()} consensus templates")
    short = sizes[sizes != 5]
    if len(short):
        print("templates without 5 positions:", dict(short))


if __name__ == "__main__":
    main()
