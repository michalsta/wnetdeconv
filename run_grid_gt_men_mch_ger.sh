# Grid search over experimental/theoretical trash costs (run_grid_gt.py) on the
# MEN_MCH_GER 2D HSQC dataset: 3 components (geraniol, menthol,
# trans-2-methylcyclohexanol), 9 mixtures R1-R3 x I-III.
#
# Input spectra: Data/MEN_MCH_GER/2D_1H(0,140)_13C(0,8)_<processing>, cropped to
# 0 < 13C < 140 ppm and 0 < 1H < 8 ppm (see Data/MEN_MCH_GER/DATA_SUMMARY.md):
#   baseline_median  empty-region median baseline subtracted, negatives removed
#   clipped          negatives removed
#   clipped_thr_5    negatives removed, points below 5 sigma removed
# Only the positive part of these edited HSQC spectra is used; 93-98% of the
# above-noise intensity is negative and is discarded by all three processings.
#
# max_peak_fraction (relative to each file's own maximum):
#   clipped_thr_5: 0. Every point is already above 5 sigma (~1.5e-3), which is
#     above 0.02 * max in every file, so 0.01 and 0.02 keep the same points as 0.
#   baseline_median, clipped: these keep ~730,000 points per file (the positive
#     half of the noise), so a cut is required. 5 sigma corresponds to
#     0.036-0.066 * max for the components and mixtures R1-I, R2-*, R3-*, but to
#     0.14-0.17 * max for R1-II and R1-III, whose maximum is ~3x lower.
#     0.1: 60-243 points per component, 246-1762 per mixture; every file cut at
#       >= 3 sigma.
#     0.05: 160-877 points per component, 854-3201 per mixture except R1-II
#       (64,173) and R1-III (52,422), which are then mostly noise.
#     0.01 is not run: 1 sigma or less, it keeps 216-326k points per component
#       and 243k for R1-I, mostly noise. Unscaled, single R1-I grid points took
#       268-356 s, and 10 of the first 13 had not finished after 15 minutes.
#   The two processings differ by a baseline of ~1e-6, so they give nearly the
#   same point sets at a given max_peak_fraction.
#
# Ground truth (run_grid_gt.py only prints it; it is not used in the fit and does
# not change the results path, so switching GT does not recompute anything):
#   Data/MEN_MCH_GER/mixture_<R>-<S>_gt.csv: nominal molar fractions from the
#     sample preparation sheet, all nine mixtures (= gt_molar.csv normalised;
#     see Data/MEN_MCH_GER/gt_molar.md).
#   Data/MEN_MCH_GER/mixture_<R>-I_gt_integrated.csv: gt_integrated.csv
#     normalised; exists for R1-I, R2-I and R3-I only.
# GT=integrated (default) prints the integrated file where it exists and the
# molar file otherwise; GT=molar always prints the molar file.
# The solvers return signal fractions, not molar fractions.
#
# Position scaling (-scale_nucl): 13C=10 by default. The grid steps are
# 0.0977 ppm (13C) and 0.0078 ppm (1H). Mixtures II and III (toluene-d8 added)
# are shifted against the components by up to ~3 13C rows and ~10 1H columns;
# without scaling, -md 0.1 (Linf) allows transport by at most one 13C row.
# With 13C=10 one 13C row costs 0.0098, comparable to one 1H column.
# Override with e.g. SCALE=none sh run_grid_gt_men_mch_ger.sh
#
# Single grid points take < 0.5 s on these inputs (largest: 64,173 mixture
# points), so a full 400-point grid takes minutes.
#
# Extended grid (PART=extended): trash costs 0.005-0.2 (-grid_max 0.2, 40 x 40
# points) and -md 0.2, because on the 0.005-0.1 grid the best point against the
# integrated ground truth of R1-I and R2-I lay on the 0.1 boundary. Run for
# clipped_thr_5 (max_peak_fraction 0) and for clipped and baseline_median
# (max_peak_fraction 0.1 and 0.05). Results go to folders ending in _grid_0.2.
# PART=main runs the 0.005-0.1 grids only, PART=extended the extended ones only,
# PART=all (default) both.
#
# J: worker processes per grid. Runs resume by default: rerunning after a kill
# skips grid points already in the CSV. Add -fresh to a line to recompute its
# grid from scratch. Stop gracefully with `sh stop_grid.sh`.
SCALE=${SCALE:-13C=10}
J=${J:-12}
MD=0.1

DATA="Data/MEN_MCH_GER"
CROP="2D_1H(0,140)_13C(0,8)"
MIXTURES="R1-I R1-II R1-III R2-I R2-II R2-III R3-I R3-II R3-III"
GT=${GT:-integrated}
PART=${PART:-all}
MD_EXT=0.2

gt_file () {
    # $1 = mixture (e.g. R1-I)
    if [ "$GT" = integrated ] && [ -f "$DATA/mixture_$1_gt_integrated.csv" ]; then
        echo "$DATA/mixture_$1_gt_integrated.csv"
    else
        echo "$DATA/mixture_$1_gt.csv"
    fi
}

run () {
    # $1 = processing suffix, $2 = max_peak_fraction, $3 = solver, $4 = mixture (e.g. R1-I),
    # $5 = max_distance (default $MD), $6 = extra options
    python run_grid_gt.py -scale_nucl "$SCALE" \
        "$DATA/${CROP}_$1/components" \
        "$DATA/${CROP}_$1/mixture_$4.csv" \
        "$(gt_file $4)" \
        "Results/MEN_MCH_GER/${CROP}_$1" \
        $3 -md ${5:-$MD} -mpf $2 -v -ct -j $J $6
}

if [ "$PART" = all ] || [ "$PART" = main ]; then
for s in deconv constrained magnetstein
do
    for m in $MIXTURES
    do
        run clipped_thr_5 0 $s $m
    done
    for p in clipped baseline_median
    do
        for f in 0.1 0.05
        do
            for m in $MIXTURES
            do
                run $p $f $s $m
            done
        done
    done
done
fi

if [ "$PART" = all ] || [ "$PART" = extended ]; then
for s in deconv constrained magnetstein
do
    for m in $MIXTURES
    do
        run clipped_thr_5 0 $s $m $MD_EXT "-grid_max 0.2"
    done
    for p in clipped baseline_median
    do
        for f in 0.1 0.05
        do
            for m in $MIXTURES
            do
                run $p $f $s $m $MD_EXT "-grid_max 0.2"
            done
        done
    done
done
fi
