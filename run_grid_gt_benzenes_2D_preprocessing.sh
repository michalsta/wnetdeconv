# Grid search (run_grid_gt.py) on the real mixtures of FBr, FBrCl_benzen and
# FBrCl_asm, once for each preprocessing of the 2D HSQC spectra:
#
#   FBr:          2D_baseline_median, 2D_baseline_min, 2D_clipped
#   FBrCl_benzen: 2D_baseline_median, 2D_baseline_min, 2D_clipped, 2D_clipped_thr_{4,5,6}
#   FBrCl_asm:    2D_baseline_median, 2D_baseline_min, 2D_clipped, 2D_clipped_thr_{4,5,6}
#
# Mixtures: FBr mixture; FBrCl_benzen and FBrCl_asm mixture_10_5_1 and
# mixture_1_1_1. The FBrCl_asm mixture_10_5_1 ground truth is the prepared ratio
# F:Br:Cl = 10:4.04:1 of unknown basis (moles, mass or volume; see
# Data/FBrCl_asm/gt_notes.md), so its comparison with the ground truth is
# approximate. Run FBrCl_asm mixture_1_1_1 only with ASM_MIXTURES=mixture_1_1_1.
# Ground-truth files are only printed by run_grid_gt.py, not used in the fit.
#
# max_peak_fraction (-mpf) per preprocessing. The cut is relative to each file's
# maximum; none of these folders contains negative intensities.
#   - 2D_clipped_thr_K: 0. The K*sigma noise threshold has already been applied.
#   - 2D_clipped and 2D_baseline_median: the two are nearly the same data (FBr
#     mixture.csv and fluorobenzene.csv are byte-identical in both folders). Same
#     cut for both, so they stay comparable:
#       FBr: 0.01 (as in run_grid_gt_benzenes_2D.sh; 1116-2095 points per file,
#            87-90% of the signal). At 0 the files have 46-117k points.
#       FBrCl_benzen, FBrCl_asm: 0 (31-36k points per file, slow).
#   - 2D_baseline_min: every grid point is kept (FBr 233603, FBrCl_benzen 65279,
#     FBrCl_asm 65535 points per file) and sits on a positive pedestal, whose
#     median is 2.6-15% of the file's maximum. The cut must clear the pedestal
#     in every file of a dataset, otherwise files are trimmed by unrelated amounts
#     (e.g. FBr at 0.05: mixture keeps 221633 points, bromobenzene 990). Chosen
#     values and points kept per file:
#       FBr:          0.1 (pedestal median 3.4-5.0%; 359-788 points)
#       FBrCl_benzen: 0.2 (pedestal median 7.6-15%; 101-537 points)
#       FBrCl_asm:    0.1 (pedestal median 2.6-5.3%; 236-834 points)
#     The pedestal is not subtracted: every kept point still carries it.
#
# Settings as in run_grid_gt_benzenes_2D.sh: -md 0.1, cutting planes, no
# -max_trash_sum.
#
# J: number of worker processes per grid. SOLVERS: solvers to run. SCALE: position
# scaling of the 2D spectra (passed as -scale_nucl), 'none' or e.g. 13C=10 to divide
# the 13C axis by 10; a scaling other than 'none' is appended to the results folder
# name. Override with e.g.
#   J=8 SCALE=none SOLVERS="constrained magnetstein" sh run_grid_gt_benzenes_2D_preprocessing.sh
# Runs resume by default: rerunning after a kill skips grid points already in the CSV.
SCALE=${SCALE:-13C=10}
SOLVERS=${SOLVERS:-"deconv constrained magnetstein"}
ASM_MIXTURES=${ASM_MIXTURES:-"mixture_10_5_1 mixture_1_1_1"}
BENZEN_MIXTURES="mixture_10_5_1 mixture_1_1_1"

J=${J:-12}
MD=0.1

grid () {
    # $1 = dataset, $2 = preprocessing folder, $3 = mixture file name,
    # $4 = ground-truth file name, $5 = max_peak_fraction, $6 = solver
    python run_grid_gt.py -scale_nucl "$SCALE" \
        "Data/$1/$2/components" \
        "Data/$1/$2/$3" \
        "Data/$1/$4" \
        "Results/$1/$2" \
        $6 -md $MD -mpf $5 -v -ct -j $J
}

fbr () {
    # $1 = preprocessing folder, $2 = max_peak_fraction, $3 = solver
    grid FBr "$1" mixture.csv mixture_gt.csv $2 $3
}

benzen () {
    # $1 = preprocessing folder, $2 = max_peak_fraction, $3 = solver
    for mix in $BENZEN_MIXTURES
    do
        grid FBrCl_benzen "$1" $mix.csv.gz ${mix}_gt.csv $2 $3
    done
}

asm () {
    # $1 = preprocessing folder, $2 = max_peak_fraction, $3 = solver
    for mix in $ASM_MIXTURES
    do
        grid FBrCl_asm "$1" $mix.csv ${mix}_gt.csv $2 $3
    done
}

# Cheapest grids first (a few hundred to a few thousand points per spectrum); the
# full-resolution FBrCl grids (mpf 0 on 2D_clipped and 2D_baseline_median) run
# last, so they can be stopped without holding up the rest.

# 1. Noise-thresholded spectra.
for s in $SOLVERS
do
    for k in 4 5 6
    do
        benzen 2D_clipped_thr_$k 0 $s
        asm 2D_clipped_thr_$k 0 $s
    done
done

# 2. Minimum baseline correction, cut above the pedestal.
for s in $SOLVERS
do
    fbr 2D_baseline_min 0.1 $s
    benzen 2D_baseline_min 0.2 $s
    asm 2D_baseline_min 0.1 $s
done

# 3. FBr, clipped and median baseline correction.
for s in $SOLVERS
do
    fbr 2D_clipped 0.01 $s
    fbr 2D_baseline_median 0.01 $s
done

# 4. FBrCl, clipped and median baseline correction, no cut. Slowest.
for s in $SOLVERS
do
    for prep in 2D_clipped 2D_baseline_median
    do
        benzen $prep 0 $s
        asm $prep 0 $s
    done
done
