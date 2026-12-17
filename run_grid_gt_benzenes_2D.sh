# Grid search (run_grid_gt.py) on the real mixtures of FBr, FBrCl_benzen and
# FBrCl_asm, once for each preprocessing of the 2D HSQC spectra:
#
#   FBr:          2D_baseline_median, 2D_baseline_min, 2D_clipped
#   FBrCl_benzen: 2D_baseline_median, 2D_baseline_min, 2D_clipped, 2D_clipped_thr_{4,5,6}
#   FBrCl_asm:    2D_baseline_median, 2D_baseline_min, 2D_clipped, 2D_clipped_thr_{4,5,6}
#
# Mixtures: FBr mixture; FBrCl_benzen and FBrCl_asm mixture_10_5_1 and
# mixture_1_1_1. The FBrCl_asm mixture_10_5_1 ground truth is the nominal molar
# ratio of the prepared mixture, Br:Cl:F = 10:5:1, not measured; the earlier
# reading of the 1D integrals (Br:Cl:F = 4.04:1:10, Data/FBrCl_asm/gt_notes.md)
# is kept as mixture_10_5_1_gt_Br_Cl_F_4.04_1_10.csv and not used.
# Run FBrCl_asm mixture_1_1_1 only with ASM_MIXTURES=mixture_1_1_1.
# Ground-truth files are only printed by run_grid_gt.py, not used in the fit.
# Ground truth: molar fractions. FBr and FBrCl_benzen/mixture_10_5_1 from
# integrals of the 1D spectra; FBrCl_benzen/mixture_1_1_1 nominal equal amounts;
# FBrCl_asm/mixture_1_1_1 from integrals. For these monosubstituted benzenes
# (5 C-H each) the signal fraction estimated by the solvers equals the molar
# fraction.
#
# Input spectra (preprocess.py):
#   - 2D_clipped_thr_K (FBrCl_benzen, FBrCl_asm): clip_negative=True,
#     noise_threshold_sigma=K. The noise is close to Gaussian with nearly the same
#     sigma in every file of a dataset (FBrCl_benzen 1.70e-3 to 1.93e-3,
#     FBrCl_asm 1.17e-3 to 1.37e-3), so the K*sigma cut removes a comparable part
#     of each spectrum.
#   - 2D_clipped: clip_negative=True without a noise threshold. FBr has no
#     2D_clipped_thr_K: its grids were thresholded in Mnova, differently per file
#     (fluorobenzene is 59% exact zeros, so its MAD sigma is 0), so a K*sigma cut
#     would trim the files by unrelated amounts.
#   - The FBrCl_asm chlorobenzene spectrum was exported on 255 13C rows against
#     256 in the other files; it is resampled onto the common 13C axis by
#     Data/FBrCl_asm/resample_chlorobenzene.py before preprocessing.
#
# max_peak_fraction (-mpf) per preprocessing. The cut is relative to each file's
# maximum; none of these folders contains negative intensities.
#   - 2D_clipped_thr_K: 0. The K*sigma noise threshold has already been applied.
#   - 2D_clipped and 2D_baseline_median: the two are nearly the same data (FBr
#     mixture.csv and fluorobenzene.csv are byte-identical in both folders). Same
#     cut for both, so they stay comparable:
#       FBr: 0.01 (1116-2095 points per file, 87-90% of the signal). At 0.001
#            every file keeps 96% of its signal (4908-8011 points), but no grid
#            point finished within 5 minutes; that run is in block 6 below,
#            commented out. At 0 the files have 46-117k points.
#       FBrCl_benzen, FBrCl_asm: 0 (block 5) and 0.01 (block 4). Without a cut
#            the files have 31-36k points and the grids are much slower; at
#            0.001 they still keep 23-32k points. At 0.01 the points and share
#            of the positive signal kept per file, over both folders, are
#            FBrCl_benzen 1895-8313 points, 51-74%; FBrCl_asm 3517-9631
#            points, 61-80%.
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
# -md 0.1, cutting planes. No -max_trash_sum. Unscaled, the FBrCl_benzen and
# FBrCl_asm 13C steps (0.234-0.235 ppm) are larger than the largest trash cost
# sum of the grid (0.2), and the FBr 13C step (0.0097 ppm) is smaller than every
# grid value. With SCALE=13C=10 the FBrCl 13C step becomes 0.0234, inside the
# range of trash cost sums; whether that makes the network grow abruptly within
# the grid has not been checked.
#
# J: number of worker processes per grid. SOLVERS: solvers to run (blocks 1-4 and
# 6; block 5 runs constrained, magnetstein and deconv regardless). SCALE: position
# scaling of the 2D spectra (passed as -scale_nucl), 'none' or e.g. 13C=10 to divide
# the 13C axis by 10; a scaling other than 'none' is appended to the results folder
# name. Override with e.g.
#   J=8 SCALE=none SOLVERS="constrained magnetstein" sh run_grid_gt_benzenes_2D.sh
# Runs resume by default: rerunning after a kill skips grid points already in the CSV.
SCALE=${SCALE:-13C=10}
SOLVERS=${SOLVERS:-"deconv constrained magnetstein"}
# SOLVERS=${SOLVERS:-"constrained magnetstein deconv"}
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

# Blocks in order of cost, cheapest first (a few hundred to a few thousand points
# per spectrum). Only block 5 is active: the full-resolution FBrCl grids (mpf 0 on
# 2D_clipped and 2D_baseline_median, both mixtures of both datasets). Blocks 1-4
# have been run and are commented out; block 6 (FBr at mpf 0.001) has not been run.

# # 1. Noise-thresholded spectra.
# for s in $SOLVERS
# do
#     for k in 4 5 6
#     do
#         benzen 2D_clipped_thr_$k 0 $s
#         asm 2D_clipped_thr_$k 0 $s
#     done
# done

# # 2. Minimum baseline correction, cut above the pedestal.
# for s in $SOLVERS
# do
#     fbr 2D_baseline_min 0.1 $s
#     benzen 2D_baseline_min 0.2 $s
#     asm 2D_baseline_min 0.1 $s
# done

# # 3. FBr clipped and median baseline correction.
# for s in $SOLVERS
# do
#     for mpf in 0.01
#     do 
#         fbr 2D_clipped $mpf $s
#         fbr 2D_baseline_median $mpf $s
#     done
# done

# # 4. FBrCl, clipped and median baseline correction
# for s in $SOLVERS
# do
#     for prep in 2D_clipped 2D_baseline_median
#     do
#         for mpf in 0.01
#         do 
#             asm $prep $mpf $s
#             benzen $prep $mpf $s
#         done
#     done
# done

# 5. FBrCl, clipped and median baseline correction, no cut. Slowest.
for s in constrained magnetstein deconv
do
    for prep in 2D_clipped 2D_baseline_median
    do 
        asm $prep 0 $s
        benzen $prep 0 $s
    done
done

# 6. FBr 2D_clipped with max_peak_fraction 0.001 (96% of the signal, 4908-8011
#    points per spectrum). No grid point finished within 5 minutes.
# for s in $SOLVERS
# do
#     fbr 2D_clipped 0.001 $s
# done
