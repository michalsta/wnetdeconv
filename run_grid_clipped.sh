# Grid search over experimental/theoretical trash costs (run_grid.py) on a
# simulated mixture, using the clipped and noise-thresholded 2D HSQC spectra of
# FBrCl_benzen (5 components), FBrCl_asm (3 components) and Terpenes
# (4 components).
#
# Input spectra: preprocess.py with clip_negative=True and
# noise_threshold_sigma=K -> Data/<dataset>/2D_clipped_thr_K/components.
# The same thresholded components are used both to build the mixture and to
# deconvolve it: run_grid.py (called without mix_path) mixes the full component
# files with random proportions (seed 0) and writes
#   Data/<dataset>/2D_clipped_thr_K/simulated_mixture.csv
#   Data/<dataset>/2D_clipped_thr_K/simulated_gt.csv
# (signal fractions of the normalised components; directly comparable with the
# solver proportions). Rerunning regenerates the same files.
#
# max_peak_fraction: 0 (no cut beyond the K*sigma threshold), as in
# run_grid_gt_benzenes_2D.sh and run_grid_gt_terpenes.sh; Terpenes also at 0.01.
# Terpenes magnetstein grids skip trash-cost sums above 0.19 (see
# run_grid_gt_terpenes.sh: above the 13C grid step the network grows and single
# grid points take ~1000 s).
#
# FBr has no K*sigma-thresholded version: it uses Data/FBr/2D_clipped (clipped
# only; its grids were thresholded in Mnova differently per file, see
# run_grid_gt_benzenes_2D.sh) with max_peak_fraction 0.01, and does not depend
# on K. At 0.001 FBr grid points take minutes each. FBr runs last.
#
# K: noise threshold, J: worker processes per grid. Override with e.g.
#   K=4 J=8 sh run_grid_clipped.sh
# Runs resume by default: rerunning after a kill skips grid points already in
# the CSV. Add -fresh to a line to recompute its grid from scratch.
# Position scaling of the 2D spectra (passed as -scale_nucl): 'none', or e.g. 13C=10
# to divide the 13C axis by 10. A scaling other than 'none' is appended to the
# results folder name. Override with e.g. SCALE=13C=10 sh run_grid_clipped.sh
SCALE=${SCALE:-none}

K=${K:-5}
J=${J:-12}
MD=0.1

sim () {
    # $1 = dataset, $2 = max_peak_fraction, $3 = solver, $4 = extra options,
    # $5 = clip suffix (default clipped_thr_K)
    clip=${5:-clipped_thr_$K}
    python run_grid.py -scale_nucl "$SCALE" \
        "Data/$1/2D_$clip/components" \
        "Results/$1/2D_$clip" \
        $3 -md $MD -mpf $2 -v -ct -j $J $4
}

for s in deconv constrained magnetstein
do
    sim FBrCl_benzen 0 $s
    sim FBrCl_asm 0 $s
done

# for s in deconv constrained magnetstein
# do
#     for m in 0 0.01
#     do
#         sim Terpenes $m $s
#     done
# done

for s in deconv constrained magnetstein
do
    sim FBr 0.01 $s "" clipped
done
