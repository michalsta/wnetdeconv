# Grid search over experimental/theoretical trash costs (run_grid_gt.py) on the
# bifrost terpenes 2D HSQC dataset (4 components, 5 mixtures).
#
# Input spectra are produced by preprocess.py with clip_negative=True and
# noise_threshold_sigma=K (folders Data/Terpenes/2D_clipped_thr_K).
#
# Ground truth: Data/Terpenes/mixture_N_gt.csv holds concentration fractions
# (mixing matrix A of Terpenes_US_2D.mat). The solvers normalise every spectrum,
# so their proportions are fractions of signal intensity; the corresponding
# reference is Data/Terpenes/mixture_N_gt_intensity.csv (A_s * |S_s|, normalised,
# |S_s| = total intensity of component s after the K=5 noise threshold).
# run_grid_gt.py only prints the ground-truth file; it is not used in the fit.
#
# J: number of worker processes per grid (see run_grid_gt.sh). Override with e.g.
#   J=8 sh run_grid_gt_terpenes.sh
# Runs resume by default: rerunning after a kill skips grid points already in
# the CSV. Add -fresh to a line to recompute its grid from scratch.
# Position scaling of the 2D spectra (passed as -scale_nucl): 'none', or e.g. 13C=10
# to divide the 13C axis by 10. A scaling other than 'none' is appended to the
# results folder name. Override with e.g. SCALE=13C=10 sh run_grid_gt_terpenes.sh
SCALE=${SCALE:-13C=10}

J=${J:-12}
MD=0.1

# magnetstein does not use max_distance; transport is limited only by the trash
# costs. Once experimental + theoretical trash cost exceeds the 13C grid step
# (0.19498 ppm), transport to the neighbouring 13C row becomes cheaper than
# trashing and the network grows, so the three grid points with a sum of
# 0.195-0.2 are slow for magnetstein: 9-38 min per point (median 17 min) with
# max_peak_fraction 0 and 2-4 min with 0.01, against a median of 8 s for the
# other points on mixture_1 (K=5). deconv and constrained are limited
# by -md 0.1 instead.

run () {
    # $1 = noise threshold K, $2 = max_peak_fraction, $3 = solver, $4 = mixture number
    python run_grid_gt.py -scale_nucl "$SCALE" \
        "Data/Terpenes/2D_clipped_thr_$1/components" \
        "Data/Terpenes/2D_clipped_thr_$1/mixture_$4.csv.gz" \
        "Data/Terpenes/mixture_$4_gt_intensity.csv" \
        "Results/Terpenes/2D_clipped_thr_$1" \
        $3 -md $MD -mpf $2 -v -ct -j $J
}

# 1. Main run: noise threshold 5 sigma, no further max_peak_fraction cut, and
#    max_peak_fraction 0.01 for comparison with the other datasets.
# for s in deconv constrained magnetstein
for s in magnetstein
do
    # for m in 0 0.01
    for m in 0.01
    do
        # for n in 1 2 3 4 5
        for n in 4 
        do
            run 5 $m $s $n
        done
    done
done

# 2. Sensitivity of the result to the noise threshold (4 and 6 sigma).
# # for s in deconv constrained magnetstein
# for s in constrained magnetstein
# do
#     for k in 4 6
#     do
#         for n in 1 2 3 4 5
#         do
#             run $k 0 $s $n
#         done
#     done
# done
