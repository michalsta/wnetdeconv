# Grid search over experimental/theoretical trash costs (run_grid_with_noise.py)
# on a simulated mixture with added Gaussian noise, using the clipped and
# noise-thresholded 2D HSQC spectra of FBrCl_benzen, FBrCl_asm and Terpenes.
#
# Input spectra: preprocess.py with clip_negative=True and
# noise_threshold_sigma=K -> Data/<dataset>/2D_clipped_thr_K/components.
# The same thresholded components are used both to build the mixture and to
# deconvolve it. run_grid_with_noise.py (called without mix_path) builds the
# mixture as run_grid.py does (seed 0, written to
# Data/<dataset>/2D_clipped_thr_K/simulated_mixture.csv with the proportions in
# simulated_gt.csv), loads it with max_peak_fraction, then adds Gaussian noise
# with sigma = max mixture intensity / SNR (seed 0) at the mixture's existing
# points, clips negative values and drops zero-intensity points.
#
# max_peak_fraction and the Terpenes magnetstein trash-cost limit as in
# run_grid_clipped.sh. FBr uses Data/FBr/2D_clipped (clipped only, no noise
# threshold, independent of K) with max_peak_fraction 0.01 and runs last.
#
# K: noise threshold, J: worker processes per grid. Override with e.g.
#   K=4 J=8 sh run_grid_with_noise_clipped.sh
# Runs resume by default: rerunning after a kill skips grid points already in
# the CSV. Add -fresh to a line to recompute its grid from scratch.
# Position scaling of the 2D spectra (passed as -scale_nucl): 'none', or e.g. 13C=10
# to divide the 13C axis by 10. A scaling other than 'none' is appended to the
# results folder name. Override with e.g. SCALE=13C=10 sh run_grid_with_noise_clipped.sh
SCALE=${SCALE:-none}

K=${K:-5}
J=${J:-12}
MD=0.1

noisy () {
    # $1 = dataset, $2 = max_peak_fraction, $3 = solver, $4 = SNR, $5 = extra options,
    # $6 = clip suffix (default clipped_thr_K)
    clip=${6:-clipped_thr_$K}
    python run_grid_with_noise.py -scale_nucl "$SCALE" \
        "Data/$1/2D_$clip/components" \
        "Results/$1/2D_$clip" \
        $3 -md $MD -mpf $2 -v -ct -j $J -snr $4 $5
}

for snr in 100 75
do
    echo "SNR = ${snr}"
    for s in deconv constrained magnetstein
    do
        noisy FBrCl_benzen 0 $s $snr
        noisy FBrCl_asm 0 $s $snr
        # noisy Terpenes 0 $s $snr
    done
done

for snr in 100 75
do
    echo "SNR = ${snr} (FBr)"
    for s in deconv constrained magnetstein
    do
        noisy FBr 0.01 $s $snr "" clipped
    done
done
