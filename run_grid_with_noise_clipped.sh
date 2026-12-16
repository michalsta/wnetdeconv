# Grid search over experimental/theoretical trash costs (run_grid_with_noise.py)
# on a simulated mixture with added Gaussian noise, for the clipped and
# noise-thresholded 2D HSQC processing of FBrCl_benzen, FBrCl_asm and Terpenes.
#
# Full-grid noise pipeline: the mixture (seed 0) is built from the raw component
# grids in Data/<dataset>/2D/components, Gaussian noise with sigma = max mixture
# intensity / SNR (noise seed 0) is added to every grid point, and the noisy
# mixture is processed like the components: negative intensities clipped and
# points below K * sigma (MAD estimate on the full grid) removed (-preprocess
# clip_thr_K). max_peak_fraction is then applied to the mixture as a whole.
# The components are processed the same way without noise. SNR 0 runs the
# noiseless control. Results: Results/<dataset>/2D_clipped_thr_K/T2/grid_gaussian_noise_full_grid.
#
# max_peak_fraction and the Terpenes magnetstein trash-cost limit as in
# run_grid_clipped.sh. FBr uses clipping only (-preprocess clip, results in
# Results/FBr/2D_clipped) with max_peak_fraction 0.01 and runs last.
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
    # $6 = processing (default clip_thr_K); the results folder is 2D_clipped or 2D_clipped_thr_K
    processing=${6:-clip_thr_$K}
    folder=$(echo "2D_$processing" | sed 's/^2D_clip/2D_clipped/')
    python run_grid_with_noise.py -scale_nucl "$SCALE" \
        "Data/$1/2D/components" \
        "Results/$1/$folder" \
        $3 -preprocess $processing -md $MD -mpf $2 -v -ct -j $J -snr $4 $5
}

for snr in 0 100 75
do
    echo "SNR = ${snr}"
    for s in deconv constrained magnetstein
    do
        noisy FBrCl_benzen 0 $s $snr
        noisy FBrCl_asm 0 $s $snr
        # noisy Terpenes 0 $s $snr
    done
done

for snr in 0 100 75
do
    echo "SNR = ${snr} (FBr)"
    for s in deconv constrained magnetstein
    do
        noisy FBr 0.01 $s $snr "" clip
    done
done
