# Trash-cost grids (run_grid_with_noise.py) on simulated mixtures with the full-grid noise
# pipeline: the mixture is built from the raw component grids (Data/<dataset>/2D/components),
# noise is added to every grid point and the noisy mixture is processed like the components
# (-preprocess). Results: Results/<dataset>/<folder>/T2/grid_gaussian_noise_full_grid.
# SNR 0 runs the noiseless control.
#
# These are the abs and min-baseline configurations. With noise on the full grid they keep many
# grid points after the max_peak_fraction cut (2DHSQC abs: 0.69 M at SNR 100; FBr min: 52 k at
# SNR 100, 220 k at SNR 50), which makes the grids slow.
#
# J: number of worker processes per grid (see run_grid_gt.sh for the timings
# behind this value). Override with e.g. J=8 sh run_grid_with_noise.sh
# Runs resume by default: rerunning after a kill skips grid points already in
# the CSV. Add -fresh to a line to recompute its grid from scratch.
# Position scaling of the 2D spectra (passed as -scale_nucl): 'none', or e.g. 13C=10
# to divide the 13C axis by 10. A scaling other than 'none' is appended to the
# results folder name. Override with e.g. SCALE=13C=10 sh run_grid_with_noise.sh
SCALE=${SCALE:-none}

J=${J:-12}

for snr in 0 100 75
do
    echo "SNR = ${snr}"
    for s in constrained magnetstein
    do
    python run_grid_with_noise.py -scale_nucl "$SCALE" "Data/FBrCl_asm/2D/components" "Results/FBrCl_asm/2D_baseline_correction_min" $s -preprocess min -md 0.1 -mpf 0.1 -v -ct -snr $snr -j $J
    python run_grid_with_noise.py -scale_nucl "$SCALE" "Data/2DHSQC/2D/components" "Results/2DHSQC/2D_abs" $s -preprocess abs -md 0.1 -mpf 0.01 -v -ct -snr $snr -j $J
    python run_grid_with_noise.py -scale_nucl "$SCALE" "Data/FBr/2D/components" "Results/FBr/2D_baseline_correction_min" $s -preprocess min -md 0.1 -mpf 0.05 -v -ct -snr $snr -j $J
    python run_grid_with_noise.py -scale_nucl "$SCALE" "Data/FBrCl_benzen/2D/components" "Results/FBrCl_benzen/2D_baseline_correction_min" $s -preprocess min -md 0.1 -mpf 0.15 -v -ct -snr $snr -j $J
    done
done
