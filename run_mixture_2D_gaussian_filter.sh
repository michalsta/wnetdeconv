# J: number of worker processes per grid (see run_grid_gt.sh for the timings
# behind this value). Override with e.g. J=8 sh run_mixture_2D_gaussian_filter.sh
# Runs resume by default: rerunning after a kill skips grid points already in
# the CSV. Add -fresh to a line to recompute its grid from scratch.
# Position scaling of the 2D spectra (passed as -scale_nucl): 'none', or e.g. 13C=10
# to divide the 13C axis by 10. A scaling other than 'none' is appended to the
# results folder name. Override with e.g. SCALE=13C=10 sh run_mixture_2D_gaussian_filter.sh
SCALE=${SCALE:-none}

J=${J:-12}

gf_sigmas="0.1_0.01"
# gf_sigmas="0.2_0.02"

# mix_or_comp="components"
mix_or_comp="simulated_mixture.csv"

for s in constrained magnetstein
# for s in constrained 
do 
    # python run_mixture_2D_gaussian_filter.py -scale_nucl "$SCALE" "Data/2DHSQC/2D_abs/components" "Data/2DHSQC/2D_gaussian_filter_${gf_sigmas}_abs/${mix_or_comp}" "Results/2DHSQC/2D_gaussian_filter_${gf_sigmas}_abs" $s -md 0.1 -mpf 0.01 -ct -j $J
    # python run_mixture_2D_gaussian_filter.py -scale_nucl "$SCALE" "Data/FBr/2D_baseline_correction_min/components" "Data/FBr/2D_gaussian_filter_${gf_sigmas}_abs/${mix_or_comp}" "Results/FBr/2D_gaussian_filter_${gf_sigmas}_abs" $s -md 0.1 -mpf 0.05 -ct -j $J
    python run_mixture_2D_gaussian_filter.py -scale_nucl "$SCALE" "Data/FBrCl_asm/2D_baseline_correction_min/components" "Data/FBrCl_asm/2D_gaussian_filter_${gf_sigmas}_abs/${mix_or_comp}" "Results/FBrCl_asm/2D_gaussian_filter_${gf_sigmas}_abs" $s -md 0.1 -mpf 0.1 -ct -j $J
    # python run_mixture_2D_gaussian_filter.py -scale_nucl "$SCALE" "Data/FBrCl_benzen/2D_baseline_correction_min/components" "Data/FBrCl_benzen/2D_gaussian_filter_${gf_sigmas}_abs/${mix_or_comp}" "Results/FBrCl_benzen/2D_gaussian_filter_${gf_sigmas}_abs" $s -md 0.1 -mpf 0.15 -ct -j $J
done

