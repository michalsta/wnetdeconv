# Grid search over experimental/theoretical trash costs
# (run_mixture_2D_gaussian_filter.py) on a simulated mixture of Gaussian-filtered
# components, deconvolved with the unfiltered components, all with the noise
# clipped. Datasets: FBrCl_benzen, FBrCl_asm, Terpenes and FBr.
#
# Input spectra:
#   - Components used for the deconvolution: the clipped spectra of
#     run_grid_clipped.sh, Data/<dataset>/2D_clipped_thr_K/components
#     (Data/FBr/2D_clipped/components for FBr).
#   - Components the mixture is built from: the same raw grids blurred with a
#     Gaussian filter (sigma in ppm, 13C_1H) and then clipped the same way,
#     produced by preprocess_gaussian_filter_clipped.py:
#     Data/<dataset>/2D_gaussian_filter_<GF>_clipped_thr_K/components
#     (Data/FBr/2D_gaussian_filter_<GF>_clipped/components for FBr).
#     run_mixture_2D_gaussian_filter.py mixes them with random proportions
#     (seed 0) and writes simulated_mixture.csv and simulated_gt.csv next to
#     that components folder. Rerunning regenerates the same files.
#
# max_peak_fraction: 0 for the K*sigma-thresholded datasets; 0.01 for FBr,
# which has no noise threshold (see run_grid_gt_benzenes_2D_preprocessing.sh; at 0.001 FBr
# grid points take minutes each). Terpenes magnetstein grids skip trash-cost
# sums above 0.19 (see run_grid_gt_terpenes.sh).
#
# GF: Gaussian filter sigmas, K: noise threshold, J: worker processes per grid.
# Override with e.g.
#   GF="0.1_0.01" K=4 J=8 sh run_mixture_2D_gaussian_filter_clipped.sh
# Runs resume by default: rerunning after a kill skips grid points already in
# the CSV. Add -fresh to a line to recompute its grid from scratch.
# Position scaling of the 2D spectra (passed as -scale_nucl): 'none', or e.g. 13C=10
# to divide the 13C axis by 10. A scaling other than 'none' is appended to the
# results folder name. Override with e.g. SCALE=13C=10 sh run_mixture_2D_gaussian_filter_clipped.sh
SCALE=${SCALE:-none}

GF=${GF:-"0.1_0.01 0.2_0.02"}
K=${K:-5}
J=${J:-12}
MD=0.1

blurred () {
    # $1 = dataset, $2 = clip suffix (clipped_thr_K or clipped), $3 = gaussian filter,
    # $4 = max_peak_fraction, $5 = solver, $6 = extra options
    python run_mixture_2D_gaussian_filter.py -scale_nucl "$SCALE" \
        "Data/$1/2D_$2/components" \
        "Data/$1/2D_gaussian_filter_$3_$2/components" \
        "Results/$1/2D_gaussian_filter_$3_$2" \
        $5 -md $MD -mpf $4 -ct -j $J $6
}

# 1. K*sigma-thresholded datasets (seconds to minutes per grid).
for g in $GF
do
    for s in deconv constrained magnetstein
    do
        blurred FBrCl_benzen clipped_thr_$K $g 0 $s
        blurred FBrCl_asm clipped_thr_$K $g 0 $s
        # blurred Terpenes clipped_thr_$K $g 0 $s
    done
done

# 2. FBr (clipped without a noise threshold), slowest; runs last.
for g in $GF
do
    for s in deconv constrained magnetstein
    do
        blurred FBr clipped $g 0.01 $s
    done
done
