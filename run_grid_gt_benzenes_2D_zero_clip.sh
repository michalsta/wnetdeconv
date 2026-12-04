# Grid search (run_grid_gt.py) on mixture_10_5_1 of FBrCl_benzen and FBrCl_asm,
# with the 2D HSQC spectra clipped at zero only: negative intensities removed,
# no noise threshold (preprocess.py, clip_negative=True, noise_threshold_sigma=None
# -> Data/<dataset>/2D_clipped).
#
# Purpose: with the K*sigma threshold (Data/<dataset>/2D_clipped_thr_K), each
# spectrum is cut against its own noise level. Fluorobenzene, a few percent of
# mixture_10_5_1, sits close to the threshold in the mixture but far above it in
# its own spectrum, so the mixture loses 23-49% of its fluorobenzene signal
# (20-sigma peak regions, K = 4-6) while the component spectrum loses none. These
# runs check how much of the fluorobenzene estimate returns without the threshold.
#
# The zero-clipped spectra keep about half of every grid (31-36k points per
# file, against about 1.7k at K = 5), so these grids are much slower than the
# thresholded ones.
#
# Settings as in run_grid_gt_benzenes_2D.sh: -md 0.1, -mpf 0, cutting planes.
# Ground-truth files are only printed by run_grid_gt.py, not used in the fit.
#
# J: number of worker processes per grid. Override with e.g.
#   J=8 sh run_grid_gt_benzenes_2D_zero_clip.sh
# Runs resume by default: rerunning after a kill skips grid points already in
# the CSV.
# Position scaling of the 2D spectra (passed as -scale_nucl): 'none', or e.g. 13C=10
# to divide the 13C axis by 10. A scaling other than 'none' is appended to the
# results folder name. Override with e.g. SCALE=13C=10 sh run_grid_gt_benzenes_2D_zero_clip.sh
SCALE=${SCALE:-none}

J=${J:-12}
MD=0.1

benzen () {
    # $1 = solver
    python run_grid_gt.py -scale_nucl "$SCALE" \
        "Data/FBrCl_benzen/2D_clipped/components" \
        "Data/FBrCl_benzen/2D_clipped/mixture_10_5_1.csv.gz" \
        "Data/FBrCl_benzen/mixture_10_5_1_gt.csv" \
        "Results/FBrCl_benzen/2D_clipped" \
        $1 -md $MD -mpf 0 -v -ct -j $J
}

asm () {
    # $1 = solver
    python run_grid_gt.py -scale_nucl "$SCALE" \
        "Data/FBrCl_asm/2D_clipped/components" \
        "Data/FBrCl_asm/2D_clipped/mixture_10_5_1.csv" \
        "Data/FBrCl_asm/mixture_10_5_1_gt.csv" \
        "Results/FBrCl_asm/2D_clipped" \
        $1 -md $MD -mpf 0 -v -ct -j $J
}

for s in deconv constrained magnetstein
do
    benzen $s
    asm $s
done
