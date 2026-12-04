# Grid search over experimental/theoretical trash costs (run_grid_gt.py) on the
# 2D HSQC spectra of FBrCl_benzen (5 components, mixtures 10_5_1 and 1_1_1),
# FBrCl_asm (3 components, mixture 1_1_1 only, see below) and FBr (2 components,
# one mixture), preprocessed with clip_negative=True.
#
# Input spectra (preprocess.py, correct_baseline=False, absolute=False):
#   - FBrCl_benzen and FBrCl_asm: clip_negative=True, noise_threshold_sigma=K
#     -> Data/<dataset>/2D_clipped_thr_K. The noise is close to Gaussian with
#     nearly the same sigma in every file of a dataset (FBrCl_benzen 1.70e-3 to
#     1.93e-3, FBrCl_asm 1.17e-3 to 1.37e-3), so the K*sigma cut removes a
#     comparable part of each spectrum. No further max_peak_fraction cut.
#     The FBrCl_asm chlorobenzene spectrum was exported on 255 13C rows against
#     256 in the other files; it is resampled onto the common 13C axis by
#     Data/FBrCl_asm/resample_chlorobenzene.py before preprocessing.
#   - FBr: clip_negative=True without a noise threshold -> Data/FBr/2D_clipped.
#     These grids were thresholded in Mnova, differently per file (fluorobenzene
#     is 59% exact zeros, so its MAD sigma is 0), so a K*sigma cut would trim the
#     files by unrelated amounts. The cut is made by max_peak_fraction instead,
#     relative to each file's maximum: at 0.001 every file keeps 96% of its
#     positive intensity (mixture 8011, bromobenzene 4908, fluorobenzene 6376
#     points), at 0.01 87-90%.
#
# Ground truth: molar fractions. FBr and FBrCl_benzen/mixture_10_5_1 from
# integrals of the 1D spectra; FBrCl_benzen/mixture_1_1_1 nominal equal amounts.
# FBrCl_asm: see Data/FBrCl_asm/gt_notes.md. mixture_1_1_1 is from integrals.
# mixture_10_5_1 is not run: its ground truth is the prepared ratio
# F:Br:Cl = 10:4.04:1, and it is not known whether that ratio is by moles, mass
# or volume (molar fractions differ by up to 8.6 percentage points). For these
# monosubstituted benzenes (5 C-H each) the signal fraction estimated by the
# solvers equals the molar fraction. run_grid_gt.py only prints the ground truth;
# it is not used in the fit.
#
# No -max_trash_sum for magnetstein: the FBrCl_benzen and FBrCl_asm 13C steps
# (0.234-0.235 ppm) are larger than the largest trash cost sum of the grid (0.2),
# and the FBr 13C step
# (0.0097 ppm) is smaller than every grid value, so there is no threshold at
# which the network grows abruptly.
#
# J: number of worker processes per grid. Override with e.g.
#   J=8 sh run_grid_gt_benzenes_2D.sh
# Runs resume by default: rerunning after a kill skips grid points already in
# the CSV. Add -fresh to a line to recompute its grid from scratch.
# Position scaling of the 2D spectra (passed as -scale_nucl): 'none', or e.g. 13C=10
# to divide the 13C axis by 10. A scaling other than 'none' is appended to the
# results folder name. Override with e.g. SCALE=13C=10 sh run_grid_gt_benzenes_2D.sh
SCALE=${SCALE:-13C=10}

J=${J:-12}
MD=0.1

benzen () {
    # $1 = noise threshold K, $2 = solver, $3 = mixture name
    python run_grid_gt.py -scale_nucl "$SCALE" \
        "Data/FBrCl_benzen/2D_clipped_thr_$1/components" \
        "Data/FBrCl_benzen/2D_clipped_thr_$1/$3.csv.gz" \
        "Data/FBrCl_benzen/$3_gt.csv" \
        "Results/FBrCl_benzen/2D_clipped_thr_$1" \
        $2 -md $MD -mpf 0 -v -ct -j $J
}

asm () {
    # $1 = noise threshold K, $2 = solver, $3 = mixture name
    python run_grid_gt.py -scale_nucl "$SCALE" \
        "Data/FBrCl_asm/2D_clipped_thr_$1/components" \
        "Data/FBrCl_asm/2D_clipped_thr_$1/$3.csv" \
        "Data/FBrCl_asm/$3_gt.csv" \
        "Results/FBrCl_asm/2D_clipped_thr_$1" \
        $2 -md $MD -mpf 0 -v -ct -j $J
}

fbr () {
    # $1 = max_peak_fraction, $2 = solver
    python run_grid_gt.py -scale_nucl "$SCALE" \
        "Data/FBr/2D_clipped/components" \
        "Data/FBr/2D_clipped/mixture.csv" \
        "Data/FBr/mixture_gt.csv" \
        "Results/FBr/2D_clipped" \
        $2 -md $MD -mpf $1 -v -ct -j $J
}

# The FBrCl_benzen and FBrCl_asm grids take seconds each; the FBr grids are far
# slower (8011 mixture points at max_peak_fraction 0.001 on a 0.0097 ppm 13C
# step: no grid point finished within 5 minutes). The cheap grids run first and
# FBr with max_peak_fraction 0.001 runs last, so it can be stopped without
# holding up the rest.

# 1. FBrCl_benzen and FBrCl_asm with K=5 (main setting).
# for s in deconv constrained magnetstein
for s in constrained magnetstein
do
    for mix in mixture_10_5_1 mixture_1_1_1
    do
        benzen 5 $s $mix
    done
    asm 5 $s mixture_1_1_1
done

# 2. Sensitivity to the noise threshold: FBrCl_benzen and FBrCl_asm with K=4 and 6.
# for s in deconv constrained magnetstein
for s in constrained magnetstein
do
    for k in 4 6
    do
        for mix in mixture_10_5_1 mixture_1_1_1
        do
            benzen $k $s $mix
        done
        asm $k $s mixture_1_1_1
    done
done

# 3. FBr with max_peak_fraction 0.01 (about 2000 points per spectrum, 87-90% of
#    the signal).
# for s in deconv constrained magnetstein
for s in constrained magnetstein
do
    fbr 0.01 $s
done

# 4. FBr with max_peak_fraction 0.001 (96% of the signal, 4908-8011 points per
#    spectrum). Slowest by far; runs last.
# for s in deconv constrained magnetstein
# for s in constrained magnetstein
# do
#     fbr 0.001 $s
# done
