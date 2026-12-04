# Grid search over experimental/theoretical trash costs on 1D 1H spectra
# (run_grid_gt_1D.py) for the FBrCl_benzen and FBr datasets.
#
# Override defaults with environment variables, e.g.
#   SOLVERS="magnetstein constrained" NTS="3 5" J=8 sh run_grid_gt_1D.sh
# Runs resume by default; add -fresh to recompute a grid from scratch.
J=${J:-12}
SOLVERS=${SOLVERS:-magnetstein}
NTS=${NTS:-3}
MD=0.1

# $1 = dataset folder name, $2 = mixture name, remaining arguments are passed to run_grid_gt_1D.py
run () {
    dataset=$1; mixture=$2; shift 2
    python run_grid_gt_1D.py "Data/$dataset/1D/components" "Data/$dataset/1D/$mixture.csv" \
        "Data/$dataset/${mixture}_gt.csv" "Results/$dataset/1D" \
        $s -mpf 0 -md $MD -v -ct -j $J "$@"
}

for s in $SOLVERS
do
    # FBrCl_benzen: full spectra (6.35-8.01 ppm) with a baseline offset of -0.13..-0.32,
    # so the median baseline is subtracted and points below NTS * sigma are removed.
    # Point spacing 0.00041 ppm, mixture/component peaks misaligned by 0-3 points,
    # lines 0.0045-0.0073 ppm wide (FWHM). Below ~0.0003 ppm and above ~0.006 ppm the
    # proportions no longer change; above ~0.03 ppm the decoy components
    # (difluorobenzene) start to receive weight. Grid: 20 log-spaced values, 0.0002-0.02 ppm.
    for k in $NTS
    do
        for m in mixture_10_5_1 mixture_1_1_1
        do
            run FBrCl_benzen $m -nts $k -grid_log -grid_min 0.0002 -grid_max 0.02 -grid_n 20
        done
    done

    # FBr: spectra cropped to the signal region (~7.0-7.7 ppm), baseline already at zero
    # (most negative point -0.019 against maxima of 23-49). The median of a cropped
    # spectrum lies in the peak wings, so no baseline is subtracted and only negative
    # points are removed (-nts 0).
    # Mixture peaks are shifted by +0.026..+0.042 ppm relative to the components
    # (lines 0.0057-0.0069 ppm wide), so trash costs must exceed these shifts:
    # below ~0.01 ppm most signal is trashed, between 0.01 and 0.1 ppm the result is
    # unstable, and from ~0.12 ppm on everything is transported (plateau).
    # Grid: 20 log-spaced values, 0.002-0.3 ppm.
    run FBr mixture -no_baseline -nts 0 -grid_log -grid_min 0.002 -grid_max 0.3 -grid_n 20
done
