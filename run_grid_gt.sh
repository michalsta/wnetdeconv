# Grid search over experimental/theoretical trash costs (run_grid_gt.py).
#
# J: number of worker processes per grid. On an 18-core machine (6 performance +
# 12 efficiency cores) a 400-point grid ran fastest with 14 workers; the
# run_grid_gt.py default (all 18 cores) was ~40% slower. Override with e.g.
#   J=8 sh run_grid_gt.sh
# Runs resume by default: rerunning after a kill skips grid points already in
# the CSV. Add -fresh to a line to recompute its grid from scratch.
# J=${J:-14}
# Position scaling of the 2D spectra (passed as -scale_nucl): 'none', or e.g. 13C=10
# to divide the 13C axis by 10. A scaling other than 'none' is appended to the
# results folder name. Override with e.g. SCALE=13C=10 sh run_grid_gt.sh
SCALE=${SCALE:-none}

J=${J:-12}

for s in deconv constrained magnetstein
do
    for m in 0.1 0.05
    do
    echo $m
    python run_grid_gt.py -scale_nucl "$SCALE" "Data/FBrCl_asm/2D_baseline_correction_min/components" "Data/FBrCl_asm/2D_baseline_correction_min/mixture_1_1_1.csv" "Data/FBrCl_asm/mixture_1_1_1_gt.csv" "Results/FBrCl_asm/2D_baseline_correction_min" $s -md 0.1 -mpf $m -v -ct -j $J
    python run_grid_gt.py -scale_nucl "$SCALE" "Data/FBrCl_asm/2D_baseline_correction_min/components" "Data/FBrCl_asm/2D_baseline_correction_min/mixture_10_5_1.csv" "Data/FBrCl_asm/mixture_10_5_1_gt.csv" "Results/FBrCl_asm/2D_baseline_correction_min" $s -md 0.1 -mpf $m -v -ct -j $J
    done
done

for s in deconv constrained magnetstein
do
    python run_grid_gt.py -scale_nucl "$SCALE" "Data/FBr/2D_baseline_correction_min/components" "Data/FBr/2D_baseline_correction_min/mixture.csv" "Data/FBr/mixture_gt.csv" "Results/FBr/2D_baseline_correction_min/" $s -md 0.1 -mpf 0.05 -v -ct -j $J
done

for s in deconv constrained magnetstein
do
    python run_grid_gt.py -scale_nucl "$SCALE" "Data/FBrCl_benzen/2D_baseline_correction_min/components" "Data/FBrCl_benzen/2D_baseline_correction_min/mixture_1_1_1.csv.gz" "Data/FBrCl_benzen/mixture_1_1_1_gt.csv" "Results/FBrCl_benzen/2D_baseline_correction_min" $s -md 0.1 -mpf 0.15 -v -ct -j $J
    python run_grid_gt.py -scale_nucl "$SCALE" "Data/FBrCl_benzen/2D_baseline_correction_min/components" "Data/FBrCl_benzen/2D_baseline_correction_min/mixture_10_5_1.csv.gz" "Data/FBrCl_benzen/mixture_10_5_1_gt.csv" "Results/FBrCl_benzen/2D_baseline_correction_min" $s -md 0.1 -mpf 0.15 -v -ct -j $J
done
