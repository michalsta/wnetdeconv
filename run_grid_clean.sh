# J: number of worker processes per grid (see run_grid_gt.sh for the timings
# behind this value). Override with e.g. J=8 sh run_grid.sh
# Runs resume by default: rerunning after a kill skips grid points already in
# the CSV. Add -fresh to a line to recompute its grid from scratch.
# Position scaling of the 2D spectra (passed as -scale_nucl): 'none', or e.g. 13C=10
# to divide the 13C axis by 10. A scaling other than 'none' is appended to the
# results folder name. Override with e.g. SCALE=13C=10 sh run_grid.sh
SCALE=${SCALE:-none}

J=${J:-12}
MD=0.1

run () {
    # $1 = dataset, $2 = max_peak_fraction, $3 = solver, $4 = extra options,
    # $5 = baseline suffix 
    baseline=${baseline:-baseline_correction_min}
    python run_grid_clean.py -scale_nucl "$SCALE" \
        "Data/$1/2D_$baseline/components" \
        "Results/$1/2D_$baseline" \
        $3 -md $MD -mpf $2 -v -ct -j $J $4
}

# for s in deconv constrained magnetstein
for s in constrained magnetstein
do 
    for mpf in 0.01 0.05
    do 
    # python run_grid_clean.py -scale_nucl "$SCALE" "Data/2DHSQC/2D_abs" "Results_2/2DHSQC/2D_abs" $s -md $MD -mpf $mpf -ct -j $J
    run 2DHSQC $mpf $s "" "abs"
    done

    for mpf in 0.1 0.2
    do 
    # python run_grid_clean.py -scale_nucl "$SCALE" "Data/FBrCl_asm/2D_baseline_correction_min/components" "Results/FBrCl_asm/2D_baseline_correction_min"  $s -md 0.1 -mpf $mpf -ct -j $J
    run FBrCl_asm $mpf $s 
    done

    for mpf in 0.05 0.1
    do
    # python run_grid_clean.py -scale_nucl "$SCALE" "Data/FBr/2D_baseline_correction_min/components" "Results/FBr/2D_baseline_correction_min"  $s -md 0.1 -mpf $mpf -ct -j $J
    run FBr $mpf $s 
    done

    # python run_grid_clean.py -scale_nucl "$SCALE" "Data/FBrCl_benzen/2D_baseline_correction_min/components" "Results/FBrCl_benzen/2D_baseline_correction_min" $s -md 0.1 -mpf 0.15 -ct -j $J
    run FBrCl_benzen 0.15 $s
done



