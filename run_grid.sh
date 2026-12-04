# J: number of worker processes per grid (see run_grid_gt.sh for the timings
# behind this value). Override with e.g. J=8 sh run_grid.sh
# Runs resume by default: rerunning after a kill skips grid points already in
# the CSV. Add -fresh to a line to recompute its grid from scratch.
# Position scaling of the 2D spectra (passed as -scale_nucl): 'none', or e.g. 13C=10
# to divide the 13C axis by 10. A scaling other than 'none' is appended to the
# results folder name. Override with e.g. SCALE=13C=10 sh run_grid.sh
SCALE=${SCALE:-none}

J=${J:-12}

for s in deconv constrained magnetstein
do 
    # python run_grid.py -scale_nucl "$SCALE" "Data/2DHSQC/2D_abs" "Results/2DHSQC/2D_abs" $s -md 0.1 -mpf 0.01 -v -j $J
    # python run_grid.py -scale_nucl "$SCALE" "Data/2DHSQC/2D_abs" "Results/2DHSQC/2D_abs" $s -md 0.1 -mpf 0.05 -v -j $J
 
    # cutting plane
    python run_grid.py -scale_nucl "$SCALE" "Data/2DHSQC/2D_abs" "Results_2/2DHSQC/2D_abs" $s -md 0.1 -mpf 0.01 -v -ct -j $J
    python run_grid.py -scale_nucl "$SCALE" "Data/2DHSQC/2D_abs" "Results_2/2DHSQC/2D_abs" $s -md 0.1 -mpf 0.05 -v -ct -j $J
done

# for s in deconv constrained magnetstein
# do 
#     python run_grid.py -scale_nucl "$SCALE" "Data/FBr/2D_baseline_correction_min/components" "Results/FBr/2D_baseline_correction_min" $s -md 0.1 -mpf 0.05 -v -j $J
#     python run_grid.py -scale_nucl "$SCALE" "Data/FBr/2D_baseline_correction_min/components" "Results/FBr/2D_baseline_correction_min" $s -md 0.1 -mpf 0.1 -v -j $J
    
#     # cutting plane
#     python run_grid.py -scale_nucl "$SCALE" "Data/FBr/2D_baseline_correction_min/components" "Results/FBr/2D_baseline_correction_min" $s -md 0.1 -mpf 0.05 -v -ct -j $J
#     python run_grid.py -scale_nucl "$SCALE" "Data/FBr/2D_baseline_correction_min/components" "Results/FBr/2D_baseline_correction_min"  $s -md 0.1 -mpf 0.1 -v -ct -j $J
# done

# for s in deconv constrained magnetstein
# do 
#     python run_grid.py -scale_nucl "$SCALE" "Data/FBrCl_asm/2D_baseline_correction_min/components" "Results/FBrCl_asm/2D_baseline_correction_min" $s -md 0.1 -mpf 0.1 -v -j $J
#     python run_grid.py -scale_nucl "$SCALE" "Data/FBrCl_asm/2D_baseline_correction_min/components" "Results/FBrCl_asm/2D_baseline_correction_min"  $s -md 0.1 -mpf 0.2 -v -j $J

#     # cutting plane
#     python run_grid.py -scale_nucl "$SCALE" "Data/FBrCl_asm/2D_baseline_correction_min/components" "Results/FBrCl_asm/2D_baseline_correction_min"  $s -md 0.1 -mpf 0.1 -v -ct -j $J
#     python run_grid.py -scale_nucl "$SCALE" "Data/FBrCl_asm/2D_baseline_correction_min/components" "Results/FBrCl_asm/2D_baseline_correction_min"  $s -md 0.1 -mpf 0.2 -v -ct -j $J

# done

# for s in deconv constrained magnetstein
# do 
#     python run_grid.py -scale_nucl "$SCALE" "Data/FBrCl_benzen/2D_baseline_correction_min/components" "Results/FBrCl_benzen/2D_baseline_correction_min" $s -md 0.1 -mpf 0.15 -v -j $J
    
#     # cutting plane
#     python run_grid.py -scale_nucl "$SCALE" "Data/FBrCl_benzen/2D_baseline_correction_min/components" "Results/FBrCl_benzen/2D_baseline_correction_min" $s -md 0.1 -mpf 0.15 -v -ct -j $J
# done


