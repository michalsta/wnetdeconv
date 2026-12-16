# Runs mixture_2D_with_noise.py (full-grid noise pipeline) on three FBrCl_asm preprocessings for
# the simulated mixture seeds 1-4, with the default noise seed 0. The mixture is built from the raw
# component grids in Data/FBrCl_asm/2D/components; the proportions of a seed are drawn as in
# utils.generate_mixture_from_components and written to simulated_gt.csv in the results folder.
#
# Position scaling of the 2D spectra (passed as -scale_nucl): 'none', or e.g. 13C=10.
# Override with e.g. SCALE=13C=10 sh mixture_2D_with_noise_fbrcl_asm_seeds.sh
SCALE=${SCALE:-none}
# Worker processes for the SNR levels of one run (passed as -j): 1 = sequential,
# 0 = one per CPU. Override with e.g. JOBS=4 sh mixture_2D_with_noise_fbrcl_asm_seeds.sh
JOBS=${JOBS:-12}

SOLVERS="constrained magnetstein"
SEEDS="1 2 3 4"
NOISE_SEED=0

MD=0.1
MTD=0.05
MTD_TH=0.05
P=1

# One run per line: results folder under Results/FBrCl_asm/, processing (-preprocess) and
# max_peak_fraction. The min-baseline mixture keeps up to the whole 65 k-point grid at low SNR.
DATASETS="
2D_baseline_correction_min min 0.1
2D_baseline_median median 0.1
2D_clipped_thr_5 clip_thr_5 0.0
"

for seed in $SEEDS
do
    for s in $SOLVERS
    do
        echo "$DATASETS" | while read folder processing mpf
        do
            case "$folder" in ""|\#*) continue ;; esac
            echo "=== FBrCl_asm/$folder ($processing) solver $s seed $seed noise_seed $NOISE_SEED mpf $mpf"
            python mixture_2D_with_noise.py -scale_nucl "$SCALE" "Data/FBrCl_asm/2D/components" "Results/FBrCl_asm/${folder}" $s \
                -preprocess $processing -seed $seed -noise_seed $NOISE_SEED \
                -md $MD -mpf $mpf -mtd $MTD -mtd_th $MTD_TH -p $P -ct -j $JOBS
        done
    done
done
