# Runs mixture_2D_with_noise.py on three FBrCl_asm preprocessings for the simulated
# mixture seeds 1-4, with the default noise seed 0.
# The mixture of a seed that does not exist yet (simulated_mixture_{seed}.csv and
# simulated_gt_{seed}.csv next to the components folder) is generated on the first
# run for that folder and reused afterwards.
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

# One dataset per line: folder under Data/ and Results/, and its max_peak_fraction
# (the value used for that dataset in the earlier runs).
DATASETS="
FBrCl_asm/2D_baseline_correction_min 0.1
FBrCl_asm/2D_baseline_median 0.1
FBrCl_asm/2D_clipped_thr_5 0.0
"

for seed in $SEEDS
do
    for s in $SOLVERS
    do
        echo "$DATASETS" | while read folder mpf
        do
            case "$folder" in ""|\#*) continue ;; esac
            echo "=== $folder solver $s seed $seed noise_seed $NOISE_SEED mpf $mpf"
            python mixture_2D_with_noise.py -scale_nucl "$SCALE" "Data/${folder}/components" "Results/${folder}" $s \
                -seed $seed -noise_seed $NOISE_SEED \
                -md $MD -mpf $mpf -mtd $MTD -mtd_th $MTD_TH -p $P -ct -j $JOBS
        done
    done
done
