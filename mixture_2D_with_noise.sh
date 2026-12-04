# Position scaling of the 2D spectra (passed as -scale_nucl): 'none', or e.g. 13C=10
# to divide the 13C axis by 10. A scaling other than 'none' is appended to the
# results folder name. Override with e.g. SCALE=13C=10 sh mixture_2D_with_noise.sh
SCALE=${SCALE:-none}

SEED=${SEED:-0}
NOISE_SEED=${NOISE_SEED:-0}
# Worker processes for the SNR levels of one run (passed as -j): 1 = sequential,
# 0 = one per CPU. Override with e.g. JOBS=4 sh mixture_2D_with_noise.sh
JOBS=${JOBS:-12}

# MTD=$1
# MTD_TH=$2
# P=$3
MTD=0.05
MTD_TH=0.05
P=1
echo $MTD $MTD_TH $P
echo "seed $SEED"
echo "noise seed $NOISE_SEED"
echo "jobs $JOBS"

# One dataset per line: folder under Data/ and Results/, and its max_peak_fraction
# (the value used for that dataset in the earlier runs). Lines starting with # are
# skipped.
DATASETS="
# done (Results/, noise clip, SNR 2-100):
# 2DHSQC/2D_abs 0.01
# FBr/2D_baseline_correction_min 0.05
# FBrCl_asm/2D_baseline_correction_min 0.1
# FBrCl_benzen/2D_baseline_correction_min 0.15
2DHSQC/2D_baseline_median 0.01
FBr/2D_baseline_median 0.05
FBrCl_asm/2D_baseline_median 0.1
FBrCl_benzen/2D_baseline_median 0.15
FBr/2D_clipped 0.01
FBrCl_asm/2D_clipped_thr_5 0.0
FBrCl_benzen/2D_clipped_thr_5 0.0
"

# There is a problem with 2DHSQC results -  error stays large

for s in constrained magnetstein
do
    echo "$DATASETS" | while read folder mpf
    do
        case "$folder" in ""|\#*) continue ;; esac
        python mixture_2D_with_noise.py -scale_nucl "$SCALE" "Data/${folder}/components" "Results/${folder}" $s -seed $SEED -noise_seed $NOISE_SEED -md 0.1 -mpf $mpf -mtd $MTD -mtd_th $MTD_TH -p $P -ct -j $JOBS
    done
done
