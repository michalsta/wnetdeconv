# SNR sweeps (mixture_2D_with_noise.py -legacy -file_mixture) with the legacy construction that
# loads the saved mixture: simulated_mixture.csv (or simulated_mixture_{seed}.csv) next to the
# components folder (the weighted sum of the unfiltered, normalised preprocessed components) is
# loaded and cut with max_peak_fraction as a whole, and Gaussian noise
# (sigma = max mixture intensity / SNR) is added only at the remaining points; negative noisy
# intensities are clipped (-noise clip). The components are loaded with max_peak_fraction and
# normalised. With max_peak_fraction 0 nothing is cut, so the result equals that of
# mixture_2D_with_noise_legacy.sh (the clipped_thr_5 lines).
# Results: Results/<folder>/T2/gaussian_noise_mixture/cutting_plane/..._noise_clip_<solver>_file_mixture.
#
# Position scaling of the 2D spectra (passed as -scale_nucl): 'none', or e.g. 13C=10.
# Override with e.g. SCALE=13C=10 sh mixture_2D_with_noise_legacy_file_mixture.sh
SCALE=${SCALE:-none}

SEED=${SEED:-0}
NOISE_SEED=${NOISE_SEED:-0}
# Worker processes for the SNR levels of one run (passed as -j): 1 = sequential,
# 0 = one per CPU. Override with e.g. JOBS=4 sh mixture_2D_with_noise_legacy_file_mixture.sh
JOBS=${JOBS:-12}

MTD=0.05
MTD_TH=0.05
P=1
echo "legacy construction: mixture loaded from the file and cut as a whole"
echo $MTD $MTD_TH $P
echo "seed $SEED"
echo "noise seed $NOISE_SEED"
echo "jobs $JOBS"

# One dataset per line: preprocessed folder under Data/ and Results/, and its max_peak_fraction.
# Lines starting with # are skipped.
# 2DHSQC/2D_baseline_median was removed on 2026-12-16: median baseline correction leaves
# negative intensities in it.
DATASETS="
2DHSQC/2D_abs 0.01
FBr/2D_baseline_correction_min 0.05
FBrCl_asm/2D_baseline_correction_min 0.1
FBrCl_benzen/2D_baseline_correction_min 0.15
FBr/2D_baseline_median 0.05
FBrCl_asm/2D_baseline_median 0.1
FBrCl_benzen/2D_baseline_median 0.15
FBr/2D_clipped 0.01
FBrCl_asm/2D_clipped_thr_5 0.0
FBrCl_benzen/2D_clipped_thr_5 0.0
"

for s in constrained magnetstein
do
    echo "$DATASETS" | while read folder mpf
    do
        case "$folder" in ""|\#*) continue ;; esac
        python mixture_2D_with_noise.py -legacy -file_mixture -scale_nucl "$SCALE" "Data/${folder}/components" "Results/${folder}" $s \
            -seed $SEED -noise_seed $NOISE_SEED -noise clip -md 0.1 -mpf $mpf -mtd $MTD -mtd_th $MTD_TH -p $P -ct -j $JOBS
    done
done
