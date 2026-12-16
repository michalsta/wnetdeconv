# SNR sweeps (mixture_2D_with_noise.py) with the full-grid noise pipeline: the mixture is built
# from the raw component grids (Data/<dataset>/2D/components), noise is added to every grid point,
# and the noisy mixture is processed like the components (-preprocess), then cut with
# max_peak_fraction as a whole. Results: Results/<dataset>/<folder>/T2/gaussian_noise_full_grid.
#
# Position scaling of the 2D spectra (passed as -scale_nucl): 'none', or e.g. 13C=10
# to divide the 13C axis by 10. A scaling other than 'none' is appended to the
# results folder name. Override with e.g. SCALE=13C=10 sh mixture_2D_with_noise.sh
SCALE=${SCALE:-none}

SEED=${SEED:-0}
NOISE_SEED=${NOISE_SEED:-0}
# Worker processes for the SNR levels of one run (passed as -j): 1 = sequential,
# 0 = one per CPU. Override with e.g. JOBS=4 sh mixture_2D_with_noise.sh
JOBS=${JOBS:-12}

MTD=0.05
MTD_TH=0.05
P=1
echo $MTD $MTD_TH $P
echo "seed $SEED"
echo "noise seed $NOISE_SEED"
echo "jobs $JOBS"

# One run per line: dataset, results folder under Results/<dataset>/, processing (-preprocess)
# and max_peak_fraction. Lines starting with # are skipped.
# With noise on the full grid the abs and min-baseline configurations keep most of the grid
# after the max_peak_fraction cut at low SNR (2DHSQC abs: 0.7-2.0 M points for SNR 100-2;
# FBr min: up to 233 k; FBrCl min: up to 65 k). They are still fast (2026-12-16: one 2DHSQC abs
# solve at SNR 2 took 1.9 s and 1.1 GiB; all ten runs x two solvers took under a minute), but
# each worker holds its own copy, so reduce JOBS if memory is short.
# 2DHSQC has only the abs configuration: its raw mixture is dominated by negative intensities,
# which the full-grid simulation accepts only with abs processing (the 2D_baseline_median
# dataset was removed on 2026-12-16 because median baseline correction leaves them in place).
DATASETS="
2DHSQC 2D_abs abs 0.01
FBr 2D_baseline_correction_min min 0.05
FBrCl_asm 2D_baseline_correction_min min 0.1
FBrCl_benzen 2D_baseline_correction_min min 0.15
FBr 2D_baseline_median median 0.05
FBrCl_asm 2D_baseline_median median 0.1
FBrCl_benzen 2D_baseline_median median 0.15
FBr 2D_clipped clip 0.01
FBrCl_asm 2D_clipped_thr_5 clip_thr_5 0.0
FBrCl_benzen 2D_clipped_thr_5 clip_thr_5 0.0
"

for s in constrained magnetstein
do
    echo "$DATASETS" | while read dataset folder processing mpf
    do
        case "$dataset" in ""|\#*) continue ;; esac
        python mixture_2D_with_noise.py -scale_nucl "$SCALE" "Data/${dataset}/2D/components" "Results/${dataset}/${folder}" $s \
            -preprocess $processing -seed $SEED -noise_seed $NOISE_SEED -md 0.1 -mpf $mpf -mtd $MTD -mtd_th $MTD_TH -p $P -ct -j $JOBS
    done
done
