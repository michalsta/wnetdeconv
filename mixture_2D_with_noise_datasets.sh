# Configuration of mixture_2D_with_noise runs, one call per dataset, repeated for every
# solver, mixture seed and noise seed below.
# See mixture_2D_with_noise_run.sh for the meaning of each option.

SOLVERS="magnetstein"
SEEDS="0 1 2 3 4"
NOISE_SEEDS="0"
# Worker processes for the SNR levels of each run: 1 = sequential, 0 = one per CPU.
JOBS=${JOBS:-1}

for solver in $SOLVERS
do
for seed in $SEEDS
do
for noise_seed in $NOISE_SEEDS
do
    sh mixture_2D_with_noise_run.sh \
        -dataset 2DHSQC/2D_abs \
        -mpf 0.01 -md 0.1 -mtd 0.05 -mtd_th 0.05 -p 1 -scale none -noise clip -ct \
        -solver $solver -seed $seed -noise_seed $noise_seed -j $JOBS

    sh mixture_2D_with_noise_run.sh \
        -dataset FBr/2D_baseline_correction_min \
        -mpf 0.05 -md 0.1 -mtd 0.05 -mtd_th 0.05 -p 1 -scale none -noise clip -ct \
        -solver $solver -seed $seed -noise_seed $noise_seed -j $JOBS

    sh mixture_2D_with_noise_run.sh \
        -dataset FBrCl_asm/2D_baseline_correction_min \
        -mpf 0.1 -md 0.1 -mtd 0.05 -mtd_th 0.05 -p 1 -scale none -noise clip -ct \
        -solver $solver -seed $seed -noise_seed $noise_seed -j $JOBS

    sh mixture_2D_with_noise_run.sh \
        -dataset FBrCl_benzen/2D_baseline_correction_min \
        -mpf 0.15 -md 0.1 -mtd 0.05 -mtd_th 0.05 -p 1 -scale none -noise clip -ct \
        -solver $solver -seed $seed -noise_seed $noise_seed -j $JOBS
done
done
done
