# Run mixture_2D_with_noise.py once (full-grid noise pipeline): one dataset, one processing,
# one solver, one mixture seed and one noise seed.
#
# Usage:
#   sh mixture_2D_with_noise_run.sh -dataset DATASET -folder FOLDER -preprocess PROCESSING \
#       -mpf MPF -mtd MTD -mtd_th MTD_TH -p P [options]
#
# Required:
#   -dataset      dataset under Data/ and Results/, e.g. FBrCl_asm (raw components are read
#                 from Data/<dataset>/2D/components)
#   -folder       results folder under Results/<dataset>/, e.g. 2D_clipped_thr_5
#   -preprocess   processing of the components and of the noisy mixture: abs, min, median,
#                 median_thr_K, clip or clip_thr_K
#   -mpf          max_peak_fraction
#   -mtd          MTD, kappa_mixture
#   -mtd_th       MTD_TH, kappa_components
#   -p            Wasserstein transport order
# Optional:
#   -md           max_distance (default 0.1)
#   -scale        position scaling passed as -scale_nucl: 'none' or e.g. 13C=10 (default none)
#   -solver       deconv, constrained or magnetstein (default magnetstein)
#   -seed         mixture seed (default 0)
#   -noise_seed   noise seed (default 0)
#   -ct           optimize with cutting_plane
#   -j            worker processes for the SNR levels: 1 = sequential, 0 = one per CPU (default 1)

DATASET=""
FOLDER=""
PREPROCESS=""
MPF=""
MTD=""
MTD_TH=""
P=""
MD=0.1
SCALE=none
SOLVER=magnetstein
SEED=0
NOISE_SEED=0
CT=""
JOBS=1

while [ $# -gt 0 ]
do
    case "$1" in
        -dataset)     DATASET=$2; shift 2 ;;
        -folder)      FOLDER=$2; shift 2 ;;
        -preprocess)  PREPROCESS=$2; shift 2 ;;
        -mpf)         MPF=$2; shift 2 ;;
        -mtd)         MTD=$2; shift 2 ;;
        -mtd_th)      MTD_TH=$2; shift 2 ;;
        -p)           P=$2; shift 2 ;;
        -md)          MD=$2; shift 2 ;;
        -scale)       SCALE=$2; shift 2 ;;
        -solver)      SOLVER=$2; shift 2 ;;
        -seed)        SEED=$2; shift 2 ;;
        -noise_seed)  NOISE_SEED=$2; shift 2 ;;
        -ct)          CT=-ct; shift ;;
        -j)           JOBS=$2; shift 2 ;;
        *) echo "unknown argument: $1" >&2; exit 1 ;;
    esac
done

for name in DATASET FOLDER PREPROCESS MPF MTD MTD_TH P
do
    eval value=\$$name
    if [ -z "$value" ]; then
        echo "missing required argument: -$(echo $name | tr 'A-Z' 'a-z')" >&2
        exit 1
    fi
done

echo "dataset=$DATASET folder=$FOLDER preprocess=$PREPROCESS mpf=$MPF md=$MD mtd=$MTD mtd_th=$MTD_TH p=$P scale=$SCALE ct=$([ -n "$CT" ] && echo on || echo off)"
echo "solver=$SOLVER seed=$SEED noise_seed=$NOISE_SEED jobs=$JOBS"

python mixture_2D_with_noise.py -scale_nucl "$SCALE" "Data/${DATASET}/2D/components" "Results/${DATASET}/${FOLDER}" $SOLVER \
    -preprocess $PREPROCESS -seed $SEED -noise_seed $NOISE_SEED \
    -md $MD -mpf $MPF -mtd $MTD -mtd_th $MTD_TH -p $P $CT -j $JOBS
