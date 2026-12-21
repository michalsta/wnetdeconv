# Intensity ground truth for the terpenes 2D HSQC mixtures

This note documents how `Data/Terpenes/mixture_{k}_gt_intensity.csv` (k = 1..5) is
computed, with every value used in the computation. All values below were
reproduced from the files in the repository; the reproduced fractions agree with
the stored CSV files to within 1e-16.

## 1. What the file contains

Each file holds one row: the fraction of the mixture's total HSQC signal intensity
that belongs to each of the four components (alpha-terpinolene, beta-caryophyllene,
limonene, nerol). The four values sum to 1.

The solvers normalise every spectrum (components and mixture) to unit total
intensity before fitting, so the proportions they return are signal-intensity
fractions. `mixture_{k}_gt_intensity.csv` is the ground truth on that scale.
`mixture_{k}_gt.csv` is the ground truth on the molar scale (section 6).

## 2. Notation

| symbol | meaning |
|---|---|
| n = 1..5 | solution (mixture) index |
| m | component index: alpha-terpinolene, beta-caryophyllene, limonene, nerol |
| A[n, m] | concentration of component m in solution n, in mM (mixing matrix) |
| S_m(p) | intensity of the pure spectrum of component m at grid point p, after preprocessing |
| \|S_m\| | total intensity of component m: sum over p of S_m(p) |
| X_n | spectrum of mixture n |
| w[n, m] | intensity ground truth (content of `mixture_{n}_gt_intensity.csv`) |
| c[n, m] | molar ground truth (content of `mixture_{n}_gt.csv`) |

## 3. Model

The bifrost dataset assumes the linear mixing model

$$X_n(p) = \sum_m A[n, m]\, S_m(p).$$

Summing over all grid points p gives the total intensity of mixture n:

$$|X_n| = \sum_m A[n, m]\,|S_m|,$$

and the part of that total contributed by component m is A[n, m] |S_m|.

## 4. Formula

$$w[n, m] = \frac{A[n, m]\,|S_m|}{\sum_{k} A[n, k]\,|S_k|}$$

The denominator is the total intensity of mixture n predicted by the model, not the
measured total |X_n| (see section 7).

## 5. Inputs and their values

### 5.1 Mixing matrix A

Source: variable `A` in `Data/Data_bifrost_terpenes_US/Data2D/Terpenes_US_2D.mat`,
shape (5, 4). The columns in the `.mat` file are ordered limonene, nerol,
alpha-terpinolene, beta-caryophyllene; they are reordered with
`MAT_COLUMNS = [2, 3, 0, 1]`. Values in mM:

| solution | α-terpinolene | β-caryophyllene | limonene | nerol |
| --- | --- | --- | --- | --- |
| 1 | 8.78 | 10.87 | 23.3 | 26.0 |
| 2 | 15.5 | 15.0 | 17.1 | 11.931 |
| 3 | 18.89 | 4.67 | 9.05 | 14.23 |
| 4 | 13.54 | 11.96 | 20.99 | 6.86 |
| 5 | 10.81 | 13.15 | 4.88 | 9.01 |

Nerol in solution 2 is 11.931 in the `.mat` file and 11.93 in
`Data/Data_bifrost_terpenes_US/mixtures_gt.csv` and in Table 1 of the paper. The
`.mat` value is the one used.

### 5.2 Pure component spectra S_m

1. **Export from the `.mat` file.**
   `Data/Data_bifrost_terpenes_US/ScriptData2D/Python/terpenes2D_to_csv.py` writes
   variable `S` (shape (4, 1024, 2048); 1024 13C points × 2048 1H points =
   2,097,152 grid points per spectrum) to `Data/Terpenes/2D/components/{name}.csv.gz`.
   Axes are converted from Hz to ppm with 150.86 MHz (13C) and 600.0 MHz (1H).
   Intensities are written with `float_format="%.10g"` (10 significant digits).
2. **Preprocessing.** `preprocess.py` with `clip_negative=True`,
   `noise_threshold_sigma=5`, `correct_baseline=False`, `absolute=False`
   (function `clip_negative_intensities`). For each spectrum separately:
   - the noise level is estimated on the full grid, before clipping, as
     σ = 1.4826 · median(|I − median(I)|) (`estimate_noise_sigma`);
   - negative intensities are set to 0;
   - a point is kept if its intensity is > 0 and ≥ 5σ.

   The output is `Data/Terpenes/2D_clipped_thr_5/components/{name}.csv.gz`
   (columns `13C`, `1H`, `i`).
3. **No further cut.** `max_peak_fraction` = 0: no points are removed at load time.

### 5.3 Total intensities |S_m|

|S_m| is the sum of column `i` of
`Data/Terpenes/2D_clipped_thr_5/components/{name}.csv.gz`.

| component | σ (MAD) | threshold 5σ | points kept (of 2,097,152) | \|S_m\| | \|S_m\| / \|S_limonene\| |
| --- | --- | --- | --- | --- | --- |
| α-terpinolene | 759.825525 | 3799.127625 | 3,166 | 97107595.29543999 | 0.864093 |
| β-caryophyllene | 470.248392 | 2351.241961 | 11,949 | 257527369.834767 | 2.291558 |
| limonene | 115.339727 | 576.698635 | 10,648 | 112380911.10480839 | 1.000000 |
| nerol | 563.834811 | 2819.174055 | 4,189 | 120385348.822449 | 1.071226 |

Per mM, beta-caryophyllene gives about 2.29 times the total signal of limonene, so
the intensity and molar ground truths differ most for that component.

## 6. Computation

### 6.1 Products A[n, m] |S_m| and their row sums

| solution | α-terpinolene | β-caryophyllene | limonene | nerol | sum |
| --- | --- | --- | --- | --- | --- |
| 1 | 852604686.7 | 2799322510 | 2618475229 | 3130019069 | 9400421495 |
| 2 | 1505167727 | 3862910548 | 1921713580 | 1436317597 | 8726109451 |
| 3 | 1834362475 | 1202652817 | 1017047245 | 1713083514 | 5767146052 |
| 4 | 1314836840 | 3080027343 | 2358875324 | 825843492.9 | 7579583001 |
| 5 | 1049733105 | 3386484913 | 548418846.2 | 1084671993 | 6069308858 |

(rounded to 10 significant digits; the computation uses full double precision)

### 6.2 Result: w[n, m] (content of `mixture_{n}_gt_intensity.csv`)

| solution | α-terpinolene | β-caryophyllene | limonene | nerol |
| --- | --- | --- | --- | --- |
| 1 | 0.09069855933102428 | 0.2977869143011944 | 0.2785487044550144 | 0.3329658219127669 |
| 2 | 0.17249012695528032 | 0.44268417317969927 | 0.22022570202890593 | 0.16459999783611445 |
| 3 | 0.3180710976884965 | 0.20853517604523147 | 0.1763519141731773 | 0.2970418120930947 |
| 4 | 0.1734708677518641 | 0.4063584161564041 | 0.3112143931827276 | 0.10895632290900432 |
| 5 | 0.17295760189192264 | 0.5579687890019073 | 0.09035935706402794 | 0.1787142520421422 |

### 6.3 Comparison with the molar ground truth

The molar ground truth `mixture_{n}_gt.csv` is the row-normalised mixing matrix:

$$c[n, m] = \frac{A[n, m]}{\sum_k A[n, k]}.$$

The two are related one-to-one through |S_m|:

$$w[n, m] = \frac{c[n, m]\,|S_m|}{\sum_k c[n, k]\,|S_k|}, \qquad
c[n, m] = \frac{w[n, m] / |S_m|}{\sum_k w[n, k] / |S_k|}.$$

The second formula is also how solver estimates (signal fractions) are converted to
molar fractions (`concentration_fractions()` in `terpenes_bifrost.py`, and
`plot_terpenes_parity.py`).

Both, in %:

| solution | α-terp. molar | α-terp. intensity | β-caryo. molar | β-caryo. intensity | limonene molar | limonene intensity | nerol molar | nerol intensity |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 12.73 | 9.07 | 15.77 | 29.78 | 33.79 | 27.85 | 37.71 | 33.30 |
| 2 | 26.04 | 17.25 | 25.20 | 44.27 | 28.72 | 22.02 | 20.04 | 16.46 |
| 3 | 40.33 | 31.81 | 9.97 | 20.85 | 19.32 | 17.64 | 30.38 | 29.70 |
| 4 | 25.38 | 17.35 | 22.42 | 40.64 | 39.34 | 31.12 | 12.86 | 10.90 |
| 5 | 28.56 | 17.30 | 34.74 | 55.80 | 12.89 | 9.04 | 23.80 | 17.87 |

## 7. Dependence on preprocessing and caveats

- **The stored files are valid only for K = 5, `max_peak_fraction` = 0.** |S_m|
  depends on the noise threshold and the peak cut, so w does too. Largest change
  of any w[n, m] relative to the stored files:

  | setting | max \|Δw\| |
  | --- | --- |
  | K = 4, mpf = 0 | 0.24 pp |
  | K = 6, mpf = 0 | 0.18 pp |
  | K = 5, mpf = 0.01 | 2.33 pp |

  For other settings the ground truth is recomputed with the same formula and
  the matching |S_m| (`terpenes_gt(k, max_peak)` in
  `Notebooks/Grid_2D_real_mixtures_clipped.ipynb`, suffix `gt_intensity_matched`).
  The molar ground truth does not depend on preprocessing, but converting solver
  estimates to molar fractions uses the same |S_m|.
- **The model's predicted mixture totals do not match the measured totals
  exactly.** With |X_n| the total intensity of
  `Data/Terpenes/2D_clipped_thr_5/mixture_{n}.csv.gz`, the ratio
  r_n = |X_n| / Σ_m A[n, m] |S_m| is 0.9396, 0.8909, 0.8725, 0.7733, 0.8251 for
  n = 1..5 (relative to its mean: 1.092, 1.036, 1.014, 0.899, 0.959). The same
  pattern appears in plain sums of the raw `.mat` arrays (1.095, 1.025, 0.991, 0.904,
  0.985 relative to the mean), so it is not caused by the preprocessing. A factor
  common to all components of a solution cancels in w and c and does not affect
  either ground truth. It does affect any comparison of absolute concentrations,
  for example the relative errors of Table 10 in `Data/data_terpenes/bifrost.pdf`
  (see `terpenes_bifrost_relative_error.py`, which prints the resulting error
  floor).
- **A deviation specific to one component cannot be detected from total
  intensities.** If a component gave a different signal per mM in a mixture than in
  its pure spectrum (overlap, relaxation, a preparation error), w would be wrong for
  that component, and the totals above would not show it.
- **The scale of S in the `.mat` file.** The paper prepared the pure samples at
  181 mM (limonene), 36.5 mM (nerol), 26.6 mM (alpha-terpinolene) and 43.7 mM
  (beta-caryophyllene). The relative |S_m| values above do not follow these
  concentrations, and X ≈ A·S holds to within about 10 %, which indicates that the
  `.mat` spectra S are already scaled to unit concentration. The dataset's readme
  does not state this.

## 8. Reproduction

From the repository root:

```python
import numpy as np
import pandas as pd
import scipy.io as sio

COMPONENTS = ["alpha_terpinolene", "beta_caryophyllene", "limonene", "nerol"]
MAT_COLUMNS = [2, 3, 0, 1]  # .mat order: limonene, nerol, alpha-terpinolene, beta-caryophyllene
K, MPF = 5, 0.0

A = sio.loadmat("Data/Data_bifrost_terpenes_US/Data2D/Terpenes_US_2D.mat")["A"][:, MAT_COLUMNS]

S = []
for c in COMPONENTS:
    df = pd.read_csv(f"Data/Terpenes/2D_clipped_thr_{K}/components/{c}.csv.gz")
    if MPF:
        df = df[df.i > df.i.max() * MPF]
    S.append(df.i.sum())
S = np.array(S)

w = A * S
w = w / w.sum(axis=1, keepdims=True)

for n in range(1, 6):
    stored = pd.read_csv(f"Data/Terpenes/mixture_{n}_gt_intensity.csv")[COMPONENTS].iloc[0].to_numpy()
    assert np.allclose(w[n - 1], stored, rtol=0, atol=1e-15)
```

To regenerate the preprocessed spectra from the `.mat` file:

1. `python Data/Data_bifrost_terpenes_US/ScriptData2D/Python/terpenes2D_to_csv.py`
2. `preprocess.py` on `Data/Terpenes/2D` with `clip_negative=True`,
   `noise_threshold_sigma=5`, `correct_baseline=False`, `absolute=False`.
