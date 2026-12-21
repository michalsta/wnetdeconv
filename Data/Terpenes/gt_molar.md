# Molar ground truth for the terpenes 2D HSQC mixtures

This note documents how `Data/Terpenes/mixture_{k}_gt.csv` (k = 1..5) is computed,
with every value used in the computation. All values below were reproduced from
the files in the repository; the reproduced fractions agree with the stored CSV
files to within 1e-16.

The companion note `gt_intensity.md` documents `mixture_{k}_gt_intensity.csv`, the
ground truth on the signal-intensity scale.

## 1. What the file contains

Each file holds one row: the molar fraction of each of the four components
(alpha-terpinolene, beta-caryophyllene, limonene, nerol) in the solution, i.e. the
share of each compound in the total number of moles of the four terpenes. The four
values sum to 1.

The solvers normalise every spectrum to unit total intensity, so the proportions
they return are signal-intensity fractions, not molar fractions. To compare an
estimate with this file it must first be converted (section 6).

## 2. Notation

| symbol | meaning |
|---|---|
| n = 1..5 | solution (mixture) index |
| m | component index: alpha-terpinolene, beta-caryophyllene, limonene, nerol |
| A[n, m] | concentration of component m in solution n, in mM (mixing matrix) |
| c[n, m] | molar ground truth (content of `mixture_{n}_gt.csv`) |
| w[n, m] | intensity ground truth (content of `mixture_{n}_gt_intensity.csv`) |
| \|S_m\| | total intensity of the preprocessed pure spectrum of component m |

## 3. Formula

All components of a solution share the same volume, so the ratio of concentrations
equals the ratio of moles:

$$c[n, m] = \frac{A[n, m]}{\sum_{k} A[n, k]}.$$

No spectrum enters this computation.

## 4. Input: mixing matrix A

Source: variable `A` in `Data/Data_bifrost_terpenes_US/Data2D/Terpenes_US_2D.mat`,
shape (5, 4). The columns in the `.mat` file are ordered limonene, nerol,
alpha-terpinolene, beta-caryophyllene; they are reordered with
`MAT_COLUMNS = [2, 3, 0, 1]`. Values in mM:

| solution | α-terpinolene | β-caryophyllene | limonene | nerol | row sum Σ_k A[n, k] |
| --- | --- | --- | --- | --- | --- |
| 1 | 8.78 | 10.87 | 23.3 | 26.0 | 68.95 |
| 2 | 15.5 | 15.0 | 17.1 | 11.931 | 59.531 |
| 3 | 18.89 | 4.67 | 9.05 | 14.23 | 46.84 |
| 4 | 13.54 | 11.96 | 20.99 | 6.86 | 53.35 |
| 5 | 10.81 | 13.15 | 4.88 | 9.01 | 37.85 |

These are the concentrations at which the five solutions were prepared (Table 1 of
`Data/data_terpenes/bifrost.pdf`). The pure compounds were first dissolved in
CDCl3 at 181 mM (limonene), 36.5 mM (nerol), 26.6 mM (alpha-terpinolene) and
43.7 mM (beta-caryophyllene).

Nerol in solution 2 is 11.931 in the `.mat` file and 11.93 in
`Data/Data_bifrost_terpenes_US/mixtures_gt.csv` and in Table 1 of the paper. The
stored files use the `.mat` value. Using 11.93 instead changes solution 2 by at
most 1.3e-5 (0.0013 percentage points).

## 5. Result: c[n, m] (content of `mixture_{n}_gt.csv`)

| solution | α-terpinolene | β-caryophyllene | limonene | nerol |
| --- | --- | --- | --- | --- |
| 1 | 0.12733865119651921 | 0.1576504713560551 | 0.33792603335750543 | 0.3770848440899202 |
| 2 | 0.2603685474794645 | 0.25196956207690113 | 0.2872453007676673 | 0.20041658967596712 |
| 3 | 0.40328778821520067 | 0.09970111016225447 | 0.19321093082835183 | 0.30380017079419297 |
| 4 | 0.25379568884723525 | 0.22417994376757266 | 0.3934395501405811 | 0.12858481724461107 |
| 5 | 0.28560105680317044 | 0.3474240422721268 | 0.12892998678996037 | 0.23804491413474238 |

In %:

| solution | α-terpinolene | β-caryophyllene | limonene | nerol |
| --- | --- | --- | --- | --- |
| 1 | 12.73 | 15.77 | 33.79 | 37.71 |
| 2 | 26.04 | 25.20 | 28.72 | 20.04 |
| 3 | 40.33 | 9.97 | 19.32 | 30.38 |
| 4 | 25.38 | 22.42 | 39.34 | 12.86 |
| 5 | 28.56 | 34.74 | 12.89 | 23.80 |

## 6. Comparing solver estimates with this ground truth

A solver estimate w_hat[n, m] is a fraction of signal intensity. Under the linear
mixing model X_n = Σ_m A[n, m] S_m, the signal fraction of component m is
proportional to A[n, m] |S_m|, so the estimate is converted to a molar fraction by

$$c_{\mathrm{est}}[n, m] = \frac{\hat w[n, m] / |S_m|}{\sum_k \hat w[n, k] / |S_k|}.$$

This is `concentration_fractions()` in `terpenes_bifrost.py` and the conversion in
`plot_terpenes_parity.py`. Applied to the intensity ground truth it returns this
file exactly; the two ground truths are the same quantity on two scales.

|S_m| must come from the same preprocessing as the spectra that were fitted (noise
threshold K, `max_peak_fraction`). For K = 5, `max_peak_fraction` = 0 the values
are (see `gt_intensity.md`, section 5.3):

| component | \|S_m\| | \|S_m\| / \|S_limonene\| |
| --- | --- | --- |
| α-terpinolene | 97107595.29543999 | 0.864093 |
| β-caryophyllene | 257527369.834767 | 2.291558 |
| limonene | 112380911.10480839 | 1.000000 |
| nerol | 120385348.822449 | 1.071226 |

## 7. Caveats

- **The file does not depend on preprocessing.** Unlike the intensity ground truth,
  c is the same for every noise threshold K and `max_peak_fraction`. The
  dependence on preprocessing moves into the conversion of the estimates
  (section 6): an error in |S_m| becomes an error in the converted estimate.
- **These are nominal prepared concentrations.** The paper gives no uncertainty for
  them, and the dataset contains no independent measurement of the composition.
- **A factor common to a whole solution does not matter.** The measured total
  intensities of the mixtures deviate from the model prediction
  Σ_m A[n, m] |S_m| by a per-solution factor (1.092, 1.036, 1.014, 0.899, 0.959
  relative to its mean at K = 5; see `gt_intensity.md`, section 7). Such a factor
  cancels in c. It affects only comparisons of absolute concentrations, such as
  the relative errors of Table 10 in the paper.
- **A deviation specific to one component would matter.** If a component's actual
  amount in a solution differed from the prepared value, or its signal per mM
  differed between mixture and pure spectrum, the converted estimate would differ
  from c for that component, and total intensities would not reveal it.

## 8. Reproduction

From the repository root:

```python
import numpy as np
import pandas as pd
import scipy.io as sio

COMPONENTS = ["alpha_terpinolene", "beta_caryophyllene", "limonene", "nerol"]
MAT_COLUMNS = [2, 3, 0, 1]  # .mat order: limonene, nerol, alpha-terpinolene, beta-caryophyllene

A = sio.loadmat("Data/Data_bifrost_terpenes_US/Data2D/Terpenes_US_2D.mat")["A"][:, MAT_COLUMNS]
c = A / A.sum(axis=1, keepdims=True)

for n in range(1, 6):
    stored = pd.read_csv(f"Data/Terpenes/mixture_{n}_gt.csv")[COMPONENTS].iloc[0].to_numpy()
    assert np.allclose(c[n - 1], stored, rtol=0, atol=1e-15)

# The intensity ground truth converts back to c (K = 5, max_peak_fraction = 0).
S = np.array([pd.read_csv(f"Data/Terpenes/2D_clipped_thr_5/components/{m}.csv.gz").i.sum()
              for m in COMPONENTS])
for n in range(1, 6):
    w = pd.read_csv(f"Data/Terpenes/mixture_{n}_gt_intensity.csv")[COMPONENTS].iloc[0].to_numpy()
    back = (w / S) / (w / S).sum()
    assert np.allclose(back, c[n - 1], rtol=0, atol=1e-15)
```
