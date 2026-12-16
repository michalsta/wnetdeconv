import numpy as np
import pandas as pd
from glob import glob
import os
import zlib

from scipy.ndimage import gaussian_filter

def add_gaussian_noise(intensities, snr, seed=0, label=""):
    """
    Adds Gaussian noise with sigma = max(intensities) / snr to every point of the spectrum.
    The random generator is seeded with (seed, crc32(label)), so each spectrum gets an
    independent and reproducible noise realisation regardless of file order.
    """
    intensities = np.asarray(intensities, dtype=float)
    sigma = intensities.max() / snr
    rng = np.random.default_rng([seed, zlib.crc32(label.encode())])
    return intensities + rng.normal(0, sigma, size=intensities.shape), sigma

def read_mnova_grid(path, v=False):

    df = pd.read_csv(path, sep="\t", index_col=0)
    if df.columns[-1].startswith("Unnamed"): 
        df = df[df.columns[:-1]]
    df = df.astype("float")
    df.columns = [float(i) for i in df.columns]
    if v: 
        print("1H", min(df.columns), max(df.columns))
        print("13C", min(df.index), max(df.index))
        print("min intensity", df.min().min())
    return df

def read_mnova_columns(path, v=False):

    df = pd.read_csv(path, sep=",", header=None, names=["pos", "i"])
    df['1H'] = df.pos.apply(lambda x: x[1:-1].split(":")[0])
    df['13C'] = df.pos.apply(lambda x: x[1:-1].split(":")[1])
    df = df[['13C', '1H', 'i']]
    if v:
        print("1H", df['1H'].min(), df['1H'].max())
        print("13C", df['13C'].min(), df['13C'].max())
        print("min intensity", df['i'].min())  
    return df

def mnova_columns_to_grid(path, save=False, v=False):
    """
    Converts mnova columns format ([pos_x:pos_y], i) to grid format where rows are 13C positions and columns are 1H positions.
    If save=True, the converted files are saved in place of the original files, with a trailing empty column
    as in Mnova grid exports (every line ends with a tab).
    """
    df = read_mnova_columns(path, v=v)
    if v: print("before", df.shape)
    df = df.pivot(index='13C', columns='1H', values='i')
    df = df.rename_axis(index=None, columns=None)
    if v: print("after", df.shape)   

    if save:
        # Mnova grid exports end every line (header included) with a trailing tab, which is read as an
        # empty last column; preprocess drops that column, so write the same trailing empty column here.
        df_out = df.copy()
        df_out[""] = ""
        df_out.to_csv(path, index=True, sep="\t", compression='infer') 
    else:
        return df

def mnova_columns_to_grid_wrapper(data_path, extension=".csv.gz", save=True):

    if not save: dfs = []
    for path in glob(f"{data_path}/*{extension}"):
        df = mnova_columns_to_grid(path, save=save)
        if df: dfs.append(df)
    if not save: return dfs

def crop_spectrum_grid(data_path, bounds_rows, bounds_cols, extension=".csv", v=False):

    crop_suffix = f"_1H({bounds_rows[0]},{bounds_rows[1]})_13C({bounds_cols[0]},{bounds_cols[1]})"
    if os.path.basename(data_path) == "components":
        OUT_FOLDER = f"{os.path.dirname(data_path)}{crop_suffix}/components"
    else:
        OUT_FOLDER = f"{data_path}{crop_suffix}"
    if not os.path.exists(OUT_FOLDER):
        os.makedirs(OUT_FOLDER)

    for path in glob(f"{data_path}/*{extension}"):
        label = os.path.basename(path).split(".")[0]
        if v:
            print("label", label)
            print("before cropping")
        df = read_mnova_grid(path, v=v)
     
        rows_inds = (df.index > bounds_rows[0]) & (df.index < bounds_rows[1])
        cols_inds = (df.columns > bounds_cols[0]) & (df.columns < bounds_cols[1])
        df = df.loc[rows_inds, cols_inds]
        if v: 
            print("after cropping")
            min_i = df.min().min()
            print("1H", min(df.columns), max(df.columns))
            print("13C", min(df.index), max(df.index))
            print("min intensity", min_i)
            print()

        df_out = df.copy()
        df_out[""] = ""
        df_out.to_csv(f"{OUT_FOLDER}/{label}{extension}", index=True, sep="\t", compression='infer') 

def grid_to_columns(df, v=False):
    """
    Change format from grid, where columns are pos_y, rows are pos_x and values are ints to columns format (pos_x, pos_y, ints)
    """
    pos_x, pos_y, ints = [], [], []
    for i in df.index:
        pos_x.extend([i for _ in range(len(df.columns))])
        pos_y.extend(df.columns.tolist())
        ints.extend(df.loc[i].values)
        if v: print(len(pos_x), len(pos_y), len(ints))
    return  pd.DataFrame(np.transpose(np.array([pos_x, pos_y, ints])), columns=['13C', '1H', 'i']) 

def gaussian_filtering_on_grid(df, sigmas, v=False):

    sigma_C_ppm, sigma_H_ppm = sigmas
    
    dC = abs(df.index[1] - df.index[0])
    dH = abs(df.columns[1] - df.columns[0])
    if v: print("Gaussian filtering parameters", dC, dH)
    sigma_grid = (
        sigma_C_ppm / dC,
        sigma_H_ppm / dH
    )
    if v: print("sigma_grid", sigma_grid)

    blurred = gaussian_filter(df.to_numpy(), sigma=sigma_grid)
    df = pd.DataFrame(blurred, columns=df.columns, index=df.index)
    return df

def estimate_noise_sigma(intensities):
    """Robust noise level estimate: 1.4826 * median absolute deviation from the median."""
    intensities = np.asarray(intensities, dtype=float)
    return 1.4826 * np.median(np.abs(intensities - np.median(intensities))) # 1.0 / scipy.stats.norm.ppf(0.75) = 1.4826...

def clip_negative_intensities(df, noise_threshold_sigma=None, v=False):
    """
    Sets negative intensities to zero and removes points with zero intensity.
    If noise_threshold_sigma is given, additionally removes points with intensity below
    noise_threshold_sigma * sigma, where sigma is estimated (MAD) on the full grid before clipping.
    """
    intensities = df['i'].astype(float)
    threshold = 0.0
    if noise_threshold_sigma is not None:
        sigma = estimate_noise_sigma(intensities)
        if sigma == 0:
            print("WARNING: estimated noise sigma is 0 (more than half of the points have the median intensity); "
                  "noise threshold has no effect")
        threshold = noise_threshold_sigma * sigma
        if v: print(f"noise sigma {sigma}, threshold {threshold}")
    df = df.assign(i=intensities.clip(lower=0))
    df = df[(df['i'] > 0) & (df['i'] >= threshold)]
    if v: print("after clipping negative intensities", df.shape)
    return df

def estimate_empty_region_baseline(intensities, k=3.0, max_iter=20):
    """
    Estimates the baseline level as the median intensity of the empty (signal-free) regions.
    Empty regions are found by iterative sigma clipping: points further than k * sigma from the
    median (sigma = MAD estimate) are excluded as signal, and the median and sigma are recomputed
    on the remaining points until the selection no longer changes.
    Returns (baseline, sigma, number of points used).
    """
    intensities = np.asarray(intensities, dtype=float)
    mask = np.ones(intensities.shape, dtype=bool)
    for _ in range(max_iter):
        baseline = np.median(intensities[mask])
        sigma = estimate_noise_sigma(intensities[mask])
        new_mask = np.abs(intensities - baseline) <= k * sigma
        if sigma == 0 or np.array_equal(new_mask, mask):
            break
        mask = new_mask
    return baseline, sigma, int(mask.sum())

def baseline_median(df, noise_threshold_sigma, v=False):
    baseline, sigma, n_empty = estimate_empty_region_baseline(df['i'])
    if v: print(f"empty-region baseline {baseline} (sigma {sigma}, from {n_empty} of {len(df)} points)")
    df = df.assign(i=df['i'].astype(float) - baseline)
    df = clip_negative_intensities(df, noise_threshold_sigma=noise_threshold_sigma)
    return df 

def absolute_intensities(df, noise_threshold_sigma=None, v=False):
    """
    Take absolute value of intensities
    """
    df['i'] = df['i'].abs()
    df = clip_negative_intensities(df, noise_threshold_sigma=noise_threshold_sigma)
    if v: print("after taking abs(intensities)", df.shape)
    return df

def baseline_min(df, noise_threshold_sigma=None, v=False):
    baseline = df.i.min()
    if v: print(f"baseline (min intensity) {baseline}")
    df = df.assign(i=df['i'].astype(float) - baseline)
    df = clip_negative_intensities(df, noise_threshold_sigma=noise_threshold_sigma)
    if v: print("after baseline correction", df.shape)
    return df

PROCESSING_METHODS = ("none", "clip", "median", "abs", "min")

def parse_processing(spec):
    """
    Parses a processing name as used in data folder names into (method, noise_threshold_sigma):
    "abs", "min", "median", "median_thr_K", "clip" or "clip_thr_K" (K = noise threshold in sigma).
    """
    for method in ("clip", "median"):
        if spec.startswith(f"{method}_thr_"):
            return method, float(spec[len(method) + 5:])
    if spec in ("abs", "min", "median", "clip"):
        return spec, None
    raise ValueError(f"unknown processing {spec!r}; expected abs, min, median, median_thr_K, clip or clip_thr_K")

def process_columns(df, method, noise_threshold_sigma=None, noise_snr=None, noise_seed=0, label="", v=False):
    """
    Processes one spectrum in columns format (13C, 1H, i) covering the full grid.
    Returns (processed df, noise sigma or None).

    method: "clip" (negative intensities set to zero and removed), "median" (empty-region median
    baseline, then clipping), "abs" (absolute values), "min" (global minimum subtracted) or "none".
    noise_threshold_sigma is allowed with "clip" and "median" only.

    If noise_snr is given, Gaussian noise with sigma = max(intensity) / noise_snr is added to every
    point before processing. With method="abs" the absolute value is taken first, the noise is added
    to the absolute spectrum and negative noisy intensities are then set to zero and removed.
    """
    if method not in PROCESSING_METHODS:
        raise ValueError(f"method must be one of {PROCESSING_METHODS}, got {method!r}")
    if noise_threshold_sigma is not None and method not in ("clip", "median"):
        raise ValueError("noise_threshold_sigma requires method 'clip' or 'median'")

    sigma = None
    # Noise is added to the full grid before clipping or baseline correction, so that these steps see
    # the noise as they would in measured data. With method="abs" the absolute value is taken first
    # and the noise is added afterwards (negative noisy intensities are then clipped, see below).
    if noise_snr and method != "abs":
        noisy, sigma = add_gaussian_noise(df['i'], snr=noise_snr, seed=noise_seed, label=label)
        df = df.assign(i=noisy)
        if v: print(f"after adding gaussian noise (snr={noise_snr}, sigma={sigma})", df.shape)

    if method == "clip":
        df = clip_negative_intensities(df, noise_threshold_sigma=noise_threshold_sigma, v=v)
    elif method == "median":
        df = baseline_median(df, noise_threshold_sigma, v=v)
    elif method == "abs":
        df = absolute_intensities(df, v=v)
        if noise_snr:
            # Noise is added on the full grid (the absolute value only drops exact zeros), and the
            # negative noisy intensities are set to zero and removed.
            noisy, sigma = add_gaussian_noise(df['i'], snr=noise_snr, seed=noise_seed, label=label)
            df = df.assign(i=noisy)
            if v: print(f"after adding gaussian noise (snr={noise_snr}, sigma={sigma})", df.shape)
            df = clip_negative_intensities(df, v=v)
    elif method == "min":
        df = baseline_min(df, v=v)
    return df, sigma

def preprocess(data_path, correct_baseline=True, absolute=False, extension=".csv.gz", mnova_columns=False, gaussian_filtering=None,
               noise_snr=None, noise_seed=0, clip_negative=False, noise_threshold_sigma=None, baseline_method="min", v=True):
    """
    Takes absolute values if negative intesities are present if absolute=True. Removes signals with zero intensity.

    baseline_method selects the baseline correction used when correct_baseline=True:
    "min" subtracts the global minimum intensity (results in `_baseline_correction_min` folders);
    "median" subtracts the median intensity of the empty regions (see estimate_empty_region_baseline),
    sets negative intensities to zero and removes zero-intensity points (results in `_baseline_median`
    folders, or `_baseline_median_thr_{k}` with noise_threshold_sigma=k).

    If clip_negative=True, negative intensities are set to zero instead (and zero-intensity points removed);
    this requires absolute=False and correct_baseline=False. With noise_threshold_sigma=k, points below
    k * sigma are removed as well, sigma being a MAD estimate of the noise level on the full grid.
    Results are saved to folders tagged with `_clipped` (or `_clipped_thr_{k}`).

    If noise_snr is given, Gaussian noise with sigma = max(intensity) / noise_snr is added to every point
    of the full grid (before baseline correction or clipping), i.e. before any
    `max_peak_fraction` cut applied when the spectrum is loaded. Results are saved to folders tagged with
    `_noise_snr_{noise_snr}_seed_{noise_seed}`. The noisy spectrum then goes through the selected processing
    as measured data would: with baseline_method="min" every point is lifted by the (noisy) minimum, and in
    `_processed` folders (no correction, no clipping) the negative noise values are kept.
    Exception: with absolute=True (used for 2DHSQC, whose components have peaks of both signs) the absolute
    value is taken first, the noise is added to the absolute spectrum (sigma = max(|intensity|) / noise_snr),
    and negative noisy intensities are then set to zero and removed.
    """

    if clip_negative and (absolute or correct_baseline):
        raise ValueError("clip_negative=True cannot be combined with absolute=True or correct_baseline=True "
                         "(note that correct_baseline defaults to True)")
    if baseline_method not in ("min", "median"):
        raise ValueError(f"baseline_method must be 'min' or 'median', got {baseline_method!r}")
    if correct_baseline and absolute:
        raise ValueError("Baseline correction (min or median) cannot be combined with absolute=True")
    
    median_baseline = correct_baseline and baseline_method == "median"
    if median_baseline and absolute:
        raise ValueError("baseline_method='median' cannot be combined with absolute=True")
    
    if noise_threshold_sigma is not None and not (clip_negative or median_baseline):
        raise ValueError("noise_threshold_sigma requires clip_negative=True or baseline_method='median'")

    if noise_snr and gaussian_filtering:
        raise ValueError("noise_snr cannot be combined with gaussian_filtering: noise simulations are run on "
                         "unfiltered spectra only")

    filtered_path = f"_gaussian_filter_{'_'.join([str(x) for x in gaussian_filtering])}" if gaussian_filtering else ""
    if noise_snr:
        filtered_path += f"_noise_snr_{noise_snr}_seed_{noise_seed}"

    if clip_negative:
        clip_suffix = "_clipped" if noise_threshold_sigma is None else f"_clipped_thr_{noise_threshold_sigma}"
        if os.path.basename(data_path) == "components":
            OUT_FOLDER_C = f"{os.path.dirname(data_path)}{filtered_path}{clip_suffix}/components"
        else:
            OUT_FOLDER_C = f"{data_path}{filtered_path}{clip_suffix}"
        if not os.path.exists(OUT_FOLDER_C):
            os.makedirs(OUT_FOLDER_C)
    elif median_baseline:
        median_suffix = "_baseline_median" if noise_threshold_sigma is None else f"_baseline_median_thr_{noise_threshold_sigma}"
        if os.path.basename(data_path) == "components":
            OUT_FOLDER_M = f"{os.path.dirname(data_path)}{filtered_path}{median_suffix}/components"
        else:
            OUT_FOLDER_M = f"{data_path}{filtered_path}{median_suffix}"
        if not os.path.exists(OUT_FOLDER_M):
            os.makedirs(OUT_FOLDER_M)
    elif absolute:
        if os.path.basename(data_path) == "components": 
            OUT_FOLDER_A = f"{os.path.dirname(data_path)}{filtered_path}_abs/components"
        else: 
            OUT_FOLDER_A = f"{data_path}{filtered_path}_abs"
        if not os.path.exists(OUT_FOLDER_A):
            os.makedirs(OUT_FOLDER_A)
    elif correct_baseline:
        if os.path.basename(data_path) == "components": 
            OUT_FOLDER_B = f"{os.path.dirname(data_path)}{filtered_path}_baseline_correction_min/components"
        else: 
            OUT_FOLDER_B = f"{data_path}{filtered_path}_baseline_correction_min"
        if not os.path.exists(OUT_FOLDER_B):
            os.makedirs(OUT_FOLDER_B)
    else: 
        if os.path.basename(data_path) == "components": 
            OUT_FOLDER = f"{os.path.dirname(data_path)}{filtered_path}_processed/components"
        else: 
            OUT_FOLDER = f"{data_path}{filtered_path}_processed"
        if not os.path.exists(OUT_FOLDER):
            os.makedirs(OUT_FOLDER)

    for path in glob(f"{data_path}/*{extension}"):
        label = path.split("/")[-1].split(".")[0]
        if v: print("label", label)

        if mnova_columns: df = mnova_columns_to_grid(path, save=False, v=v) 
        else: df = read_mnova_grid(path, v=v)

        if gaussian_filtering: df = gaussian_filtering_on_grid(df, sigmas=gaussian_filtering, v=v)

        df = grid_to_columns(df)
        if v: print("before", df.shape)

        if clip_negative: method, out_folder = "clip", OUT_FOLDER_C
        elif median_baseline: method, out_folder = "median", OUT_FOLDER_M
        elif absolute: method, out_folder = "abs", OUT_FOLDER_A
        elif correct_baseline: method, out_folder = "min", OUT_FOLDER_B
        else: method, out_folder = "none", OUT_FOLDER

        df, _ = process_columns(df, method, noise_threshold_sigma=noise_threshold_sigma,
                                noise_snr=noise_snr, noise_seed=noise_seed, label=label, v=v)

        df.to_csv(f"{out_folder}/{label}{extension}", index=False, compression='infer')
        if v: print()

if __name__ == '__main__':

    PATHS = [
        "Data/2DHSQC/2D/components",
        "Data/FBr/2D/components",
        "Data/FBrCl_asm/2D/components",
        "Data/FBrCl_benzen/2D/components"
    ]

    PATHS_MIX= [
        "Data/FBr/2D",
        "Data/FBrCl_asm/2D",
        "Data/FBrCl_benzen/2D"
    ]

    GF = (0.2, 0.02)
    # GF = (0.1, 0.01)

    # preprocess(data_path=PATHS[0], correct_baseline=False, absolute=True, extension=".csv.gz")
    # preprocess(data_path=PATHS[0], correct_baseline=False, absolute=True, extension=".csv.gz", gaussian_filtering=GF)
    
    # preprocess(data_path=PATHS[1], correct_baseline=False, absolute=True, extension=".csv", gaussian_filtering=GF)
    # preprocess(data_path=PATHS[2], correct_baseline=False, absolute=True, extension=".csv", gaussian_filtering=GF)
    # preprocess(data_path=PATHS[3], correct_baseline=False, absolute=True, extension=".csv.gz", gaussian_filtering=GF)

    # preprocess(data_path=PATHS_MIX[0], correct_baseline=False, absolute=True, extension=".csv", gaussian_filtering=GF)
    # preprocess(data_path=PATHS_MIX[1], correct_baseline=False, absolute=True, extension=".csv", gaussian_filtering=GF)
    # preprocess(data_path=PATHS_MIX[2], correct_baseline=False, absolute=True, extension=".csv.gz", gaussian_filtering=GF)

    # dfs = mnova_2_to_grid(data_path= "Data/FBrCl_asm/2D/components", extension=".csv", save=False)
    # print(dfs[0].columns)
    # print(dfs[0].index)
    # mnova_2_to_grid(data_path= "Data/FBrCl_asm/2D/components", extension=".csv", save=True)
    # mnova_2_to_grid(data_path= "Data/FBrCl_asm/2D", extension=".csv", save=True)

    # preprocess(data_path=PATHS[2], correct_baseline=True, absolute=False, extension=".csv")
    # preprocess(data_path=PATHS_MIX[1], correct_baseline=True, absolute=False, extension=".csv")

    PATH = "Data/MEN_MCH_GER/2D/components"
    MIX_PATH = "Data/MEN_MCH_GER/2D"
    
    # crop_spectrum_grid(PATH, bounds_rows=(0, 140), bounds_cols=(0, 8), extension=".csv", v=True)
    # crop_spectrum_grid(MIX_PATH, bounds_rows=(0, 140), bounds_cols=(0, 8), extension=".csv", v=True)

    PATH = "Data/MEN_MCH_GER/2D_1H(0,140)_13C(0,8)/components"
    MIX_PATH = "Data/MEN_MCH_GER/2D_1H(0,140)_13C(0,8)"

    for path in [PATH, MIX_PATH]:
        # preprocess(path, correct_baseline=True, extension=".csv", baseline_method="median")
        # preprocess(path, correct_baseline=False, extension=".csv", clip_negative=True, noise_threshold_sigma=None)
        preprocess(path, correct_baseline=False, extension=".csv", clip_negative=True, noise_threshold_sigma=5)


