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

def process_single_mnova_2(path, save=True):

    label = path.split("/")[-1].split(".")[0]
    print(label)

    df = pd.read_csv(path, sep=",", header=None, names=["pos", "i"])
    df['1H'] = df.pos.apply(lambda x: x[1:-1].split(":")[0])
    df['13C'] = df.pos.apply(lambda x: x[1:-1].split(":")[1])
    df = df[['13C', '1H', 'i']]
    print("1H", df['1H'].min(), df['1H'].max())
    print("13C", df['13C'].min(), df['13C'].max())
    print("min intensity", df['i'].min())
    print(df.shape)

    if save: df.to_csv(path, index=False, compression='infer')

def mnova_2_to_grid(data_path, extension=".csv.gz", save=True):
    """
    Converts mnova_2 format ([pos_x:pos_y], i) to grid format where rows are 13C positions and columns are 1H positions.
    If save=True, the converted files are saved in place of the original files, with a trailing empty column
    as in Mnova grid exports (every line ends with a tab).
    """

    if not save: dfs = []

    for path in glob(f"{data_path}/*{extension}"):
        label = path.split("/")[-1].split(".")[0]
        print(label)

        df = pd.read_csv(path, sep=",", header=None, names=["pos", "i"])
        df['1H'] = df.pos.apply(lambda x: x[1:-1].split(":")[0])
        df['13C'] = df.pos.apply(lambda x: x[1:-1].split(":")[1])
        df = df[['13C', '1H', 'i']]
        print("1H", df['1H'].min(), df['1H'].max())
        print("13C", df['13C'].min(), df['13C'].max())
        print("min intensity", df['i'].min())
        print("before", df.shape)

        # df = df.pivot(index='13C', columns='1H', values='i').reset_index()
        df = df.pivot(index='13C', columns='1H', values='i')
        df = df.rename_axis(index=None, columns=None)
        print("after", df.shape)    
        # print(df.head())

        if save:
            # Mnova grid exports end every line (header included) with a trailing tab, which is read as an
            # empty last column; preprocess drops that column, so write the same trailing empty column here.
            df_out = df.copy()
            df_out[""] = ""
            df_out.to_csv(path, index=True, sep="\t", compression='infer')
        else: dfs.append(df)

    if not save: return dfs
    

def estimate_noise_sigma(intensities):
    """Robust noise level estimate: 1.4826 * median absolute deviation from the median."""
    intensities = np.asarray(intensities, dtype=float)
    return 1.4826 * np.median(np.abs(intensities - np.median(intensities))) # 1.0 / scipy.stats.norm.ppf(0.75) = 1.4826...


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


def clip_negative_intensities(df_grid, noise_threshold_sigma=None):
    """
    Sets negative intensities to zero and removes points with zero intensity.
    If noise_threshold_sigma is given, additionally removes points with intensity below
    noise_threshold_sigma * sigma, where sigma is estimated (MAD) on the full grid before clipping.
    """
    intensities = df_grid['i'].astype(float)
    threshold = 0.0
    if noise_threshold_sigma is not None:
        sigma = estimate_noise_sigma(intensities)
        if sigma == 0:
            print("WARNING: estimated noise sigma is 0 (more than half of the points have the median intensity); "
                  "noise threshold has no effect")
        threshold = noise_threshold_sigma * sigma
        print(f"noise sigma {sigma}, threshold {threshold}")
    df_grid = df_grid.assign(i=intensities.clip(lower=0))
    df_grid = df_grid[(df_grid['i'] > 0) & (df_grid['i'] >= threshold)]
    print("after clipping negative intensities", df_grid.shape)
    return df_grid


def preprocess(data_path, correct_baseline=True, absolute=False, extension=".csv.gz", mnova_2=False, gaussian_filtering=None,
               noise_snr=None, noise_seed=0, clip_negative=False, noise_threshold_sigma=None, baseline_method="min"):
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
    of the full grid (after gaussian filtering, before taking absolute values, baseline correction or
    clipping), i.e. before any `max_peak_fraction` cut applied when the spectrum is loaded. Results are
    saved to folders tagged with `_noise_snr_{noise_snr}_seed_{noise_seed}`.
    """

    if clip_negative and (absolute or correct_baseline):
        raise ValueError("clip_negative=True cannot be combined with absolute=True or correct_baseline=True "
                         "(note that correct_baseline defaults to True)")
    if baseline_method not in ("min", "median"):
        raise ValueError(f"baseline_method must be 'min' or 'median', got {baseline_method!r}")
    median_baseline = correct_baseline and baseline_method == "median"
    if median_baseline and absolute:
        raise ValueError("baseline_method='median' cannot be combined with absolute=True")
    if noise_threshold_sigma is not None and not (clip_negative or median_baseline):
        raise ValueError("noise_threshold_sigma requires clip_negative=True or baseline_method='median'")

    if correct_baseline == True and absolute == True: # there is no point in taking
        print("Absolute value taken before baseline correction. Make sure if this is what you want to do!")
        # absolute = False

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
        print(label)

        if mnova_2:
            df = pd.read_csv(path, sep=",", header=None, names=["pos", "i"])
            df['1H'] = df.pos.apply(lambda x: x[1:-1].split(":")[0])
            df['13C'] = df.pos.apply(lambda x: x[1:-1].split(":")[1])
            df_grid = df[['13C', '1H', 'i']]
            print("1H", df_grid['1H'].min(), df_grid['1H'].max())
            print("13C", df_grid['13C'].min(), df_grid['13C'].max())
            print("min intensity", df_grid['i'].min())   
        else:
            df = pd.read_csv(path, sep="\t", index_col=0)
            df = df[df.columns[:-1]]
            df = df.astype("float")
            df.columns = [float(i) for i in df.columns]
            min_i = df.min().min()
            print("1H", min(df.columns), max(df.columns))
            print("13C", min(df.index), max(df.index))
            print("min intensity", min_i)

            if gaussian_filtering:

                sigma_C_ppm, sigma_H_ppm = gaussian_filtering

                dC = abs(df.index[1] - df.index[0])
                dH = abs(df.columns[1] - df.columns[0])
                print(dC, dH)
                sigma_grid = (
                    sigma_C_ppm / dC,
                    sigma_H_ppm / dH
                )
                print("sigma_grid", sigma_grid)
                blurred = gaussian_filter(df.to_numpy(), sigma=sigma_grid)
                df = pd.DataFrame(blurred, columns=df.columns, index=df.index)

            # change format to grid (pos_x, pos_y, ints)
            pos_x, pos_y, ints = [], [], []
            for i in df.index:
                pos_x.extend([i for _ in range(len(df.columns))])
                pos_y.extend(df.columns.tolist())
                ints.extend(df.loc[i].values)
            # print(len(pos_x), len(pos_y), len(ints))
            df_grid = pd.DataFrame(np.transpose(np.array([pos_x, pos_y, ints])), columns=['13C', '1H', 'i'])

        print("before", df_grid.shape)

        def with_noise(df_grid):
            # Noise is added to the full grid of the processed spectrum, before any max_peak_fraction cut.
            # Negative intensities are clipped to 0 and dropped. The baseline is not shifted after adding
            # noise: subtracting the global minimum would lift every point by several sigma.
            if not noise_snr:
                return df_grid
            noisy, sigma = add_gaussian_noise(df_grid['i'], snr=noise_snr, seed=noise_seed, label=label)
            df_grid = df_grid.assign(i=np.clip(noisy, 0, None))
            df_grid = df_grid[df_grid['i'] > 0]
            print(f"after adding gaussian noise (snr={noise_snr}, sigma={sigma})", df_grid.shape)
            return df_grid

        if clip_negative:
            # Noise (if requested) is added to the full grid first, so that the noise level estimate and
            # the clipping both see it; clipping then removes the negative half of the noise.
            if noise_snr:
                noisy, sigma = add_gaussian_noise(df_grid['i'], snr=noise_snr, seed=noise_seed, label=label)
                df_grid = df_grid.assign(i=noisy)
                print(f"after adding gaussian noise (snr={noise_snr}, sigma={sigma})", df_grid.shape)
            df_grid = clip_negative_intensities(df_grid, noise_threshold_sigma=noise_threshold_sigma)
            df_grid.to_csv(f"{OUT_FOLDER_C}/{label}{extension}", index=False, compression='infer')
            print()
            continue

        if median_baseline:
            # Noise (if requested) is added to the full grid first; the median of the empty regions is
            # robust to it, so subtracting it does not lift the spectrum the way the global minimum does.
            if noise_snr:
                noisy, sigma = add_gaussian_noise(df_grid['i'], snr=noise_snr, seed=noise_seed, label=label)
                df_grid = df_grid.assign(i=noisy)
                print(f"after adding gaussian noise (snr={noise_snr}, sigma={sigma})", df_grid.shape)
            baseline, sigma, n_empty = estimate_empty_region_baseline(df_grid['i'])
            print(f"empty-region baseline {baseline} (sigma {sigma}, from {n_empty} of {len(df_grid)} points)")
            df_grid = df_grid.assign(i=df_grid['i'].astype(float) - baseline)
            df_grid = clip_negative_intensities(df_grid, noise_threshold_sigma=noise_threshold_sigma)
            df_grid.to_csv(f"{OUT_FOLDER_M}/{label}{extension}", index=False, compression='infer')
            print()
            continue

        # save
        if not absolute and not correct_baseline: with_noise(df_grid).to_csv(f"{OUT_FOLDER}/{label}{extension}", index=False, compression='infer')

        if absolute:
            # take absolute value of intensities
            df_grid['i'] = df_grid['i'].abs()
            # remove peaks with intensity smaller or equal to 0 so that network graph is smaller
            df_grid = df_grid[df_grid['i'] > 0]
            print("after abs", df_grid.shape)
            # save
            with_noise(df_grid).to_csv(f"{OUT_FOLDER_A}/{label}{extension}", index=False, compression='infer')

        if correct_baseline:
            min_i = df_grid.i.min()
            print("min intensity for baseline correction", min_i)
            df_grid['i'] = df_grid['i'] - min_i
            df_grid = df_grid[df_grid['i'] > 0]
            print("after baseline correction", df_grid.shape)
            # save
            with_noise(df_grid).to_csv(f"{OUT_FOLDER_B}/{label}{extension}", index=False, compression='infer')

        print()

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

    preprocess(data_path=PATHS[0], correct_baseline=False, absolute=True, extension=".csv.gz")
    preprocess(data_path=PATHS[0], correct_baseline=False, absolute=True, extension=".csv.gz", gaussian_filtering=GF)
    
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