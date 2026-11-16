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

def preprocess_mnova_2(data_path, correct_baseline=True, absolute=False, extension=".csv.gz"):
    """
    Takes absolute values if negative intesities are present if absolute=True. Removes signals with zero intensity.
    """

    if correct_baseline == True and absolute == True: # there is no point in taking
        print("Absolute value taken before baseline correction. Make sure if this is what you want to do!") 
        # absolute = False

    if absolute:
        if os.path.basename(data_path) == "components": 
            OUT_FOLDER_A = f"{os.path.dirname(data_path)}_abs/components"
        else: 
            OUT_FOLDER_A = f"{data_path}_abs"
        if not os.path.exists(OUT_FOLDER_A):
            os.makedirs(OUT_FOLDER_A)
    elif correct_baseline:
        if os.path.basename(data_path) == "components": 
            OUT_FOLDER_B = f"{os.path.dirname(data_path)}_baseline_correction/components"
        else: 
            OUT_FOLDER_B = f"{data_path}_baseline_correction"
        if not os.path.exists(OUT_FOLDER_B):
            os.makedirs(OUT_FOLDER_B)
    else: 
        if os.path.basename(data_path) == "components": 
            OUT_FOLDER = f"{os.path.dirname(data_path)}_processed/components"
        else: 
            OUT_FOLDER = f"{data_path}_processed"
        if not os.path.exists(OUT_FOLDER):
            os.makedirs(OUT_FOLDER)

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

        # save
        if not absolute and not correct_baseline: df.to_csv(f"{OUT_FOLDER}/{label}{extension}", index=False, compression='infer')

        if absolute:
            # take absolute value of intensities
            df_grid['i'] = df_grid['i'].abs()
            # remove peaks with intensity smaller or equal to 0 so that network graph is smaller
            df_grid = df_grid[df_grid['i'] > 0]
            print("after abs", df_grid.shape)
            # save
            df_grid.to_csv(f"{OUT_FOLDER_A}/{label}{extension}", index=False, compression='infer')

        if correct_baseline:
            min_i = df_grid.i.min()
            print("min intensity for baseline correction", min_i)
            df_grid['i'] = df_grid['i'] - min_i
            df_grid = df_grid[df_grid['i'] > 0]
            print("after baseline correction", df_grid.shape)
            # save
            df_grid.to_csv(f"{OUT_FOLDER_B}/{label}{extension}", index=False, compression='infer')

        print()


def preprocess_single_spectrum(path, correct_baseline=True, absolute=False, extension=".csv.gz"):

    folder_path = os.path.dirname(path)
  
    if absolute:
        OUT_FOLDER_A = f"{folder_path}_abs"
        if not os.path.exists(OUT_FOLDER_A):
            os.makedirs(OUT_FOLDER_A)
    elif correct_baseline:
        OUT_FOLDER_B = f"{folder_path}_baseline_correction"
        if not os.path.exists(OUT_FOLDER_B):
            os.makedirs(OUT_FOLDER_B)
    else: 
        OUT_FOLDER = f"{folder_path}_processed"
        if not os.path.exists(OUT_FOLDER):
            os.makedirs(OUT_FOLDER)

    label = path.split("/")[-1].split(".")[0]
    print(label)

    df = pd.read_csv(path, sep="\t", index_col=0)
    df = df[df.columns[:-1]]
    df = df.astype("float")
    # print(df[df > 0])
    # df[df < 0] = 0
    df.columns = [float(i) for i in df.columns]
    min_i = df.min().min()
    print("1H", min(df.columns), max(df.columns))
    print("13C", min(df.index), max(df.index))
    print("min intensity", min_i)

    # change format to grid (pos_x, pos_y, ints)
    pos_x, pos_y, ints = [], [], []
    for i in df.index:
            pos_x.extend([i for _ in range(len(df.columns))])
            pos_y.extend(df.columns.tolist())
            ints.extend(df.loc[i].values)
    print(len(pos_x), len(pos_y), len(ints))
    df_grid = pd.DataFrame(np.transpose(np.array([pos_x, pos_y, ints])), columns=['13C', '1H', 'i'])
    print("before", df_grid.shape)

    # save
    if not absolute and not correct_baseline: df_grid.to_csv(f"{OUT_FOLDER}/{label}{extension}", index=False, compression='infer')

    if absolute:
        # take absolute value of intensities
        df_grid['i'] = df_grid['i'].abs()
        # remove peaks with intensity smaller or equal to 0 so that network graph is smaller
        df_grid = df_grid[df_grid['i'] > 0]
        print("after abs", df_grid.shape)
        # save
        df_grid.to_csv(f"{OUT_FOLDER_A}/{label}{extension}", index=False, compression='infer')

    if correct_baseline:
        min_i = df_grid.i.min()
        print("min intensity for baseline correction", min_i)
        df_grid['i'] = df_grid['i'] - min_i
        df_grid = df_grid[df_grid['i'] > 0]
        print("after baseline correction", df_grid.shape)
        # save
        df_grid.to_csv(f"{OUT_FOLDER_B}/{label}{extension}", index=False, compression='infer')

    print()   

def preprocess(data_path, correct_baseline=True, absolute=False, extension=".csv.gz", mnova_2=False, gaussian_filtering=None,
               noise_snr=None, noise_seed=0):
    """
    Takes absolute values if negative intesities are present if absolute=True. Removes signals with zero intensity.

    If noise_snr is given, Gaussian noise with sigma = max(intensity) / noise_snr is added to every point
    of the full grid (after gaussian filtering, before taking absolute values or baseline correction),
    i.e. before any `max_peak_fraction` cut applied when the spectrum is loaded. Results are saved to
    folders tagged with `_noise_snr_{noise_snr}_seed_{noise_seed}`.
    """

    if correct_baseline == True and absolute == True: # there is no point in taking
        print("Absolute value taken before baseline correction. Make sure if this is what you want to do!")
        # absolute = False

    filtered_path = f"_gaussian_filter_{'_'.join([str(x) for x in gaussian_filtering])}" if gaussian_filtering else ""
    if noise_snr:
        filtered_path += f"_noise_snr_{noise_snr}_seed_{noise_seed}"

    if absolute:
        if os.path.basename(data_path) == "components": 
            OUT_FOLDER_A = f"{os.path.dirname(data_path)}{filtered_path}_abs/components"
        else: 
            OUT_FOLDER_A = f"{data_path}{filtered_path}_abs"
        if not os.path.exists(OUT_FOLDER_A):
            os.makedirs(OUT_FOLDER_A)
    elif correct_baseline:
        if os.path.basename(data_path) == "components": 
            OUT_FOLDER_B = f"{os.path.dirname(data_path)}{filtered_path}_baseline_correction/components"
        else: 
            OUT_FOLDER_B = f"{data_path}{filtered_path}_baseline_correction"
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
                # print(df)

            # change format to grid (pos_x, pos_y, ints)
            pos_x, pos_y, ints = [], [], []
            for i in df.index:
                pos_x.extend([i for _ in range(len(df.columns))])
                pos_y.extend(df.columns.tolist())
                ints.extend(df.loc[i].values)
            # print(len(pos_x), len(pos_y), len(ints))
            df_grid = pd.DataFrame(np.transpose(np.array([pos_x, pos_y, ints])), columns=['13C', '1H', 'i'])
            # print(df_grid)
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
        "Data/2DHSQC/2D",
        "Data/FBr/2D/components",
        "Data/FBrCl_asm/2D/components",
        "Data/FBrCl_benzen/2D/components"
    ]

    GF = (0.2, 0.02)
    # GF = (0.1, 0.01)

    preprocess(data_path=PATHS[0], correct_baseline=False, absolute=True, extension=".csv.gz", gaussian_filtering=GF)
    preprocess(data_path=PATHS[1], correct_baseline=True, absolute=False, extension=".csv", gaussian_filtering=GF)
    # preprocess(data_path=PATHS[2], correct_baseline=True, absolute=False, extension=".csv", mnova_2=True, gaussian_filtering=GF)
    preprocess(data_path=PATHS[3], correct_baseline=True, absolute=False, extension=".csv.gz", gaussian_filtering=GF)

    # DATA_PATH = "Data/FBr_mix/mnova"
    # DATA_PATH = "Data/FBr_mix/mnova/components"
    # preprocess(data_path=DATA_PATH, correct_baseline=True, absolute=False, extension=".csv.gz", mnova_2=True)

    # DATA_PATH = "Data/FBr_mix_and_components/2D/components"
    # # DATA_PATH = "Data/FBr_mix_and_components/2D"
    # preprocess(data_path=DATA_PATH, correct_baseline=True, absolute=False, extension=".csv")