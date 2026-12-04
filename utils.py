import os
from glob import glob
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from wnetdeconv.spectrum import Spectrum_1D, Spectrum

def load_1d_spectrum(path,
                            max_peak_fraction=None, #0.1
                            intensity_threshold=0, #0.01
                            verbose=False,
                            ):
    label = path.split("/")[-1].split(".")[0]
    df = pd.read_csv(path, header=None, names=['1H', 'i'])
    df = df[df['i'] > intensity_threshold]

    if verbose:
        s = df.i.sum()
        print("{}\nnumber of peaks: {}, total signal: {}".format(label, df.shape[0], round(s, 2)))
    if max_peak_fraction: 
        df = df[df['i'] > df.i.max()*max_peak_fraction]
        if verbose: 
            print("Peaks with intensities higher than max_intensity * {}".format(max_peak_fraction))
            print("number of peaks: {}, max_intensity * max_peak_fraction: {}, % of signal left: {}".format(df.shape[0], round(df.i.max()*max_peak_fraction, 5), round(100*df.i.sum()/s, 2)))
    elif intensity_threshold:
        df = df[df['i'] > intensity_threshold]
        if verbose: 
            print("Peaks with intensities > {}".format(intensity_threshold))
            print("number of peaks: {}, intensity_threshold: {}, % of signal left: {}".format(df.shape[0], intensity_threshold, round(100*df.i.sum()/s, 2)))
    if verbose: print()

    positions = df['1H'].to_numpy()
    intensities = df['i'].to_numpy()
    return Spectrum_1D(positions = positions,
                    intensities = intensities,
                    label = label,
                    )

def load_2d_spectrum(path, 
                  dim=2, 
                  scale_nucl=None,
                  max_peak_fraction=None, #0.1
                  intensity_threshold=0, #0.01
                  verbose=False,
                  ):
    """Load a 2D spectrum CSV (position columns first, intensity column `i`) as a Spectrum.

    scale_nucl: required. Maps a column-name prefix to a divisor applied to that position
    axis before the spectrum is returned, e.g. {"13C": 10} divides the 13C positions by 10.
    Pass {} for no scaling. The scaling changes every transport distance, so it has no
    default: an unscaled and a scaled run give different results.
    """
    if scale_nucl is None:
        raise TypeError("load_2d_spectrum: scale_nucl is required; pass {} for no scaling "
                        "or e.g. {'13C': 10} to divide the 13C positions by 10")
    label = path.split("/")[-1].split(".")[0]
    df = pd.read_csv(path)
    if 'i' not in df.columns:
        if verbose: print("{}\nnumber of peaks: {}, no signal intensities available - setting 'i' to 1".format(label, df.shape[0]))
        verbose=False
    if verbose:
        s = df.i.sum()
        print("{}\nnumber of peaks: {}, total signal: {}".format(label, df.shape[0], round(s, 2)))
    if max_peak_fraction: 
        df = df[df['i'] > df.i.max()*max_peak_fraction]
        if verbose: 
            print("Peaks with intensities higher than max_intensity * {}".format(max_peak_fraction))
            print("number of peaks: {}, max_intensity * max_peak_fraction: {}, % of signal left: {}".format(df.shape[0], round(df.i.max()*max_peak_fraction, 3), round(100*df.i.sum()/s, 2)))
    elif intensity_threshold:
        df = df[df['i'] > intensity_threshold]
        if verbose: 
            print("Peaks with intensities > {}".format(intensity_threshold))
            print("number of peaks: {}, intensity_threshold: {}, % of signal left: {}".format(df.shape[0], intensity_threshold, round(100*df.i.sum()/s, 2)))
    if verbose: print()

    for nucl, scale in scale_nucl.items():
        for c in df.columns:
            if c.startswith(nucl): df[c] = df[c]/scale
    positions = df[df.columns[:dim]].T.to_numpy()

    if 'i' in df.columns: intensities = df['i'].to_numpy()
    else: intensities = np.ones(positions.shape[1])

    return Spectrum(positions = positions,
                        intensities = intensities,
                        label = label,
                        )

def generate_mixture_from_components(components_path,
                                       load_func=None,
                                       nuclei_names = ["13C", "1H"],
                                       mixture_name="simulated_mixture.csv",
                                       gt_name="simulated_gt.csv",
                                       seed=0,
                                       save=True,
                                       v=False,
                                     ):
    """Random mixture of the component spectra, saved next to the components folder.

    The saved file is in the units of the input files: the default loader applies no
    position scaling. A `load_func` must not scale positions either, or the saved
    coordinates no longer match the column names.
    """
    if load_func is None:
        load_func = lambda path: load_2d_spectrum(path, scale_nucl={})

    components_path = os.path.normpath(components_path)
    out_folder = os.path.dirname(components_path)
    paths = sorted(p for p in glob(os.path.join(components_path, "*"))
                   if os.path.isfile(p) and not os.path.basename(p).startswith("."))
    if not paths:
        raise ValueError(f"No component files found in {components_path}")

    components = [load_func(path) for path in paths] # removes negative instensities if they are present, however after preprocessing there should be any 

    # generate random proportions
    rng = np.random.default_rng(seed)
    proportions = rng.random(len(components))
    proportions = proportions / proportions.sum()
    if v: print(f"real proportions: {dict(zip([c.label for c in components], proportions))}")

    # normalize components
    components = [c.normalized() for c in components]
    # create mixture spectrum
    for i in range(len(components)):
        if i == 0: mixture = components[i] * proportions[i]
        else: mixture += components[i] * proportions[i]
    mixture.label = f"mixture_{seed}"

    mixture_path = os.path.join(out_folder, mixture_name)
    mixture_df = pd.DataFrame(np.column_stack((mixture.positions.T, mixture.intensities)), columns=nuclei_names + ["i"])
    mixture_df.to_csv(mixture_path, index=False, compression='infer')

    gt_path = os.path.join(out_folder, gt_name)
    pd.DataFrame([proportions], columns=[c.label for c in components]).to_csv(gt_path, index=False)
    if v: print(f"saved mixture to {mixture_path}\nsaved ground truth to {gt_path}")

    return mixture, dict(zip([c.label for c in components], proportions))

def mixture_from_filtered_components(components, gt_path):
    """Normalised sum of already filtered and normalised component spectra, weighted by
    the proportions in `gt_path` (a one-row CSV with one column per component label).

    This is how the simulated mixtures of the October 2026 grids were built: the mixture
    only has points that survive max_peak_fraction filtering in some component. Loading
    a saved mixture file and filtering it as a whole keeps points that are in no
    filtered component, and gives different results.
    """
    proportions = pd.read_csv(gt_path).loc[0]
    mixture = components[0] * proportions[components[0].label]
    for component in components[1:]:
        mixture += component * proportions[component.label]
    return mixture.normalized()

def load_simulated_mixture(mix_path, components, max_peak_fraction, scale_nucl, from_file=False,
                           verbose=False, gt_name="simulated_gt.csv"):
    """Simulated mixture for a grid run, normalised.

    Default: built in memory from `components` (already filtered with
    max_peak_fraction, scaled and normalised), weighted by the simulated_gt.csv next to
    `mix_path` (see mixture_from_filtered_components); `gt_name` is the name of that
    ground truth file.
    from_file=True: load the mixture file `mix_path` with `scale_nucl` and filter it as a
    whole with max_peak_fraction, which keeps points that are in no filtered component.
    `scale_nucl` must be the scaling the components were loaded with.
    """
    if from_file:
        return load_2d_spectrum(mix_path, scale_nucl=scale_nucl, max_peak_fraction=max_peak_fraction,
                                verbose=verbose).normalized()
    gt_path = os.path.join(os.path.dirname(os.path.normpath(mix_path)), gt_name)
    if not os.path.exists(gt_path):
        raise FileNotFoundError(f"building the mixture from the components needs the ground truth at {gt_path}")
    if verbose:
        print("mixture built from the filtered components with proportions from", gt_path)
    return mixture_from_filtered_components(components, gt_path)

def add_gaussian_noise(spectrum, sigma, seed=0, baseline="clip"):
    """Add N(0, sigma) noise to every intensity.

    Negative intensities are handled by `baseline`:
    "clip"  - set them to 0 and drop the zero points (default);
    "shift" - subtract the minimum from every point and keep all points
              (the original behaviour, used for the October 2026 noise grids).
    """
    if baseline not in ("clip", "shift"):
        raise ValueError(f"baseline must be 'clip' or 'shift', got {baseline!r}")

    rng = np.random.default_rng(seed)
    i_noisy = spectrum.intensities + rng.normal(0, sigma, size=len(spectrum.intensities))
    if baseline == "shift":
        return Spectrum(
            positions=spectrum.positions,
            intensities=i_noisy - i_noisy.min(),
            label=spectrum.label,
        )
    i_noisy = np.clip(i_noisy, 0, None)
    # drop the indices where the intensity is zero
    nonzero_indices = np.where(i_noisy > 0)[0]
    i_noisy = i_noisy[nonzero_indices]
    positions_noisy = spectrum.positions[:, nonzero_indices]
    spectrum_noisy = Spectrum(
        positions=positions_noisy,
        intensities=i_noisy,
        label = spectrum.label
    )
    return spectrum_noisy

def generate_mixture_from_components_old(components: list[Spectrum], folder_path, seed=0, v=False):

    # generate random proportions
    rng = np.random.default_rng(seed)
    proportions = rng.random(len(components))
    proportions = proportions / sum(proportions)
    if v: print(f"real proportions: {proportions}")

    # create mixture spectrum
    for i in range(len(components)):
        if i == 0: mixture = components[i] * proportions[i]
        else: mixture += components[i] * proportions[i]
    mixture = mixture.normalized()
    mixture.label = "mixture"
    if v: print("created mixture spectrum")

    if folder_path: 
        gt_path = f"{folder_path}/simulated_gt.csv"
        gt_out = open(gt_path, "w")
        gt_out.write(",".join([s.label for s in components]) + "\n")
        gt_out.write(",".join([str(p) for p in proportions]))
        gt_out.close()

    return mixture 

def plot_temperatures(data_path, 
                      max_peak_fraction=0.1, 
                      intensity_threshold=0.01,
                      cmap_name="plasma", 
                      figsize=(9,6), 
                      dpi=200,
                      alpha=0.8,
                      s=3,
                      hlim = (6, 11), 
                      nlim = (100, 136),
                      save_path = None,
                     ):

    if isinstance(data_path, list):
        for path in data_path:
            if not os.path.isfile(path): raise Exception("Path in a list is not a file path.")
            if path[-4:] != ".csv": raise Exception("Incorrect file extention,. Must be csv")
            paths = data_path
    elif os.path.isdir(data_path):
        paths = sorted(glob(data_path + "/*.csv"))
    else:
        raise Exception("Incorrect path. Should be 1) directory path with csv files 2) list of paths to csv files")
        
    cmap = plt.get_cmap(cmap_name)
    colors = cmap(np.linspace(0, 1, len(paths)))

    fig, ax = plt.subplots(1, 1, figsize=figsize, dpi=dpi, constrained_layout=True) #constrained_layout=True, squeeze=False, 
    for i, path in enumerate(paths):
        label = path.split("/")[-1].split(".")[0].split("_")[-1]
        df = pd.read_csv(path)
        if max_peak_fraction: 
            df = df[df['i'] > df.i.max()*max_peak_fraction]
        else: 
            df = df[df['i'] > intensity_threshold]
        ax.scatter(df['1H'], df['15N'], s=s, alpha=alpha, color=colors[i], label=label)
    
    plt.xlabel('1H (ppsrcm)')
    plt.xlim(hlim[0], hlim[1])
    plt.ylabel('15N (ppm)')
    plt.ylim(nlim[0], nlim[1])
    plt.title('$^1$H $^{15}$N HSQC spectra of GB1 protein')
    plt.grid(True)
    plt.gca().invert_xaxis()  # Often used for NMR spectra
    plt.gca().invert_yaxis()  # Often used for NMR spectra
    plt.legend(loc="upper left")

    if save_path: plt.savefig(save_path)
    return ax