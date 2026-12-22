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

def read_hsqc_matrix(path):
    """Read an HSQC exported as a dense tab-separated matrix.

    Layout (Mnova export, Data/Aachmann_HSQC): row 0 holds the 1H axis (ppm) after an
    empty corner cell, column 0 holds the 13C axis (ppm), every line ends with a tab.
    Returns (c_ppm, h_ppm, z) with z of shape (len(c_ppm), len(h_ppm)).
    """
    a = np.genfromtxt(path, delimiter="\t")
    # The trailing tab adds a column that is NaN in every data row.
    a = a[:, ~np.all(np.isnan(a[1:]), axis=0)]
    h_ppm, c_ppm, z = a[0, 1:], a[1:, 0], a[1:, 1:]
    if np.isnan(h_ppm).any() or np.isnan(c_ppm).any() or np.isnan(z).any():
        raise ValueError(f"{path}: NaN left in the axes or the data after dropping the trailing column")
    return c_ppm, h_ppm, z


def hsqc_noise_sigma(z):
    """Robust noise standard deviation of an HSQC matrix: 1.4826 * MAD of all points.

    Most of an HSQC matrix is baseline, so the median absolute deviation measures the noise
    and is barely affected by the cross-peaks.
    """
    return 1.4826 * float(np.median(np.abs(z - np.median(z))))


def hsqc_threshold(z, max_peak_fraction, noise_floor=None):
    """Intensity threshold max(max_peak_fraction * max, noise_floor * sigma).

    noise_floor is in units of the noise standard deviation (hsqc_noise_sigma); None
    disables it. In a low signal-to-noise spectrum max_peak_fraction * max can fall inside
    the noise (in Data/Aachmann_HSQC, 0.05 * max is 1.4-3.2 sigma in 3_tri, 4_tri and 8_tri),
    and the noise floor then sets the threshold. Where 0.05 * max is well above the noise
    the floor has no effect.
    """
    if not max_peak_fraction or max_peak_fraction <= 0:
        raise ValueError("max_peak_fraction must be > 0")
    threshold = z.max() * max_peak_fraction
    if noise_floor is not None:
        if noise_floor <= 0:
            raise ValueError("noise_floor must be > 0 (or None to disable it)")
        threshold = max(threshold, noise_floor * hsqc_noise_sigma(z))
    return threshold


def nf_tag(noise_floor):
    """File-name tag for a noise floor: '' when disabled, '_nf_<k>' otherwise."""
    return "" if noise_floor is None else f"_nf_{noise_floor:g}"


def load_hsqc_matrix(path,
                     scale_nucl,
                     max_peak_fraction=0.05,
                     noise_floor=None,
                     verbose=False,
                     ):
    """Load a dense-matrix HSQC (see read_hsqc_matrix) as a 2D Spectrum, positions (13C, 1H).

    Every grid point with intensity above max_peak_fraction * max is kept as one point;
    points at or below it, including all negative values, are dropped. max_peak_fraction
    must be > 0, because the matrices carry negative noise and phase artefacts.
    noise_floor (in units of the noise sigma, see hsqc_threshold) raises the threshold to
    noise_floor * sigma where that is higher; None (default) disables it.

    scale_nucl: as in load_2d_spectrum, e.g. {"13C": 10} divides the 13C positions by 10;
    {} for no scaling. Required: the scaling changes every transport distance.

    The spectra in Data/Aachmann_HSQC are on different grids (1H step 0.0095-0.0117 ppm,
    13C step 0.117 or 0.146 ppm) and their intensity scales differ by orders of magnitude;
    normalise before mixing or deconvolving.
    """
    if scale_nucl is None:
        raise TypeError("load_hsqc_matrix: scale_nucl is required; pass {} for no scaling "
                        "or e.g. {'13C': 10} to divide the 13C positions by 10")
    unknown = set(scale_nucl) - {"13C", "1H"}
    if unknown:
        raise ValueError(f"load_hsqc_matrix: unknown nuclei in scale_nucl: {sorted(unknown)}")

    label = os.path.basename(path).split(".")[0]
    c_ppm, h_ppm, z = read_hsqc_matrix(path)
    C, H = np.meshgrid(c_ppm, h_ppm, indexing="ij")
    threshold = hsqc_threshold(z, max_peak_fraction, noise_floor)
    keep = z > threshold
    if verbose:
        positive = z[z > 0].sum()
        print(f"{label}\ngrid {z.shape[0]} x {z.shape[1]} (13C x 1H), "
              f"max {z.max():.4g}, min {z.min():.4g}, noise sigma {hsqc_noise_sigma(z):.4g}\n"
              f"points above {threshold:.4g} (max * {max_peak_fraction}, noise floor {noise_floor}): {keep.sum()}, "
              f"% of positive signal left: {100 * z[keep].sum() / positive:.2f}\n")

    positions = np.vstack([C[keep] / scale_nucl.get("13C", 1),
                           H[keep] / scale_nucl.get("1H", 1)])
    return Spectrum(positions=positions,
                    intensities=z[keep],
                    label=label,
                    )


def load_hsqc_maxima(path,
                     scale_nucl,
                     max_peak_fraction=0.05,
                     size=(5, 5),
                     noise_floor=None,
                     verbose=False,
                     ):
    """Load a dense-matrix HSQC (see read_hsqc_matrix) as its local maxima, positions (13C, 1H).

    A point is kept if it is the maximum of the `size` window (13C points x 1H points)
    centred on it and above max_peak_fraction * max, or above noise_floor * sigma where that
    is higher (see hsqc_threshold; None disables the noise floor). Its intensity is the peak height, not
    the peak volume. Use against point templates: a broad peak given as many grid points can
    be matched more cheaply by a mixture of templates scattered inside it than by the one
    template it belongs to.

    scale_nucl: as in load_hsqc_matrix. Required.
    """
    from scipy.ndimage import maximum_filter

    if scale_nucl is None:
        raise TypeError("load_hsqc_maxima: scale_nucl is required; pass {} for no scaling "
                        "or e.g. {'13C': 10} to divide the 13C positions by 10")
    unknown = set(scale_nucl) - {"13C", "1H"}
    if unknown:
        raise ValueError(f"load_hsqc_maxima: unknown nuclei in scale_nucl: {sorted(unknown)}")

    label = os.path.basename(path).split(".")[0]
    c_ppm, h_ppm, z = read_hsqc_matrix(path)
    threshold = hsqc_threshold(z, max_peak_fraction, noise_floor)
    keep = (z == maximum_filter(z, size=size, mode="nearest")) & (z > threshold)
    ci, hi = np.nonzero(keep)
    if verbose:
        print(f"{label}\nlocal maxima ({size[0]} x {size[1]}) above {threshold:.4g} "
              f"(max * {max_peak_fraction}, noise floor {noise_floor} sigma, "
              f"sigma {hsqc_noise_sigma(z):.4g}): {len(ci)}\n")
    positions = np.vstack([c_ppm[ci] / scale_nucl.get("13C", 1),
                           h_ppm[hi] / scale_nucl.get("1H", 1)])
    return Spectrum(positions=positions,
                    intensities=z[ci, hi],
                    label=label,
                    )


def generate_mixture_from_components(components_path,
                                       load_func=None,
                                       nuclei_names = ["13C", "1H"],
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

    if seed == 0: mixture_name, gt_name = "simulated_mixture.csv", "simulated_gt.csv"
    else: mixture_name, gt_name = f"simulated_mixture_{seed}.csv", f"simulated_gt_{seed}.csv"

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