#PlotSpectra

import matplotlib.pyplot as plt
from nir_forensics.dataView import ReadData
import pandas as pd
from nir_forensics.preprocessing import snv, savgol
from pathlib import Path
import seaborn as sns
import numpy as np
from scipy.interpolate import make_interp_spline



class PlotSpectra():
    """Visualizes raw NIR sprectra from forensic drug analysis datasets.

        Attributes:
            filename (str): Name of the Excel-File containg spectral data.
            sample_id (str): Unique identifier for the probe (e.g., "K11", "N5"), defaults to None
            rd (ReadData): instance of the ReadData class for file loading

        Example:
            >>> plotter = PlotSpectra("K_ASD.xlsx", "K11")
            >>> axes = plotter.plot_replicates()
            >>> plt.show()
    """

    def __init__(self, filename: str, sample_id: str = None):
        """Initialize PlotSpectra with file and sample identifier.

            Args:
                filename (str): Excel file name (e.g., "K_ASD.xlsx")
                sample_id (str. optional): Sample code to load (e.g., "K11"). Defaults to None
        
        """
        
        self.filename = filename
        self.sample_id = sample_id
        self.rd = ReadData(self.filename,self.sample_id)

    def plot_replicates(self) -> list:
        """Plot all replicates of a given sample.
        
        Creates subplots for each replicate of the sample, displaying
        absorbance vs. wavelength. Handles variable numbers of replicates
        (single to multiple) and adjusts layout accordingly.
        
        Returns:
            list: List of matplotlib.axes.Axes objects. Length equals number
                  of replicates. Always returns a list, even for single
                  replicate (for consistent API).
        
        Raises:
            ValueError: If no samples found for the given sample_id.
        """
        df = self.rd.get_sample()
        n_reps = len(df)
        if n_reps == 0:
            raise ValueError(f"No samples found for {self.sample_id}")
        instrument = self.rd.instrument
        if n_reps == 1:
            fig, ax = plt.subplots(figsize=(8,5))
            ax.plot(df.wl.astype(float),df.spectral_cols)
            ax.set_title(f"{instrument}, sample {df.iloc[0,0]} Rep 1")
            ax.set_xlabel("Wavelength (nm)")
            ax.set_ylabel("Absorbance")
            ax.grid(True, alpha=0.3)
            
            return [ax]
        if n_reps <= 4:
            fig, axes = plt.subplots(1,n_reps, figsize=(n_reps*4,4))
        else:
            fig, axes = plt.subplots(n_reps,1, figsize=(6,n_reps*2))
        for i in range(n_reps):
            axes[i].plot(df.wl.astype(float),df.spectral_cols)
            axes[i].set_title(f"{instrument}, sample {df.sprectral_cols} Rep {i+1}")
            axes[i].grid(True, alpha=0.3)
        fig.supxlabel("Wavelength (nm)", x=0.5, fontsize=12)
        fig.supylabel("Absorbance", y=0.5, fontsize=12)
        plt.tight_layout()
        return axes


def compare_devices(filenames: list, sample_id: str, apply_snv = False,
                    apply_deriv: int = 0,  # 0 = none, 1 = first derivative, 2 = second
                    window: int = 11) -> plt.Axes:
    """ Takes a sample from different files and compares spectra from instruments graphically
        Therefore for each sample a new instance of the class (PlotData) is needed
        
        Args:
            filenames (list(str)): Names of the Excel-files with the spactral data
            sample_id (str): Sample code to load (e.g., "N11" )
            apply_snv (bool): If True: performs a SNV to normalize the spectra. Defaults to False
            apply_deriv (int): whether the preprocessing should be used with 1 or 2 derivative (defaults to 0)
            window (int): window-length for the savgol filter, dafults to 11
        Returns:
            matplotlib.axes.Axes object with the spectra of one sample from different
            instruments in one plot 
    """
    fig, ax = plt.subplots(figsize = (10,6))
    for name in filenames:
        rd = ReadData(name, sample_id)
        df = rd.get_sample()
        wavelengths = rd.wl.astype(float)
        spectrum = df.sprectral_cols.astype(float)
        if apply_snv:
            spectrum = snv(spectrum)
            
        if apply_deriv != 0:
            spectrum = savgol(spectrum = spectrum, window = window, derivative = apply_deriv)
            
        ax.plot(wavelengths, spectrum, label = rd.instrument)
    ax.set_xlabel("Wavelength (nm)")
    if apply_deriv == 0:
        ax.set_ylabel("Absorbance")
    elif apply_deriv == 1:
        ax.set_ylabel("1st Derivative (Absorbance/nm)")
    else:
        ax.set_ylabel(f"{apply_deriv}nd Derivative (Absorbance/nm²)")
    ax.legend()
    ax.grid(True, alpha = 0.3)
    return ax



def compare_samples(metadata_filename: str,  path_metadata: str, samples_by_file: dict, apply_snv = False,
                    apply_deriv: int = 0,  # 0 = none, 1 = first derivative, 2 = second
                    window: int = 11, labels_by_sample: dict = None) -> plt.Axes:
    """ Takes a sample from different files and compares spectra from different sample_id graphically
        #Therefore for each sample a new instance of the class (PlotData) is needed
        
        Args:
            metadata_filename (str): Name of the metadata-file
            path_metadata (str):
            samples_by_file (dict): Mapping file -> list of sample ids,
            e.g. {"NCD_ASD.xlsx": ["D12", "D13"], "PAM_ASD.xlsx": ["PAM184"]}
            apply_snv (bool): If True: performs a SNV to normalize the spectra. Defaults to False
            apply_deriv (int): whether the preprocessing should be used with 1 or 2 derivative (defaults to 0)
            window (int): window-length for the savgol filter, defults to 11
        Returns:
            matplotlib.axes.Axes object with the spectra of each sample in given list in one plot 
    """
    df_metadata = get_metadata(metadata_filename, path_metadata)
    fig, ax = plt.subplots(figsize = (10,6))
    for filename, ids in samples_by_file.items():
        for sample in ids:
            rd = ReadData.load(filename)
            #df = rd.get_sample(sample)
            wavelengths = rd.wl.astype(float)
            spectrum = rd.get_avg_spectrum(sample)#df[rd.spectral_cols].astype(float)
            if apply_snv:
                spectrum = snv(spectrum)
                
            if apply_deriv != 0:
                spectrum = savgol(spectrum = spectrum, window = window, derivative = apply_deriv)

            matches = df_metadata[df_metadata["code"] == sample]
            label = matches["component"].iloc[0] if len(matches) > 0 else sample   
            if labels_by_sample and sample in labels_by_sample:
                label = labels_by_sample[sample]
            ax.plot(wavelengths, spectrum, label = label)
    ax.set_xlabel("Wavelength (nm)")
    if apply_deriv == 0:
        ax.set_ylabel("Absorbance")
    elif apply_deriv == 1:
        ax.set_ylabel("1st Derivative (Absorbance/nm)")
    else:
        ax.set_ylabel(f"{apply_deriv}nd Derivative (Absorbance/nm²)")
    ax.legend()
    ax.grid(True, alpha = 0.3)
    return ax


def get_metadata(metadata_filename: str, path :str):
    """ loads metadata-file as df
        Args:
            metadata_file (str): name of the file with Meta-data
            path (str): path to the file

        Returns:
            pd-DataFrame with metadata
       
    """
    return pd.read_excel(Path(path)/metadata_filename)


def plot_class_spectra(dataset: pd.DataFrame, instrument: str, apply_snv: bool = False, target="type"):
    
    """ Creates a 2x4 subplots figure of averaged spectra for each sample, grouped
    by type-variable. Median is also shown. 
    
    Args:
        dataset (pd.DataFrame) : preprocessed using build_modeling_dataset() dataset 
                                    of one instrument
                                    
        instrument (str) : instrument name for plot-title
        
        apply_snv (bool) : if TRUE SNV nomalization is applied, if False raw spectra are used
                            default = False
        
    Returns:
        2x4 subplots figure of averaged spectra, grouped by "type" for each sample
        with median shown. SNV is applied if set
    
    """

    # Identify wavelength columns
    numeric_mask = pd.to_numeric(dataset.columns, errors="coerce").notna()
    numeric_columns = dataset.columns[numeric_mask]
    wavelengths = pd.to_numeric(numeric_columns)

    # Apply SNV to each spectrum
    dataset = dataset.copy()
    if apply_snv:
        dataset[numeric_columns] = dataset[numeric_columns].apply(snv, axis=1)
   
    # Group spectra by substance type
    grouped = dataset.groupby(target, sort = False)[numeric_columns]
    group_sizes = grouped.size().sort_values(ascending=False)
    
    n_classes = 7 if target == "type_grouped" else 8
    ncols = 2
    nrows = int(np.ceil(n_classes / ncols))
    # Create subplot grid
    fig, axs = plt.subplots(nrows=nrows, ncols=ncols, figsize = (12,16))
    axs = axs.flat
    #axes = np.asarray(axes).flatten()
    for ax, substance_type in zip(axs, group_sizes.index):

        spectra = grouped.get_group(substance_type)
        median = spectra.median(axis=0)

        # Plot individual spectra
        ax.plot(
            wavelengths,
            spectra.T,
            alpha=0.2,
            linewidth=0.7
        )

        # Plot median spectrum
        ax.plot(
            wavelengths,
            median,
            color="black",
            linewidth=1.5,
            label="Median"
        )

        ax.set_title(f"{substance_type} (n={len(spectra)})")
        ax.set_xlabel("Wavelength (nm)")
        if apply_snv:
            ax.set_ylabel("SNV absorbance (a.u.)")
        else: 
            ax.set_ylabel("Absorbance (a.u.)")

    # Hide unused subplots
    # Hide unused subplots
    for ax in axs[len(group_sizes):]:
        ax.set_visible(False)
    if apply_snv:    
        fig.suptitle(f"{instrument}: SNV-normalized spectra by substance class")
    else: 
        fig.suptitle(f"{instrument}: Raw spectra by substance class")
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    return fig    

def plot_confusion_matrix_heatmap(conf_matrix, instrument: str,  labels, ax = None, cbar=True):
    """Create heatmap on confusion matrix for selected instrument
        Args:
            conf_matrix (np.array) : confusion matrix (pooled) of an instrument
            instrument (str) : Name of instrument for figure Title
            labels (list): list of strings with labels
            ax (matplotlib.axes.Axes, optional): Existing axes instance.
                                                If None, a new figure and axes are created.

        Returns:
            matplotlib.figure.Figure: Figure containing the heatmap.
    """
    if conf_matrix.shape != (len(labels), len(labels)):
        raise ValueError("Number of labels does not match confusion matrix dimensions.")
    if ax is None: 
       fig, ax = plt.subplots(figsize=(5, 4))
    else:
        fig = ax.figure
    
    sns.heatmap(
        conf_matrix,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        ax=ax,
        vmin=0,
        vmax=1,
        cbar=cbar
    )

    ax.set_title(instrument)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    return fig

def plot_spectra_with_feature_importance(
    dataset: pd.DataFrame,
    feature_importances: pd.DataFrame,
    instrument: str,
    model: str,
    apply_snv: bool = False,
    show_legend: bool = True,
    ax=None,
    spectrum_ylim=None,
    importance_ylim=None,
    target="type",
    labels = None
):
    """
    Plot spectra of one substance class and global model feature importance.

    The spectra are shown on the left y-axis.
    Feature importance is shown on a secondary right y-axis.

    If ax is provided, the plot is drawn into this existing axis.
    """

    # Identify wavelength columns
    numeric_mask = pd.to_numeric(dataset.columns, errors="coerce").notna()
    numeric_columns = dataset.columns[numeric_mask]
    wavelengths = pd.to_numeric(numeric_columns)
    
    if ax is None:
        fig, ax = plt.subplots(figsize=(12, 6))
    else:
        fig = ax.figure
    if labels is None:
       labels = dataset[target].dropna().unique().tolist()

    gray_values = np.linspace(0.25, 0.75, len(labels))
    # Select spectra of the chosen substance class
    for substance_type, gray in zip(labels, gray_values):
        spectra = dataset.loc[
            dataset[target] == substance_type,
            numeric_columns
        ].copy()

        if spectra.empty:
            continue
    
        # Apply SNV to spectra if requested
        if apply_snv:
            spectra = spectra.apply(snv, axis=1)
    
        median = spectra.median(axis=0)
        # Shift each class median to a common baseline
        median = (
            median - median.median()
            )
        # Plot median spectrum
        ax.plot(
            wavelengths,
            median,
            color=str(gray),
            linewidth=1,
            label=substance_type
        )

    # Sort feature importance by wavelength
    importance = (
        feature_importances
        .sort_values("wavelength")
        .copy()
    )

        # Create axis if none was provided
        
    
      

    # Plot feature importance on secondary y-axis
    ax_importance = ax.twinx()
    sum_importance = importance["importance"].sum()
    if sum_importance == 0:
        raise ValueError("Sum of feature importances is zero.")
    x = importance["wavelength"]
    y = importance["importance"]/sum_importance
    x_new = np.linspace(x.min(), x.max(), 300)
    
    spline = make_interp_spline(x, y, k=3)
    y_smooth = spline(x_new)
    ax_importance.plot(
        x_new,
        y_smooth,
        color="red",
        linewidth=1,
        label="Feature importance"
    )
    top_features = importance.nlargest(10, "importance")
    for wavelength in top_features["wavelength"]:
        ax_importance.axvline(
            wavelength,
            color="red",
            alpha=0.5,
            linestyle="--",
            linewidth=0.8
        )
    ax_importance.fill_between(
        x_new,
        y_smooth,
        alpha=0.15,
        color="red"
    )

    # Apply common axis limits if provided
    if spectrum_ylim is not None:
        ax.set_ylim(spectrum_ylim)

    if importance_ylim is not None:
        ax_importance.set_ylim(importance_ylim)

    # Labels and title
    ax.set_title(f"{instrument} - {target}: All substance classes")
    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("Baseline-centered absorbance (a.u.)")
    ax_importance.set_ylabel("Feature importance")

    if show_legend:
        lines1, labels1 = ax.get_legend_handles_labels()
        lines2, labels2 = ax_importance.get_legend_handles_labels()
    
        ax.legend(
            lines1 + lines2,
            labels1 + labels2,
            loc="upper left"
        )

    ax.grid(alpha=0.2)

    return fig
   
def plot_feature_importance_comparison(
    datasets,
    feature_importances,
    instruments,
    final_configs,
    target="type_grouped",
    figsize=None,
    subtitle=None,
    top_n=10
):
    """
    Plot class-wise median-centered raw spectra and feature importance
    for the final model configuration of each instrument.

    Each subplot shows:
    - Median-centered raw spectra for all substance classes.
    - Mean feature importance across the cross-validation folds,
      displayed as a light grey filled curve in the background.
    - The top_n most important features, highlighted as dark grey bars.

    Feature importances are averaged across the cross-validation folds.
    A secondary y-axis is used for feature importance.

    Parameters
    ----------
    datasets : dict
        Dictionary containing one raw dataset per instrument.
        Each dataset must include the target column and spectral
        columns named by their wavelengths.

    feature_importances : dict
        Dictionary mapping instrument names to DataFrames with columns
        'wavelength' and 'importance'.

    instruments : list
        Instruments to include in the plot.

    final_configs : dict
        Mapping of instrument names to tuples containing model name
        and preprocessing name.

    target : str, default="type_grouped"
        Target column used to group the spectra.

    figsize : tuple or None, default=None
        Figure size. If None, the size is determined from the number
        of instruments.

    subtitle : str or None, default=None
        Optional subtitle displayed below the main title.

    top_n : int, default=10
        Number of most important features to highlight.

    Returns
    -------
    fig : matplotlib.figure.Figure
        Generated figure.
    """

    n_instruments = len(instruments)
    ncols = 2
    nrows = int(np.ceil(n_instruments / ncols))

    if figsize is None:
        figsize = (14, 5.5 * nrows)

    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=figsize,
        squeeze=False
    )

    axes = axes.flatten()

    for ax, instrument in zip(axes, instruments):

        dataset = datasets[instrument]

        importance_df = (
            feature_importances[instrument]
            .sort_values("wavelength")
        )

        model, preprocessing = final_configs[instrument]

        # ---------------------------------------------------------
        # Feature importance as a filled background curve
        # ---------------------------------------------------------

        top_features = importance_df.nlargest(
            top_n,
            "importance"
        )

        # Create secondary axis
        ax_imp = ax.twinx()

        # Place feature importance behind the spectral curves
        ax_imp.set_zorder(0)
        ax.set_zorder(1)
        ax.patch.set_visible(False)

        wavelengths_fi = importance_df["wavelength"].to_numpy()
        importance = importance_df["importance"].to_numpy()

        # All features: light grey filled curve
        ax_imp.fill_between(
            wavelengths_fi,
            0,
            importance,
            color="lightgrey",
            alpha=0.9,
            zorder=0
        )

        # Top features: red dashed vertical lines
        for wavelength in top_features["wavelength"]:
            ax_imp.axvline(
                wavelength,
                color="red",
                linestyle="--",
                linewidth=1.0,
                alpha=0.85,
                zorder=2
            )

        ax_imp.set_ylim(
            0,
            importance.max() * 1.1
        )

        ax_imp.set_yticks([])
        ax_imp.set_ylabel("")
        ax_imp.spines["right"].set_visible(False)

        # ---------------------------------------------------------
        # Median-centered raw spectra for each substance class
        # ---------------------------------------------------------

        for substance_class in sorted(dataset[target].unique()):

            class_spectra = dataset.loc[
                dataset[target] == substance_class
            ]

            # Select only columns representing wavelengths
            wavelength_columns = []

            for column in class_spectra.columns:
                try:
                    float(column)
                    wavelength_columns.append(column)
                except (ValueError, TypeError):
                    continue

            spectra = class_spectra[wavelength_columns]

            median_spectrum = spectra.median(axis=0)

            median_centered = (
                median_spectrum - median_spectrum.median()
            )

            wavelengths = median_spectrum.index.astype(float)

            ax.plot(
                wavelengths,
                median_centered,
                linewidth=1.2,
                alpha=0.8,
                label=substance_class,
                zorder=2
            )

        # ---------------------------------------------------------
        # Axes formatting
        # ---------------------------------------------------------

        ax.set_title(
            f"{instrument} | {model} | {preprocessing}"
        )

        ax.set_xlabel("Wavelength [nm]")
        ax.set_ylabel("Median-centered signal")

        ax.grid(alpha=0.2)
        ax.set_axisbelow(True)

    # -------------------------------------------------------------
    # Remove unused axes
    # -------------------------------------------------------------

    for ax in axes[n_instruments:]:
        fig.delaxes(ax)

    # -------------------------------------------------------------
    # Figure title and subtitle
    # -------------------------------------------------------------

    fig.suptitle(
        "Spectral Classes and Feature Importance",
        fontsize=16,
        fontweight="bold",
        y=0.99
    )

    if subtitle:
        fig.text(
            0.5,
            0.955,
            subtitle,
            ha="center",
            fontsize=11
        )

    # -------------------------------------------------------------
    # Shared legend
    # -------------------------------------------------------------

    handles, labels = axes[0].get_legend_handles_labels()

    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=4,
        bbox_to_anchor=(0.5, 0.01),
        frameon=False
    )

    fig.tight_layout(
        rect=[0, 0.07, 1, 0.92 if subtitle else 0.95]
    )

    return fig
 
def plot_class_median_with_instrument_ranges(
    dataset: pd.DataFrame,
    substance_class: str = "MDMA",
    target: str = "type_grouped"
) -> plt.Axes:
    """
    Plot the median-centered ASD spectrum of one substance class
    and indicate the wavelength ranges covered by different NIR instruments.

    The median spectrum is calculated across all samples belonging
    to the selected substance class. Its median value across the
    wavelength range is subtracted to remove absolute signal-level
    differences while preserving the spectral shape.

    Instrument wavelength ranges are indicated by shaded background
    regions. Overlapping regions visualize which spectral ranges are
    covered by multiple instruments.

    Args:
        dataset (pd.DataFrame):
            ASD modeling dataset created with build_modeling_dataset().
            Must contain wavelength columns and the selected target column.

        substance_class (str):
            Substance class to plot. Defaults to "MDMA".

        target (str):
            Target column used for grouping. Defaults to "type_grouped".

    Returns:
        matplotlib.axes.Axes:
            Axes containing the median-centered class spectrum and
            instrument wavelength ranges.

    Raises:
        ValueError:
            If the selected substance class is not present in the dataset
            or no wavelength columns are found.
    """

    # Identify wavelength columns
    numeric_mask = pd.to_numeric(
        dataset.columns, errors="coerce"
    ).notna()

    numeric_columns = dataset.columns[numeric_mask]
    wavelengths = pd.to_numeric(numeric_columns)

    if len(numeric_columns) == 0:
        raise ValueError("No wavelength columns found in dataset.")

    # Select spectra of the chosen substance class
    spectra = dataset.loc[
        dataset[target] == substance_class,
        numeric_columns
    ]

    if spectra.empty:
        raise ValueError(
            f"No spectra found for substance class '{substance_class}'."
        )

    # Calculate median spectrum and center it
    median_spectrum = spectra.median(axis=0)
    median_spectrum -= median_spectrum.median()

    # Instrument wavelength ranges
    instrument_ranges = {
        "Scio": (740, 1070, "tab:blue"),
        "MicroNIR": (908.1, 1676.2, "tab:orange"),
        "NeoSpectra": (1299.4, 2493.9, "tab:green"),
        "NIRONE": (1550, wavelengths.max(), "tab:red")
    }

    fig, ax = plt.subplots(figsize=(12, 6))

    # Plot instrument wavelength ranges
    for instrument, (wl_min, wl_max, color) in instrument_ranges.items():
        ax.axvspan(
            wl_min,
            wl_max,
            color=color,
            alpha=0.25,
            label=instrument
        )

    # Plot median spectrum
    ax.plot(
        wavelengths,
        median_spectrum,
        color="black",
        linewidth=1.5,
        label=f"{substance_class} median (n={len(spectra)})"
    )

    ax.set_title(
        f"ASD median spectrum of {substance_class} "
        "and instrument wavelength ranges"
    )
    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("Median-centered absorbance (a.u.)")
    ax.grid(alpha=0.3)
    ax.legend()

    fig.tight_layout()

    return ax  

        
def plot_class_median_with_instrument_spectra(
    asd_dataset: pd.DataFrame,
    instrument_datasets: dict,
    substance_class: str = "MDMA",
    target: str = "type_grouped"
) -> plt.Axes:
    """
    Plot median-centered spectra of one substance class measured
    with ASD and multiple NIR instruments.

    The ASD median spectrum is used as a reference and plotted in black.
    Median spectra from the individual instruments are overlaid in
    different colors. Each spectrum is centered by subtracting its
    median value across the wavelength range.

    Instrument wavelength ranges are additionally indicated by subtle
    background shading.

    Args:
        asd_dataset (pd.DataFrame):
            ASD modeling dataset created with build_modeling_dataset().

        instrument_datasets (dict):
            Dictionary mapping instrument names to their modeling
            datasets, e.g. {"Scio": scio, "MicroNIR": micronir}.

        substance_class (str):
            Substance class to plot. Defaults to "MDMA".

        target (str):
            Target column used for grouping. Defaults to "type_grouped".

    Returns:
        matplotlib.axes.Axes:
            Axes containing the median-centered spectra of ASD
            and all selected instruments.

    Raises:
        ValueError:
            If the selected substance class is not present in a dataset
            or no wavelength columns are found.
    """

    fig, ax = plt.subplots(figsize=(12, 6))

    colors = {
        "Scio": "tab:blue",
        "MicroNIR": "tab:orange",
        "NeoSpectra": "tab:green",
        "NIRONE": "tab:red"
    }

    def get_median_spectrum(dataset):
        # Identify and sort wavelength columns
        numeric_mask = pd.to_numeric(
            dataset.columns, errors="coerce"
        ).notna()

        numeric_columns = dataset.columns[numeric_mask]
        wavelengths = pd.to_numeric(numeric_columns)

        if len(numeric_columns) == 0:
            raise ValueError("No wavelength columns found.")

        order = np.argsort(wavelengths)
        numeric_columns = numeric_columns[order]
        wavelengths = wavelengths[order]

        # Select samples of the chosen substance class
        spectra = dataset.loc[
            dataset[target] == substance_class,
            numeric_columns
        ]

        if spectra.empty:
            raise ValueError(
                f"No spectra found for '{substance_class}'."
            )

        # Calculate and center median spectrum
        median = spectra.median(axis=0)
        median -= median.median()

        return wavelengths, median, len(spectra)

    # ASD reference spectrum
    wavelengths, median, n = get_median_spectrum(asd_dataset)

    ax.plot(
        wavelengths,
        median,
        color="black",
        linewidth=1.8,
        label=f"ASD (n={n})",
        zorder=10
    )

    # Instrument spectra
    for instrument, dataset in instrument_datasets.items():

        wavelengths, median, n = get_median_spectrum(dataset)
        color = colors.get(instrument, "gray")

        # Subtle background shading
        ax.axvspan(
            wavelengths.min(),
            wavelengths.max(),
            color=color,
            alpha=0.07,
            zorder=0
        )

        ax.plot(
            wavelengths,
            median,
            color=color,
            linewidth=1.5,
            label=f"{instrument} (n={n})",
            zorder=5
        )

    ax.set_title(
        f"Median spectra of {substance_class} across NIR instruments"
    )
    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("Median-centered signal (a.u.)")
    ax.grid(alpha=0.3)
    ax.legend()

    fig.tight_layout()

    return ax        
