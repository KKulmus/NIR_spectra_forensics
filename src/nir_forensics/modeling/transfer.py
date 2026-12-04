#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Dec  2 15:02:44 2026

@author: kathrin
"""
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix
)

from nir_forensics.modeling.dataset import build_modeling_dataset
from nir_forensics.preprocessing import interpolate_to_grid, savgol, snv
from nir_forensics.paths import PROJECT_ROOT
from nir_forensics.plots import (
    plot_class_median_with_instrument_ranges,
    plot_class_median_with_instrument_spectra,
    plot_confusion_matrix_heatmap
)



def prepare_asd_for_instrument( 
        instrument: str,
        apply_savgol: bool = False,
        derivative: int = 2,
        apply_snv: bool = False
        ):
    """Prepare ASD spectra for cross-instrument evaluation.

    ASD spectra are interpolated onto the wavelength grid of the target
    instrument. Optional SNV normalization and Savitzky-Golay filtering
    are applied after interpolation to match the preprocessing used
    during model training.

    Args:
        instrument (str): Target instrument defining the wavelength grid.
        apply_savgol (bool): Whether to apply Savitzky-Golay filtering.
            Defaults to False.
        derivative (int): Derivative order for Savitzky-Golay filtering
            (0 = smoothing only). Defaults to 2.
        apply_snv (bool): Whether to apply SNV normalization before
            Savitzky-Golay filtering. If apply_savgol is False, SNV is
            applied independently. Defaults to False.

    Returns:
        pd.DataFrame: ASD dataset interpolated onto the target instrument's
            wavelength grid, including original metadata and optionally
            preprocessed spectral features.
    """
    
    asd_spectra = build_modeling_dataset("Asd")
    target_data = build_modeling_dataset(instrument)
    target_wavelength = [d for d in target_data.columns if isinstance(d, (float, int))] 

    spectral_columns = [
        col for col in asd_spectra.columns
        if isinstance(col, (int, float, np.number))
    ]

    asd_trunc = asd_spectra[spectral_columns].apply(
        interpolate_to_grid,
        axis=1,
        target_wavelength=target_wavelength
    )
    
    # Calculate wavelength spacing of target instrument
    delta = np.diff(target_wavelength).mean()

    if apply_savgol:
        asd_trunc = asd_trunc.apply(
            savgol,
            axis=1,
            derivative=derivative,
            apply_snv=apply_snv,
            delta=delta
        )

    elif apply_snv:
        asd_trunc = asd_trunc.apply(snv, axis=1)

    asd_trunc = pd.concat(
        [asd_spectra.drop(columns=spectral_columns), asd_trunc],
        axis=1
    )

    return asd_trunc
    
def load_selected_models():
    """
    Load the five fold models for each selected instrument and preprocessing
    configuration.

    Returns
    -------
    dict
        Dictionary containing the loaded models, indexed by instrument,
        preprocessing method and fold number.

    Raises
    ------
    FileNotFoundError
        If the model directory for a selected configuration does not exist.
    ValueError
        If the expected five folds (0–4) are not all available.
    """
    model_dir = PROJECT_ROOT / "results" / "models"

    selected_models = {
        ("MicroNIR", "ExtraTrees_optimized", "svg_2_snv"),
        ("NeoSpectra", "ExtraTrees_optimized", "svg_2_snv_153_features"),
        ("Scio", "ExtraTrees_optimized", "svg_2"),
        ("NIRONE", "ExtraTrees_optimized", "svg_2"),
    }

    expected_folds = set(range(5))
    loaded_models = {}

    for instrument, model, preprocessing in selected_models:
        model_path = (
            model_dir / instrument / model / preprocessing / "type_grouped"
        )

        if not model_path.is_dir():
            raise FileNotFoundError(
                f"Model directory not found: {model_path}"
            )

        model_files = sorted(model_path.glob("fold_*.joblib"))

        fold_models = {
            int(path.stem.split("_")[1]): joblib.load(path)
            for path in model_files
        }

        loaded_folds = set(fold_models)

        if loaded_folds != expected_folds:
            raise ValueError(
                f"Expected folds {sorted(expected_folds)} for "
                f"{instrument} ({preprocessing}), "
                f"but found {sorted(loaded_folds)}."
            )

        loaded_models[(instrument, preprocessing)] = fold_models

    return loaded_models

def predict_asd(instrument, preprocessing, loaded_models):
    apply_snv = "_snv" in preprocessing
    asd = prepare_asd_for_instrument(
        instrument=instrument,
        apply_savgol=True,
        derivative=2,
        apply_snv=apply_snv
    )

    feature_columns = [
        col for col in asd.columns
        if str(col).replace(".", "", 1).isdigit()
    ]

    X_asd = asd[feature_columns]

    predictions = {
        fold: model.predict(X_asd)
        for fold, model in loaded_models[(instrument, preprocessing)].items()
    }

    return asd, predictions



def evaluate_prediction_agreement(asd, predictions):
    predictions_df = pd.DataFrame(predictions)

    prediction_counts = predictions_df.apply(
        lambda row: row.value_counts(),
        axis=1
    ).fillna(0).astype(int)

    prediction_counts["agreement"] = (
        prediction_counts.max(axis=1) / len(predictions)
    )

    disagreement = prediction_counts[
        prediction_counts["agreement"] < 1.0
    ].copy()

    disagreement.insert(
        0,
        "ASD_sample",
        asd.iloc[disagreement.index]["code"].values
    )

    return prediction_counts, disagreement

def evaluate_transfer_performance(asd, predictions):
    y_true = asd["type_grouped"]

    results = []

    for fold, y_pred in predictions.items():
        results.append({
            "fold": fold,
            "accuracy": accuracy_score(y_true, y_pred),
            "balanced_accuracy": balanced_accuracy_score(y_true, y_pred)
        })

    return pd.DataFrame(results)


def evaluate_classification(asd, predictions):
    y_true = asd["type_grouped"]

    results = []

    for fold, y_pred in predictions.items():
        report = classification_report(
            y_true,
            y_pred,
            output_dict=True,
            zero_division=0
        )

        for label, metrics in report.items():
            if label in y_true.unique():
                results.append({
                    "fold": fold,
                    "class": label,
                    "recall": metrics["recall"],
                    "precision": metrics["precision"],
                    "support": metrics["support"]
                })

    return pd.DataFrame(results)

def plot_asd_confusion_matrices(asd_predictions, target="type_grouped"):
    """
    Plot mean row-normalized confusion matrices for the four instruments.

    For each instrument, a confusion matrix is calculated separately
    for each of the five fold models. The normalized matrices are then
    averaged to show the mean cross-instrument transfer performance.

    Parameters
    ----------
    asd_predictions : dict
        Dictionary mapping instrument names to tuples containing
        the ASD dataset and the fold predictions.

    target : str, default="type_grouped"
        Target column used for classification.

    Returns
    -------
    fig : matplotlib.figure.Figure
        Generated figure.
    """

    instruments = [
        "MicroNIR",
        "NeoSpectra",
        "Scio",
        "NIRONE"
    ]

    labels = [
    "2C-B_phenethylamine-psychedelics",
    "MDMA",
    "amphetamine_type",
    "cathinone",
    "cocaine",
    "ketamine",
    "unknown"
]

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(13, 10)
    )

    axes = axes.flatten()

    for i, (ax, instrument) in enumerate(
        zip(axes, instruments)
    ):

        asd, predictions = asd_predictions[instrument]
        y_true = asd[target]

        # Calculate one normalized confusion matrix per fold
        fold_matrices = []

        for y_pred in predictions.values():

            cm = confusion_matrix(
                y_true,
                y_pred,
                labels=labels,
                normalize="true"
            )

            fold_matrices.append(cm)

        # Mean confusion matrix across folds
        mean_matrix = np.mean(
            fold_matrices,
            axis=0
        )

        plot_confusion_matrix_heatmap(
            conf_matrix=mean_matrix,
            instrument=instrument,
            labels=labels,
            ax=ax,
            cbar=False
        )

        # Tick labels only on bottom and left
        if i < 2:
            ax.set_xticklabels([])
            ax.tick_params(axis="x", length=0)

        if i % 2 == 1:
            ax.set_yticklabels([])
            ax.tick_params(axis="y", length=0)

        ax.set_xlabel("")
        ax.set_ylabel("")

    # Common colorbar
    sm = plt.cm.ScalarMappable(
        cmap="Blues",
        norm=plt.Normalize(vmin=0, vmax=1)
    )
    sm.set_array([])

    cbar_ax = fig.add_axes([0.94, 0.45, 0.015, 0.32])
    fig.colorbar(sm, cax=cbar_ax)

    # Common axis labels
    fig.supxlabel(
        "Predicted label",
        fontsize=14,
        fontweight="bold",
        y=0.22,
        x=0.5
    )

    fig.supylabel(
        "True label",
        fontsize=14,
        fontweight="bold",
        x=0.22,
        y=0.71
    )

    fig.suptitle(
        "ASD Cross-Instrument Confusion Matrices",
        fontsize=16,
        fontweight="bold",
        y=0.90,
        x=0.62
    )

    plt.tight_layout(
        rect=[0.13, 0.12, 0.92, 0.92]
    )

    fig.subplots_adjust(wspace=0.12)

    return fig



if __name__ == "__main__":

    loaded_models = load_selected_models()
    
    asd_micronir, predictions_micronir = predict_asd(
        "MicroNIR", "svg_2_snv", loaded_models
    )
    asd_neospectra, predictions_neospectra = predict_asd(
        "NeoSpectra", "svg_2_snv_153_features", loaded_models
    )
    
    asd_scio, predictions_scio = predict_asd(
        "Scio", "svg_2", loaded_models
    )
    
    asd_nirone, predictions_nirone = predict_asd(
        "NIRONE", "svg_2", loaded_models
    )
    asd_predictions = {
        "MicroNIR": (asd_micronir, predictions_micronir),
        "NeoSpectra": (asd_neospectra, predictions_neospectra),
        "Scio": (asd_scio, predictions_scio),
        "NIRONE": (asd_nirone, predictions_nirone)
    }
    for instrument, asd, predictions in [
        ("NeoSpectra", asd_neospectra, predictions_neospectra),
        ("Scio", asd_scio, predictions_scio),
        ("NIRONE", asd_nirone, predictions_nirone),
        ("MicroNIR", asd_micronir, predictions_micronir)
    ]:
        print(f"\n=== {instrument} ===")
    
        transfer_results = evaluate_transfer_performance(asd, predictions)
        print(transfer_results.round(3).to_string(index=False))
    
        print("\nClass-wise performance:")
        class_results = evaluate_classification(asd, predictions)
        print(class_results.round(3).to_string(index=False))
        
    asd = build_modeling_dataset("Asd")
    
    plot_class_median_with_instrument_ranges(
        dataset=asd,
        substance_class="MDMA"
    )
       
    instruments = ["Scio", "MicroNIR", "NeoSpectra", "NIRONE"]
    
    instrument_datasets = {
        instrument: build_modeling_dataset(instrument)
        for instrument in instruments
    }
    
    asd = build_modeling_dataset("Asd")
    
    plot_class_median_with_instrument_spectra(
        asd_dataset=asd,
        instrument_datasets=instrument_datasets,
        substance_class="MDMA"
    )
    
  
    fig = plot_asd_confusion_matrices(asd_predictions)
    
    fig.savefig(
        PROJECT_ROOT / "figs/asd_cross_instrument_confusion_matrices.png",
        dpi=300,
        bbox_inches="tight"
    )
    
    plt.show()