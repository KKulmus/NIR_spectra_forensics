#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Nov 18 13:14:38 2026

@author: kathrin
"""
import sys
import warnings

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score, recall_score


from nir_forensics.modeling.ml_models import (
    fit_extra_trees_classifier
)
from nir_forensics.modeling.metrics import calculate_confusion_matrix, get_target_labels
from nir_forensics.modeling.dataset import build_modeling_dataset
from nir_forensics.plots import (
    plot_confusion_matrix_heatmap,
    plot_feature_importance_comparison
)
from nir_forensics.paths import PROJECT_ROOT, PREDICTIONS_DIR
 

sys.path.insert(0, str(PROJECT_ROOT))
from analysis.models import calculate_mean_feature_importances

##helper Functions for evaluation
def compare_models_fold_wise(out_dict, instrument, model1, model2):
    model1_f1 = out_dict[(instrument, model1)]["metrics"]["fold_evaluation"]["f1_scores"]
    model2_f1 = out_dict[(instrument, model2)]["metrics"]["fold_evaluation"]["f1_scores"]
    comparison = model1_f1.merge(
        model2_f1,
        on="fold",
        suffixes=(f"_{model1}", f"_{model2}")
    )
    comparison["Macro-F1-Diff"] = comparison[f"Macro-F1_{model2}"]-comparison[f"Macro-F1_{model1}"]
    comparison["Weighted-F1-Diff"] = comparison[f"Weighted-F1_{model2}"]-comparison[f"Weighted-F1_{model1}"]
    return comparison

def compare_pooled_results(out_dict, instrument, model1, model2, target="type"):
    l1 = []
    l2 = []
    labels = get_target_labels(target)
    for i in range(len(labels)):
        l1.append(out_dict[(instrument, model1)]["confusion_matrix"][i, i])
        l2.append(out_dict[(instrument, model2)]["confusion_matrix"][i, i])
    l1 = pd.Series(l1)
    l2 = pd.Series(l2)
    temp_dict = {f"Substance {instrument}": labels,
                 f"{model1}":l1,
                 f"{model2}":l2,
                 "Difference":l2-l1
                  }
    df = pd.DataFrame(temp_dict)
    return df
 
def compare_true_and_predicted_counts(out_dict, instrument, model):
    pred_counts = pd.Series(dtype=int)
    true_counts = pd.Series(dtype=int)

    for i in range(len(out_dict[(instrument, model)]["predictions"])):
        pred_counts = pred_counts.add(
            pd.Series(
                out_dict[(instrument, model)]["predictions"][i]["predictions"]
            ).value_counts(),
            fill_value=0
        )
        true_counts = true_counts.add(
           pd.Series(
               out_dict[(instrument, model)]["predictions"][i]["true_labels"]
           ).value_counts(),
           fill_value=0
       )
        
    difference = pred_counts - true_counts
    
    df = pd.concat(
    [true_counts, pred_counts, difference],
    axis=1,
    keys=["True", "Predicted", "Difference"]
    )
    return df

def compare_preprocessing_results(instruments,
                                  model_names,
                                  preprocessing_variants=None,
                                  target="type"):
    """
    Compare model performance across different preprocessing variants.

    Calculates mean and standard deviation of Macro-F1 and Weighted-F1
    across all cross-validation folds.

    Args:
        instruments (list): Instruments to evaluate.
        model_names (list): Model names as used in the prediction directory.
        preprocessing_variants (list, optional): Preprocessing identifiers.
            Defaults to raw, SG derivatives 0-2, with and without SNV.
        target (str): Name of target column. Defaults to type

    Returns:
        pd.DataFrame: Comparison of preprocessing variants with columns:
            instrument, model, preprocessing, n_folds,
            macro_f1_mean, macro_f1_std,
            weighted_f1_mean, weighted_f1_std.
    """
    labels = get_target_labels(target)
    if preprocessing_variants is None:
        preprocessing_variants = [
            "raw",
            "svg_0",
            "svg_1",
            "svg_2",
            "svg_0_snv",
            "svg_1_snv",
            "svg_2_snv"
        ]

    results_summary = []

    for instrument in instruments:
        for model_name in model_names:
            for preprocessing in preprocessing_variants:

                prediction_path = (
                    PREDICTIONS_DIR
                    / instrument
                    / model_name
                    / preprocessing
                    / target
                    / "all_folds.pkl"
                )

                if not prediction_path.exists():
                    warnings.warn(
                        f"Missing predictions: {prediction_path}",
                        UserWarning
                    )
                    continue

                fold_results = joblib.load(prediction_path)

                macro_f1_scores = []
                weighted_f1_scores = []

                for fold in fold_results:
                    y_true = fold["true_labels"]
                    y_pred = fold["predictions"]

                    macro_f1_scores.append(
                        f1_score(
                            y_true,
                            y_pred,
                            average="macro",
                            zero_division=0,
                            labels=labels
                        )
                    )

                    weighted_f1_scores.append(
                        f1_score(
                            y_true,
                            y_pred,
                            average="weighted",
                            zero_division=0,
                            labels=labels
                        )
                    )

                results_summary.append({
                    "instrument": instrument,
                    "model": model_name,
                    "preprocessing": preprocessing,
                    "n_folds": len(fold_results),
                    "macro_f1_mean": np.mean(macro_f1_scores),
                    "macro_f1_std": np.std(macro_f1_scores, ddof=1),
                    "weighted_f1_mean": np.mean(weighted_f1_scores),
                    "weighted_f1_std": np.std(weighted_f1_scores, ddof=1)
                })

    comparison = pd.DataFrame(results_summary)

    if not comparison.empty:
        comparison = comparison.sort_values(
            ["instrument", "model", "macro_f1_mean"],
            ascending=[True, True, False]
        ).reset_index(drop=True)

    return comparison

def plot_preprocessing_confusion_matrices(
        results_dict,
        instruments=None,
        model="ExtraTrees",
        preprocessings=("raw", "svg_2", "svg_2_snv"),
        target="type"
):
    """
    Plot pooled, row-normalized confusion matrices for different
    preprocessing configurations of one model.

    One figure per instrument, with one subplot per preprocessing.
    """
    labels = get_target_labels(target)
    if instruments is None:
        instruments = ["MicroNIR", "NIRONE", "NeoSpectra", "Scio"]

    figures = {}

    for instrument in instruments:

        fig, axes = plt.subplots(
            1,
            len(preprocessings),
            figsize=(18, 5)
        )
        axes = np.atleast_1d(axes)

        for ax, preprocessing in zip(axes, preprocessings):

            conf_matrix = results_dict[
                (instrument, model, preprocessing)
            ]["confusion_matrix"]

            plot_confusion_matrix_heatmap(
                conf_matrix,
                instrument=preprocessing,
                ax=ax,
                labels=labels
            )

        fig.suptitle(f"{instrument}: {model}", fontsize=14)
        fig.tight_layout()

        figures[instrument] = fig

    return figures

def load_preprocessing_results(instruments, model, preprocessings, target="type"):
    results_dict = {}

    for instrument in instruments:
        for preprocessing in preprocessings:

            prediction_path = (
                PREDICTIONS_DIR
                / instrument
                / model
                / preprocessing
                / target
                / "all_folds.pkl"
            )

            fold_results = joblib.load(prediction_path)

            conf_matrix = calculate_confusion_matrix(fold_results, target=target)

            results_dict[(instrument, model, preprocessing)] = {
                "predictions": fold_results,
                "confusion_matrix": conf_matrix
            }

    return results_dict

def compare_class_recall_preprocessing(
        instruments,
        model="ExtraTrees",
        preprocessings=("raw", "svg_2", "svg_2_snv"),
        target="type"
):
    """
    Compare class-wise recall and support across preprocessing variants.

    Support is calculated from the pooled true labels of all folds.
    Recall is extracted from the pooled, row-normalized confusion matrix
    .
    Args: 
        instruments (list): list of strings with names of the instruments in question
        model (str): name of the model. defaults to "ExtraTrees"
        preprocessings (tuple): tuple of strings with lael-name of preprocessing of the data
                                defaults to ("raw", "svg_2", "svg_2_snv")
        target (str): Name of the target. Defaults to "type"

    Returns:
        pd.DataFrame: One row per instrument and substance class.
    """
    labels = get_target_labels(target)
    results = []

    for instrument in instruments:

        instrument_results = {}

        for preprocessing in preprocessings:

            prediction_path = (
                PREDICTIONS_DIR
                / instrument
                / model
                / preprocessing
                / target
                / "all_folds.pkl"
            )

            if not prediction_path.exists():
                warnings.warn(
                    f"Missing predictions: {prediction_path}",
                    UserWarning
                )
                continue

            fold_results = joblib.load(prediction_path)

            # Pool true labels across all folds
            true_labels = []

            for fold in fold_results:
                true_labels.extend(fold["true_labels"])

            # Calculate support per class
            support = (
                pd.Series(true_labels)
                .value_counts()
                .reindex(labels, fill_value=0)
            )

            # Calculate pooled confusion matrix
            conf_matrix = calculate_confusion_matrix(fold_results, target=target)

            # Diagonal contains class-wise recall
            recall = np.diag(conf_matrix)

            instrument_results[preprocessing] = {
                "support": support,
                "recall": recall
            }

        # Build table for current instrument
        for i, label in enumerate(labels):

            row = {
                "instrument": instrument,
                "substance": label,
                "support": None
            }

            for preprocessing in preprocessings:

                if preprocessing not in instrument_results:
                    row[preprocessing] = np.nan
                    continue

                data = instrument_results[preprocessing]

                row["support"] = int(data["support"].iloc[i])
                row[preprocessing] = data["recall"][i]

            results.append(row)

    return pd.DataFrame(results)


if __name__ == "__main__":
    pd.set_option("display.max_rows", None)
    pd.set_option("display.max_columns", None)
    pd.set_option("display.precision", 3)
    pd.set_option("display.width", None)
    
    target = "type_grouped"
    
    final_configs = {
        "MicroNIR": ("ExtraTrees_optimized", "svg_2_snv"),
        "NeoSpectra": ("ExtraTrees_optimized", "svg_2_snv_153_features"),
        "Scio": ("ExtraTrees_optimized", "svg_2"),
        "NIRONE": ("ExtraTrees_optimized", "svg_2")
    }
    results_dict = {}
    
    for instrument, (model, preprocessing) in final_configs.items():
    
        results = load_preprocessing_results(
            instruments=[instrument],
            model=model,
            preprocessings=[preprocessing],
            target=target
        )
    
        results_dict.update(results)
   
    recall_data = {}

    for instrument, (model, preprocessing) in final_configs.items():
        cm = results_dict[(instrument, model, preprocessing)]["confusion_matrix"]
        recall_data[instrument] = np.diag(cm)
    
    df_recall = pd.DataFrame(
        recall_data,
        index=get_target_labels(target)
    )
    
    df_recall.index.name = "Class"
    df_recall = df_recall.round(2)
    
    print(df_recall)
    

    feature_importances = {}

    for instrument, (model, preprocessing) in final_configs.items():
    
        out_dict = {
            (instrument, model): results_dict[
                (instrument, model, preprocessing)
            ]
        }
    
        feature_importances[instrument] = calculate_mean_feature_importances(
            out_dict,
            instrument,
            model
        )

    instruments = list(final_configs.keys())

    datasets = {
        instrument: build_modeling_dataset(instrument)
        for instrument in instruments
    }
    fig = plot_feature_importance_comparison(
        datasets=datasets,
        feature_importances=feature_importances,
        instruments=instruments,
        final_configs=final_configs,
        target="type_grouped",
        subtitle="Median-centered class spectra with the ten most important wavelengths",
        top_n=10
    )   
    
    fig.savefig(
        PROJECT_ROOT / "figs/spectral_classes_feature_importance.png",
        dpi=300,
        bbox_inches="tight"
    )
    
    plt.show()