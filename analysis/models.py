#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Nov  4 16:09:16 2026

@author: kathrin
"""


from nir_forensics.modeling.split import create_cv_splits, split_features_target
from nir_forensics.modeling.dataset import build_modeling_dataset
from nir_forensics.plots import plot_confusion_matrix_heatmap
from nir_forensics.paths import MODELS_DIR, PREDICTIONS_DIR
from nir_forensics.modeling.evaluation import create_model_comparison
from nir_forensics.modeling.metrics import calculate_confusion_matrix, get_target_labels


import pandas as pd
import joblib
import numpy as np



def prepare_dataset(instrument: str = None, 
                    dataset: pd.DataFrame = None,
                    apply_savgol: bool = False,
                    derivative: int = 1,
                    apply_snv: bool = False,
                    target: str = "type"):
    
    """
        Prepare a dataset for model evaluation and create cross-validation splits.
        
        Args:
            instrument (str, optional): Name of the spectrometer instrument,
                e.g. "MicroNIR", "Scio" or "NIRONE". Used to load the corresponding
                averaged spectra if no dataset is provided.
            dataset (pd.DataFrame, optional): Preloaded dataset for direct evaluation.
                If provided, instrument must be None.
            apply_savgol (bool): Whether to apply the Savitzky-Golay filter.
                Defaults to False.
            derivative (int): Derivative order for the Savitzky-Golay filter.
                0 = smoothing, 1 = first derivative, 2 = second derivative.
                Defaults to 1.
            apply_snv (bool): Whether to apply Standard Normal Variate (SNV)
                normalization before Savitzky-Golay filtering. Defaults to False.
        
        Returns:
            tuple: A tuple containing:
                - dataset (pd.DataFrame): Prepared dataset.
                - train_indices (list): Training indices for each CV fold.
                - test_indices (list): Test indices for each CV fold.
        
        Raises:
            ValueError: If both instrument and dataset are provided,
                or neither is provided.
        """
    if instrument is not None and dataset is not None:
        raise ValueError("Only one of instrument or dataset can be given.")

    
    if dataset is None and instrument is None:
        raise ValueError("Either instrument or dataset must be given.")
    
    if dataset is None:
        dataset = build_modeling_dataset(instrument=instrument, 
                                          apply_savgol=apply_savgol, 
                                          derivative=derivative,
                                          apply_snv=apply_snv)
    train_indices, test_indices = create_cv_splits(dataset, target = target)
    return dataset, train_indices, test_indices

def make_predictions(dataset,
                    train_indices,
                    test_indices,
                    model_name,
                    model_func,
                    target="type",
                    model_params=None,
                    instrument=None,
                    preprocessing="raw",
                    optimizer=None):
    """
    Generate cross-validation predictions for a given model.

    The function supports two evaluation modes:

    1. Instrument-based evaluation:
       Models and predictions are saved to disk and reused if available.
       The storage paths are separated by instrument, model, preprocessing
       and target.

    2. Direct dataset evaluation:
       If no instrument is specified, models are fitted directly and
       predictions are returned without loading or saving files.

    Optionally, hyperparameter optimization can be performed separately
    for each outer cross-validation fold using an optimizer.

    Args:
        dataset (pd.DataFrame):
            Dataset containing spectral features and the target column.

        train_indices (list):
            Training indices for each outer cross-validation fold.

        test_indices (list):
            Test indices for each outer cross-validation fold.

        model_name (str):
            Name of the model. Used for constructing storage paths.

        model_func (callable):
            Function that fits and returns a model.
            Called with train_features, train_target and model_params.

        target (str):
            Name of the target column in the dataset.
            Defaults to "type".

        model_params (dict, optional):
            Parameters passed to model_func when fitting the model.
            Defaults to an empty dictionary.

        instrument (str, optional):
            Instrument name used for loading and saving models and
            predictions. If None, the dataset is evaluated directly
            without file storage. Defaults to None.

        preprocessing (str):
            Identifier for the preprocessing variant.
            Used to separate stored models and predictions.
            Defaults to "raw".

        optimizer (callable, optional):
            Hyperparameter optimization function. It must accept
            train_features, train_target and cv as arguments and return
            an object with best_estimator_, best_params_ and best_score_.
            If None, model_func is used with model_params.
            Defaults to None.

    Returns:
        list:
            A list containing the prediction results for each fold.
            Each result is a dictionary with the following entries:
                - fold: Fold number.
                - predictions: Predicted labels.
                - true_labels: True test labels.
                - wavelengths: Feature names.
                - feature_importances: Feature importances, if available.
                - best_params: Best hyperparameters, if optimization
                  was performed.
                - best_score: Best cross-validation score, if
                  optimization was performed.

    """

    # Set up storage directories only for instrument-based evaluation
    if instrument is not None:
        model_dir = MODELS_DIR / instrument / model_name / preprocessing / target
        model_dir.mkdir(parents=True, exist_ok=True)

        predictions_dir = (
            PREDICTIONS_DIR / instrument / model_name / preprocessing / target
        )
        predictions_dir.mkdir(parents=True, exist_ok=True)

    if model_params is None:
        model_params = {}

    results = []

    for i, (train_idx, test_idx) in enumerate(
        zip(train_indices, test_indices)
    ):
        trainset = dataset.iloc[train_idx]
        testset = dataset.iloc[test_idx]

        (
            train_features,
            train_target,
            test_features,
            test_target
        ) = split_features_target(
            trainset,
            testset,
            target=target
        )

        # Define storage paths only if an instrument is specified
        if instrument is not None:
            model_path = model_dir / f"fold_{i}.joblib"
            prediction_path = predictions_dir / f"fold_{i}.pkl"
        else:
            model_path = None
            prediction_path = None

        best_params = None
        best_score = None

        # ---------------------------------------------------------
        # Without hyperparameter optimization
        # ---------------------------------------------------------
        if optimizer is None:

            # Load an existing model if available
            if model_path is not None and model_path.exists():
                model = joblib.load(model_path)

            else:
                model = model_func(
                    train_features,
                    train_target,
                    **model_params
                )

                if model_path is not None:
                    joblib.dump(model, model_path)

        # ---------------------------------------------------------
        # With hyperparameter optimization
        # ---------------------------------------------------------
        else:

            # Reuse an existing model if available
            if model_path is not None and model_path.exists():
                model = joblib.load(model_path)

                # Recover optimization results if available
                if prediction_path.exists():
                    previous_result = joblib.load(prediction_path)
                    best_params = previous_result["best_params"]
                    best_score = previous_result["best_score"]

            else:
                # Create inner CV splits using only the outer training set
                inner_train_indices, inner_test_indices = create_cv_splits(
                    trainset,
                    target=target,
                    n_splits=5,
                    shuffle=True,
                    random_state=42
                )

                search = optimizer(
                    train_features,
                    train_target,
                    cv=list(zip(inner_train_indices, inner_test_indices))
                )

                model = search.best_estimator_
                best_params = search.best_params_
                best_score = search.best_score_

                if model_path is not None:
                    joblib.dump(model, model_path)

        # ---------------------------------------------------------
        # Generate predictions
        # ---------------------------------------------------------
        predictions = model.predict(test_features)

        feature_importances = None
        if hasattr(model, "feature_importances_"):
            feature_importances = model.feature_importances_.tolist()

        wavelengths = train_features.columns.tolist()

        result = {
            "fold": i,
            "predictions": predictions,
            "true_labels": test_target,
            "wavelengths": wavelengths,
            "feature_importances": feature_importances,
            "best_params": best_params,
            "best_score": best_score
        }

        results.append(result)

        # Save predictions only for instrument-based evaluation
        if instrument is not None:
            joblib.dump(result, prediction_path)

            all_predictions_path = predictions_dir / "all_folds.pkl"
            joblib.dump(results, all_predictions_path)

    return results

def run_model_evaluation(instruments=None,
                         model_functions=None,
                         dataset=None,
                         target="type",
                         preprocessing="raw",
                         apply_savgol=False,
                         derivative=1,
                         apply_snv=False,
                         plot_confusion_matrix=False):
           
    """
        Run model evaluation for multiple instruments or a given dataset.
        
        Args:
            instruments (list, optional): Instruments to evaluate, e.g.
                ["MicroNIR", "Scio", "NIRONE"].
                Must be None if a dataset is provided.
            model_functions (dict): Models to evaluate. Each entry contains
                the model name, fitting function and model parameters.
                Example:
                    {
                        "Dummy": {
                            "func": fit_dummy_classifier,
                            "params": {}
                        },
                        "RFC_default": {
                            "func": fit_random_forest_classifier,
                            "params": {}
                        },
                        "RFC_balanced": {
                            "func": fit_random_forest_classifier,
                            "params": {"class_weight": "balanced"}
                        }
                    }
            dataset (pd.DataFrame, optional): Preloaded dataset for direct
                evaluation. If provided, instruments must be None.
            preprocessing (str): Identifier for the preprocessing variant.
                Used to separate stored models and predictions.
                Defaults to "raw".
            apply_savgol (bool): Whether to apply the Savitzky-Golay filter.
                Defaults to False.
            derivative (int): Derivative order for the Savitzky-Golay filter.
                0 = smoothing, 1 = first derivative, 2 = second derivative.
                Defaults to 1.
            apply_snv (bool): Whether to apply SNV normalization before
                Savitzky-Golay filtering. Defaults to False.
            plot_confusion_matrix (bool): if True; plot the confusion matrices as heatmap.
                                            defaults to false
        
        Returns:
            dict: Evaluation results for each instrument-model combination.
                Each entry contains metrics, predictions, confusion matrix
                and figures.
        
                Examples:
                    evaluation_results[("MicroNIR", "RFC_default")]["metrics"]
                    evaluation_results[("MicroNIR", "RFC_default")]["figures"]["confusion_matrix"]
        
        Raises:
            ValueError: If model_functions is None, or if neither or both
                instruments and dataset are provided.
        """

   
    if model_functions is None:
        raise ValueError("model_functions must be provided.")

    if instruments is not None and dataset is not None:
        raise ValueError("Only one of instruments or dataset can be given.")

    if instruments is None and dataset is None:
        raise ValueError("Either instruments or dataset must be given.")

    evaluation_results = {}

    if dataset is not None:
        instruments = [None]
        datasets = {None: prepare_dataset(dataset=dataset, target=target)}
    else:
        datasets = {
            instrument: prepare_dataset(instrument=instrument, 
                                           apply_savgol=apply_savgol,
                                           derivative=derivative,
                                           apply_snv=apply_snv,
                                           target=target)
            for instrument in instruments
        }

    for instrument in instruments:

        current_dataset, train_indices, test_indices = datasets[instrument]

        for model_name, model_config in model_functions.items():
            model_func = model_config["func"]
            model_params = model_config["params"]
            optimizer = model_config.get("optimizer")

            if instrument is not None:
                predictions_dir = PREDICTIONS_DIR / instrument / model_name / preprocessing / target
                prediction_path = predictions_dir / "all_folds.pkl"
            else:
                prediction_path = None

            if prediction_path is not None and prediction_path.exists():
                results = joblib.load(prediction_path)
            else:
                results = make_predictions(
                    current_dataset,
                    train_indices,
                    test_indices,
                    model_name,
                    model_func,
                    model_params=model_params,
                    instrument=instrument,
                    preprocessing=preprocessing,
                    optimizer=optimizer,
                    target=target
                )

            model_comparison = create_model_comparison(
                results,
                instrument,
                model_name,
                target=target
            )

            conf_matrix = calculate_confusion_matrix(results, target=target)
            fig_cm = None
            if plot_confusion_matrix:
                fig_cm = plot_confusion_matrix_heatmap(
            	    	conf_matrix,
            	    	instrument or "Test dataset",
                labels=get_target_labels(target)
            		)

                fig_cm.axes[0].set_title(
                	f"{instrument or 'Test dataset'} – {model_name}"
            	)

            evaluation_results[(instrument, model_name)] = {
			     "metrics": model_comparison,
			     "predictions": results,
			     "confusion_matrix": conf_matrix,
			     "figures": {
			         "confusion_matrix": fig_cm
			        }
			    }
			

    return evaluation_results



def calculate_mean_feature_importances(out_dict, instrument, model):
    """
      Calculate the mean feature importance across all cross-validation folds.
  
       Args:
          out_dict : dict
              Dictionary containing the model evaluation results, including
              fold-wise predictions, feature importances and wavelengths.
          instrument : str
              Name of the spectrometer instrument.
          model : str
              Name of the evaluated model.
  
      Returns:
          pd.DataFrame
              DataFrame containing the wavelengths and their corresponding
              mean feature importances across all folds. Columns are
              'wavelength' and 'importance'.
      """   
    fold_results = out_dict[(instrument, model)]["predictions"]
    feature_importances = []
    for i in range(len(fold_results)):
        feature_importances.append(fold_results[i]["feature_importances"])
    mean_importances = np.mean(feature_importances, axis=0)
    wavelengths = fold_results[0]["wavelengths"]

    df_importances = pd.DataFrame({
                        "wavelength": wavelengths,
                        "importance": mean_importances
                        })
    
    return df_importances
        

