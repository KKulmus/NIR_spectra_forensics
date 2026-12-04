#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Dec  4 14:54:04 2026

@author: kathrin

"""
"""
Run model training and evaluation for all portable NIR instruments.

Existing models and prediction files are reused by run_model_evaluation()
where available.
"""

import sys

from nir_forensics.paths import PROJECT_ROOT
sys.path.insert(0, str(PROJECT_ROOT))
from analysis.models import run_model_evaluation
from nir_forensics.modeling.ml_models import (
    fit_extra_trees_classifier,
    optimize_extra_trees
)


model_functions = {
    "ExtraTrees_optimized": {
        "func": fit_extra_trees_classifier,
        "params": {},
        "optimizer": optimize_extra_trees,
    }
}


instrument_configs = {
    "MicroNIR": "svg_2_snv",
    "NeoSpectra": "svg_2_snv_153_features",
    "Scio": "svg_2",
    "NIRONE": "svg_2",
}


def main():

    for instrument, preprocessing in instrument_configs.items():

        print(f"\nTraining {instrument} – {preprocessing}")

        run_model_evaluation(
            instruments=[instrument],
            model_functions=model_functions,
            target="type_grouped",
            preprocessing=preprocessing,
        )


if __name__ == "__main__":
    main()
