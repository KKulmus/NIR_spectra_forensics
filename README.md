# 1. Motivation

Portable near-infrared (NIR) spectroscopy offers a rapid, non-destructive approach for the preliminary identification of substances in forensic drug analysis. Its potential application in on-site drug checking is of particular pertinence, as measurements can provide an initial indication of a sample's composition and assist in determining whether further laboratory analysis is necessary.

The present project is founded on the research conducted by Kranenburg et al. (2022), who investigated the influence of spectral wavelength coverage on the identification of drugs of abuse using five NIR spectrometers. The study demonstrated that the spectral regions accessible to a device have a substantial influence on its ability to identify specific substances. The authors also highlighted instrument selectivity and cross-platform calibration transfer as relevant directions for further research.

Drawing upon these findings, the present project explores the application of supervised machine learning for the classification of substance groups, utilising the same publicly accessible spectral dataset.

The primary objectives are as follows:

- To develop and evaluate  machine-learning models for the classification of forensic drug samples using a substance-grouping scheme established for this project.
- To make a comparison between the classification performance of four portable NIR (near-infrared) spectrometers, which have been designed to operate across a range of different spectral ranges and resolutions.
- To investigate the influence of spectral preprocessing and model configuration on classification performance.
- To examine the extent to which models trained on portable spectrometers can be transferred to measurements obtained with the broadband ASD laboratory spectrometer.
- To establish a correlation between observed variations in classification performance and the spectral characteristics and wavelength coverage of the instruments utilised.

The project thus extends the spectral comparisons presented by Kranenburg et al. with a systematic machine-learning-based classification and evaluation approach.

# 2. Project structure

The repository separates the reusable Python implementation, scientific analysis scripts, generated figures and automated tests.

```text
NIR_spectra_forensics/
├── .github/
│   └── workflows/           # Continuous integration
├── analysis/                # Data inspection and scientific analysis
│   ├── model_analysis.py    # Model evaluation and result analysis
│   ├── models.py            # Model definitions and comparisons
│   └── ...                  # Additional analysis scripts
├── figs/                    # Figures generated during data analysis
├── src/
│   └── nir_forensics/       # Core Python package
│       ├── modeling/        # Dataset preparation, models and evaluation
│       ├── preprocessing.py # Spectral preprocessing methods
│       ├── plots.py         # Visualisation
│       └── paths.py         # Project paths
├── tests/                   # Automated tests and test fixtures
├── pyproject.toml           # Project metadata and dependencies
├── requirements.txt         # Python package requirements
└── README.md                # Project documentation
```

The `nir_forensics` package contains the reusable components for data preparation, spectral preprocessing, model development, evaluation and visualisation.

The scripts in `analysis` use these components to investigate the dataset, validate data properties and conduct the model evaluations presented in this README. Generated figures are stored in `figs`.

The `tests` directory contains automated tests for the core functionality, together with fixtures used to test data handling and modelling workflows. Continuous integration is configured through GitHub Actions.
# 3. Data

## 3.1 Publications and dataset

The project uses the publicly available dataset published by Kranenburg et al.:

**Research article:**

Kranenburg, R. F. et al. (2022). *The importance of wavelength selection in on-scene identification of drugs of abuse with portable near-infrared spectroscopy.* Forensic Chemistry, 30, 100437.

DOI: https://doi.org/10.1016/j.forc.2022.100437

**Data article:**

Kranenburg, R. F. et al. (2022). *Dataset of near-infrared spectral data of illicit-drugs and forensic casework samples analyzed by five portable spectrometers operating in different wavelength ranges.* Data in Brief, 45, 108660.

DOI: https://doi.org/10.1016/j.dib.2022.108660

**Dataset:**

DOI: https://doi.org/10.21942/uva.21252300

The dataset is licensed under CC BY. It is not included in this repository; users can obtain it from the repository using the DOI above.

**Instruments (NIR-spectrometers)**

|Instrument|Wave-length range (nm)| Raw data output (data points)| Resolution (FWHM)|
| :---- | :-----| :----- | :----- |
|ASD LabSpec 4 | 350-2500 |2151 | 10|
|NeoSpectra | 1300-2600|160|16|
|NIRone 2.0 | 1550-1950|201|15-21|
|MicroNIR|950-1650|125|12.5|
|SCiO|740-1070|331|n.a.|

**Sample-Sets**

|Symbol|Explanation|Count|
| :---- | :----- | :----- |
|C| Common drugs|17|
|D|Designer drugs|38|
|N|Cocaine-negative samples, adulterants (powdered, white)|40|
|PAM|Police Amsterdam powdered casework samples|200|
|K|Calibration set of binary cocaine mixtures|88|
|T|Tablets|72|
|P|Crushed, powdered tablets|71|

A **total of 526 samples** have been analysed, divided between five instruments or 
24 spectral data sets.

# 4. Data quality findings

## 4.1 SCiO reflectance transformation

The raw SCiO measurements are provided as reflectance spectra. To make them comparable to the absorbance spectra from the other instruments, the reflectance values are transformed using the negative natural logarithm:


$A = -\ln(R)$


Kranenburg et al. describe a similar transformation but do not specify whether the natural or base-10 logarithm was used. The natural logarithm is used here.

Subsequent SNV preprocessing is applied to normalise the spectra.

## 4.2 Investigation of the PAM000 measurement

The SCiO dataset contains an additional measurement labelled PAM000, which is not present in the other instrument datasets. This suggests that it may represent a background or reference measurement. However, the data publication does not specify its exact purpose or clarify whether and how it was used for background correction.

To investigate its spectral characteristics, PAM000 was compared with substance-level spectra, including MDMA tablet measurements and the T150 sample. The comparison included an analysis of spectral correlations with class-level centroids across the available sample sets.

PAM000 does not show a clear match to any particular substance class. However, the first-derivative spectra also show that it contains spectral variations rather than a simple linear baseline. The available comparison is therefore insufficient to establish that PAM000 is a white-reference measurement or to determine its exact chemical or instrumental origin.

Consequently, PAM000 is retained as a separate measurement in the dataset, but is not interpreted as a substance sample or assigned to a classification target. No background correction based on PAM000 is performed.


![ First-derivative spectra of PAM000 and selected MDMA and T150 measurements. The comparison is intended to assess spectral similarities and potential common features, not to establish the origin or chemical composition of PAM000.](figs/background_diagnosis.png)


### 4.3 Unidentified sample T150

The SCiO T-set contains 72 measurements, whereas the metadata file contains only 71 corresponding entries. The additional measurement, labelled T150, is not listed in the metadata and is not present in the corresponding T-spectral datasets of the other instruments (ASD, MicroNIR, NeoSpectra and NIRONE).

To investigate whether T150 might be a mislabelled measurement, its spectrum was compared with the tablet spectra recorded using the ASD spectrometer. The highest pairwise correlation was observed with T32 (r = 0.74), an MDMA sample. However, this similarity is insufficient to establish that T150 and T32 represent the same physical sample.

The variance of the SNV-normalised first-derivative spectrum places T150 fourth lowest among the 72 SCiO T-set measurements. Its spectral variation is therefore within the range observed for tablet measurements and substantially higher than that of PAM000 (Section 4.2).

**Supplementary observation:** T150 was also compared with type-level spectral centroids across the available SCiO sample sets. The highest correlation was observed for 2C-B_phenethylamine-psychedelics (r = 0.85), whereas the highest pairwise correlation with an ASD tablet spectrum was observed for T32 (MDMA, r = 0.74). These different associations do not provide a consistent basis for assigning T150 to a substance class.

T150 is therefore retained in the data records but excluded from the classification targets. Its origin and chemical identity cannot be established from the available data.

![First-derivative spectra of T150 and PAM000 after SNV normalisation. T150 exhibits spectral variation comparable to SCiO tablet measurements, whereas PAM000 shows substantially lower variance.](figs/t150_diagnosis.png)


## 4.4 Data Quality Inspection: negative absorbance values

During data quality inspection of the replicate-averaged MicroNIR spectra, negative absorbance values were identified in 28 samples across the K, N, D, PAM and C sample families (Table 1).

For absorbance calculated from reflectance measurements, negative values correspond to reflectance values greater than one. Such values are not physically expected for an ideal measurement and can arise from measurement noise and deviations in the reference measurement.

The affected values are generally small in magnitude. Most are below 0.005, with a maximum absolute value of approximately 0.0226 at 939 nm. They occur predominantly in the lower wavelength region of the MicroNIR detector (approximately 939–1140 nm), where the signal-to-noise ratio is comparatively poor. A few isolated negative values extend to wavelengths around 1336 nm, but their magnitudes are below 0.016.

These observations suggest that the negative values are attributable to measurement noise or reference fluctuations rather than meaningful spectral features.

The values were retained without modification to avoid introducing additional data manipulation. Given their small magnitude and limited spectral distribution, no substantial impact on subsequent preprocessing (SNV and Savitzky–Golay filtering) and model performance is expected.

**Note:** Replicate averaging removed all negative values that had been observed in the raw P_MicroNIR scans.
  
   
  ||    Sample Code| Absorbance range|wavelength range [nm]|
  |:---|:--------------|:-----------------|:---------------|
  | 0 |     K14|   [-0.0034288, -2.46e-05]|   [976.238, 1087.736]|
 |  1 |     K22|   [-0.0006039, -0.000213]|  [1062.959, 1087.736]|
 |  2 |     N12|      [-0.0010211, -3e-07]|   [976.238, 1137.291]|
 |  3 |     N14|  [-0.0226031, -0.0002313]|    [939.072, 1335.51]|
 |  4 |     N24|  [-0.0034334, -0.0002624]|  [1062.959, 1124.902]|
 |  5 |     N26|  [-0.0040723, -0.0002805]|  [1081.542, 1143.485]|
 |  6 |     N38|   [-0.009108, -0.0004545]|   [1007.21, 1137.291]|
 |  7 |      D1|   [-0.0050195, -3.79e-05]|   [963.849, 1112.514]|
 |  8 |     D10|  [-0.0151703, -0.0003608]|    [951.46, 1316.927]|
 |  9 |     D11|   [-0.0107948, -7.83e-05]|    [951.46, 1242.595]|
 |  10|     D19|  [-0.0025949, -0.0006923]|  [1038.181, 1100.125]|
 |  11|     D28|   [-0.0036914, -3.15e-05]|   [994.821, 1106.319]|
 |  12|     D37|  [-0.0102765, -0.0001639]|    [957.655, 1292.15]|
 |  13|      C4|  [-0.0103429, -0.0005075]|   [957.655, 1285.956]|
 |  14|      C7|  [-0.0067368, -0.0001886]|   [970.044, 1106.319]|
 |  15|    PAM1|   [-0.0038432, -0.000124]|   [976.238, 1106.319]|
 |  16|   PAM12|  [-0.0117236, -0.0003386]|    [957.655, 1292.15]|
 |  17|   PAM35|  [-0.0058371, -0.0002101]|   [982.432, 1100.125]|
 |  18|   PAM42|  [-0.0076247, -0.0001556]|   [976.238, 1100.125]|
 |  19|   PAM44|   [-0.0002471, -5.41e-05]|  [1069.153, 1081.542]|
 |  20|   PAM57|   [-0.0082419, -4.02e-05]|   [963.849, 1100.125]|
 |  21|   PAM59|    [-0.0054652, -6.9e-06]|   [982.432, 1143.485]|
 |  22|   PAM62|  [-0.0028447, -0.0007377]|  [1044.376, 1093.931]|
 |  23|   PAM67|  [-0.0086436, -0.0005071]|   [963.849, 1112.514]|
 |  24|   PAM83|   [-0.0066404, -0.000314]|   [976.238, 1100.125]|
 |  25|   PAM94|   [-0.0031154, -7.87e-05]|   [976.238, 1100.125]|
 |  26|   PAM95|  [-0.0031682, -0.0001695]|   [976.238, 1093.931]|
 |  27|  PAM107|   [-0.014651, -0.0001453]|    [951.46, 1310.733]|
 
 **Table 1** Negative absorbance values identified in the replicate-averaged MicroNIR spectra. The table lists the sample codes, minimum and maximum negative absorbance values, and the corresponding wavelength ranges.
 
## 4.5 NeoSpectra: Wavelength Grid Consistency

During data quality inspection, the NeoSpectra modelling dataset contained 312 spectral columns instead of the expected 160, along with 65,208 missing spectral values.

Investigation revealed that the raw files use nominally identical wavelength grids whose floating-point representations differ slightly. The maximum observed deviation between corresponding wavelength values was approximately $4.1 \times 10^{-12}$ nm.

When spectra from different sample sets were combined, these minor numerical differences caused nominally identical wavelengths to be treated as separate columns. Consequently, the resulting dataset contained duplicate wavelength positions and missing values.

**Correction:** Wavelength column labels are rounded to eight decimal places when the raw data are loaded. The averaged spectral cache was rebuilt after incrementing the preprocessing version.

**Validation:** After rebuilding the cache, the NeoSpectra modelling dataset contained 429 samples and exactly 160 spectral columns, with no missing spectral values.

This correction standardizes the numerical representation of wavelength labels. It does not involve resampling or otherwise modifying the spectral measurements.
   
# 5. Model Development and Evaluation

## 5.1 Target variable: `type_grouped`

The original dataset contains individual substance names (e.g. cocaine, MDMA, heroin brown, 2C-B), resulting in highly fragmented class labels with very few samples per class. Many individual classes contain five or fewer samples, making reliable class-wise evaluation difficult.

To obtain a more manageable classification problem, a hierarchical grouping scheme was introduced in `metadata.xlsx`. The original `type` labels were manually curated and mapped to seven broader target classes in the new `type_grouped` column:

| Target class | Sample count | Rationale |
| :--- | ---: | :--- |
| cocaine | 208 | Controlled substance |
| MDMA | 95 | Controlled substance |
| unknown | 82 | Other substances and samples without controlled substances |
| amphetamine_type | 55 | Related stimulants |
| 2C-B_phenethylamine-psychedelics | 34 | Psychedelic phenethylamines |
| cathinone | 30 | New psychoactive substances |
| ketamine | 22 | Dissociative |
| **Total** | **526** | |

The sample counts refer to the combined dataset. The number of available measurements varies between instruments; for example, the MicroNIR dataset contains 429 valid samples.

The `type` field and the derived `type_grouped` labels are manually curated for this project and are not part of the original Kranenburg et al. dataset. The grouping reduces the number of sparsely populated classes and provides a more suitable basis for comparing classification performance across instruments.

The `unknown` class combines samples labelled as `other` and `no controlled substance`. It is treated as a separate target class rather than being excluded from the classification task.

### 5.1.1 Spectral validation of the target variable

Before proceeding with machine-learning classification, the manually curated target variable was examined for spectral consistency.

For this purpose, the averaged ASD laboratory spectra were grouped by their assigned substance classes. Each spectrum was SNV-normalized, and individual spectra were compared with the corresponding class median.

The comparison reveals recurring spectral patterns within several of the assigned classes. Individual spectra nevertheless show deviations from their respective class medians. These differences may reflect variations in sample composition, including different concentrations of active substances, adulterants, or cutting agents.

**Conclusion:** The spectral comparison provides an initial assessment of the plausibility of the manually defined target classes. It supports their use as working labels for the subsequent classification experiments, while not establishing that all samples within a class have identical spectral characteristics.

The ASD laboratory spectrometer was chosen for this initial assessment because of its broad wavelength coverage (350–2500 nm).



## 5.2 Class distribution

![Sample Distribution by Substance Class (Metadata)](figs/sample_distribution.png)

The class distribution is imbalanced, with cocaine representing the largest class in the combined metadata (208 of 526 samples, 39.5%).

**Implication:** Accuracy alone is insufficient to evaluate classification performance on this dataset. A majority-class classifier would already achieve 39.5% accuracy on the combined metadata without using any spectral information. However, the majority class and its relative frequency vary between instruments, so the corresponding baseline accuracy also differs.

Therefore, classification performance is evaluated using **macro-F1** and **weighted-F1** scores. Macro-F1 gives equal weight to each class, whereas weighted-F1 accounts for the number of samples in each class.

| Target class | ASD | MicroNIR | NeoSpectra | Scio | NIRONE | Metadata |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| cocaine | 144 | 148 | 148 | 141 | 68 | 208 |
| MDMA | 86 | 88 | 88 | 94 | 88 | 95 |
| unknown | 65 | 75 | 75 | 69 | 68 | 82 |
| amphetamine_type | 36 | 44 | 44 | 51 | 43 | 55 |
| 2C-B_phenethylamine-psychedelics | 33 | 34 | 34 | 32 | 34 | 34 |
| cathinone | 15 | 29 | 29 | 13 | 29 | 30 |
| ketamine | 10 | 11 | 11 | 17 | 11 | 22 |
| **Total** | **389** | **429** | **429** | **417** | **341** | **526** |

**Table 4: Available samples by target class and instrument.** The instrument datasets were averaged and joined to `metadata.xlsx` using the `code` column. The `unknown` class combines samples originally labelled as `no controlled substance` and `other`.

The SCiO dataset contains two measurements without corresponding metadata entries (PAM000 and T150; see Sections 4.2 and 4.3). These measurements are excluded from the classification dataset.

The NIRONE dataset does not contain measurements from the K calibration set, as described in the original data publication. This accounts for its lower number of cocaine samples. None of the instrument datasets contains measurements for all samples listed in `metadata.xlsx`.

## 5.3 Training Data Selection

MicroNIR was selected as the initial instrument for model development. The following selection criteria were applied:

| Decision | Rationale |
| :--- | :--- |
| **Instrument: MicroNIR** | Provides a useful starting point for model development and subsequent cross-instrument evaluation. |
| **Data level: Averaged files** | The `_Avg_.xlsx` files contain one spectrum per sample, with replicate measurements already averaged. This avoids treating individual replicates as independent samples and prevents replicate-level leakage between training and test sets. |
| **Set K included** | The calibration mixture set contains samples with varying cocaine concentrations (10–100%). Including these samples adds compositional variation and allows the model to be evaluated under different degrees of adulteration. |
| **Sets T and P included** | Tablet (T) and powdered-tablet (P) measurements are both retained. Measurements associated with the same source sample are assigned to the same group to prevent related samples from being split between training and test sets. |
| **Target variable: `type_grouped`** | The seven-class target variable defined in Section 5.1 is used for model training and evaluation. |

### Why MicroNIR?

MicroNIR was chosen for initial model development for several reasons:

- Its wavelength range (approximately 908–1676 nm in the processed dataset) is broader than that of SCiO and covers spectral regions that are not accessible to the shorter-wavelength instrument.
- Its wavelength coverage lies between those of SCiO and the longer-wavelength instruments NeoSpectra and NIRONE, making it a useful starting point for investigating cross-instrument transfer.
- Its 125 spectral measurement points provide a manageable feature space for model development.
- Starting with a portable instrument allows the subsequent evaluation on ASD measurements to investigate cross-instrument transfer rather than relying exclusively on the broadband laboratory instrument.

**Final dataset size:** The MicroNIR modelling dataset contains 429 averaged spectra. All 429 samples have valid metadata entries and can be assigned to one of the seven `type_grouped` target classes. No samples had to be excluded during this selection step.

PAM000 and T150 are SCiO-specific measurements and are therefore not present in the MicroNIR dataset. Their treatment is discussed separately in Sections 4.2 and 4.3.

### Grouping for model evaluation

To reduce the risk of data leakage, samples originating from the same source ID are assigned to the same group where the relationship can be established from the available identifiers. In particular, corresponding T/P measurements are kept together and are never split between training and test folds.

The grouping follows the sample relationships described by Kranenburg et al. (2022). Samples sharing a source code are treated as originating from the same physical sample or batch. Since explicit batch identifiers are not provided, the grouping relies on the sample identifiers and the relationships documented in the original dataset.

## 5.4 Train-Test Split Strategy

**Constraint:** Samples with a shared physical origin must remain in the same split to prevent data leakage.

**Examples:**
- Replicate measurements of the same sample are averaged before modelling.
- Tablets and their corresponding crushed samples (e.g. T2 and P2) are assigned to the same group.
- Samples sharing the same source code are kept together.

**Group assignment:**

The `group` column is created during dataset preparation. For T/P samples, the group identifier is based on the sample number, so corresponding tablet and powdered-tablet measurements share a group (e.g. T2 and P2 → E2). Other samples are grouped by their normalized sample code.

**Implementation:** Cross-validation uses scikit-learn's `StratifiedGroupKFold` with five folds, shuffling enabled and `random_state=42` for reproducibility.

This strategy combines two requirements:
- **Group separation:** Samples belonging to the same group are never distributed across training and test folds.
- **Stratification:** The distribution of the target variable `type_grouped` is taken into account when assigning groups to folds.

Since stratification is constrained by group membership and the number of available groups per class, identical class proportions across all folds cannot be guaranteed.

**Validation of test-fold class distributions:**

The normalized class distributions of the individual test folds are compared with the distribution of the complete dataset. The heatmap (Fig. 4) shows the deviation in percentage points for each class and fold. Values close to zero indicate that a fold closely reflects the overall class distribution.

![Deviation of normalized class distributions in the five test folds from the overall dataset distribution (percentage points). Lower deviations indicate better preservation of the original class proportions by StratifiedGroupKFold.](figs/heatmap_testset_class_deviation.png)

**SMOTE:** Synthetic oversampling techniques such as SMOTE are not used in the current baseline. Their suitability for spectroscopic data would require separate evaluation. Class imbalance is initially addressed through appropriate evaluation metrics rather than synthetic samples.


### 5.5 Metrics and Baselines

| Metric | Rationale |
| :--- | :--- |
| **Balanced Accuracy** | Arithmetic mean of per-class recall. Each class contributes equally, regardless of its sample count. |
| **Macro-F1** | Unweighted mean of the class-wise F1 scores. Gives equal importance to all classes and penalizes poor performance on minority classes. |
| **Weighted-F1** | Mean of the class-wise F1 scores weighted by the number of samples in each class. Reflects overall performance while accounting for class imbalance. |
| **Per-Class Confusion Matrix** | Diagnostic tool to identify systematic misclassifications and class-specific weaknesses (e.g. cathinone vs. amphetamine_type). |

**Majority Baseline Prediction:** Always predicting the majority class (cocaine) yields a balanced accuracy of approximately **14.3 %** for the seven-class classification task. This corresponds to perfect recall for cocaine (100 %) and zero recall for the remaining six classes:

$$
\text{Balanced Accuracy} = \frac{1 + 0 \cdot 6}{7} = 14.3\%
$$


This provides a simple reference point for evaluating whether a model identifies information beyond the majority class. The exact baseline accuracy depends on the class distribution of the respective instrument dataset.

### 5.6 Implementation Workflow

The modelling workflow is organized into the following stages.

**Stage 1: Data preparation**

1. Load the averaged spectral data for the selected instrument.
2. Load the sample metadata and join it to the spectral data by sample code.
3. Validate the join and check the expected number of samples.
4. Assign sample groups to keep related samples together.
5. Inspect the target-class distribution and check spectral features for missing or unexpected values.

**Stage 2: Train-test split**

1. Generate five cross-validation folds using `StratifiedGroupKFold`.
2. Keep all samples belonging to the same group within a single fold to prevent data leakage.
3. Preserve class distributions across folds as far as the group constraints allow.
4. Compare the class distributions of each test fold with the overall dataset distribution.

**Stage 3: Baseline evaluation**

1. Separate the target variable (`type_grouped`) from the spectral features.
2. Establish a baseline using a simple classifier.
3. Evaluate the baseline using Balanced Accuracy, Macro-F1 and Weighted-F1.
4. Inspect per-class results and confusion matrices.

**Stage 4: Model development and optimization**

1. Train candidate classifiers using the established cross-validation procedure.
2. Evaluate different spectral preprocessing methods and model configurations.
3. Optimize selected model hyperparameters and compare the results with the initial baseline.
4. Assess overall and class-specific performance across the five folds.
5. Record model configurations, evaluation metrics and relevant limitations.

**Stage 5: Cross-instrument evaluation**

1. Select the best-performing model configurations for each portable instrument.
2. Prepare the ASD spectra by interpolating them onto the respective instrument wavelength grids.
3. Apply the corresponding preprocessing and evaluate the saved fold models on the ASD measurements.
4. Compare performance across instruments using overall and class-specific metrics.
5. Investigate potential relationships between wavelength coverage, spectral characteristics and classification performance.

**Implementation status:** The data preparation pipeline, grouped cross-validation, baseline evaluation, model training and hyperparameter optimization have been implemented. Selected models have also been evaluated on the ASD laboratory spectra to investigate cross-instrument transfer.

The baseline provides a reference for interpreting model performance; it does not by itself establish that the spectral data contain sufficient information for reliable substance classification.

# 6. Model Evaluation

The classification models are evaluated separately for each portable NIR spectrometer: NIRONE, MicroNIR, NeoSpectra and SCiO.

To prevent data leakage, model evaluation uses **StratifiedGroupKFold** cross-validation with five folds (`n_splits=5`, `shuffle=True`, `random_state=42`). Samples belonging to the same group are kept together within either the training or test partition. The same folds are used for all model configurations within each instrument to ensure a consistent basis for comparison.

The evaluation considers the following metrics and diagnostic tools:

- **Balanced Accuracy:** Mean recall across all target classes, giving equal weight to each class.
- **Macro-F1:** Unweighted mean of the class-wise F1 scores.
- **Weighted-F1:** Mean of the class-wise F1 scores weighted by class support.
- **Class-wise Recall and Precision:** Used to identify classes that are systematically missed or incorrectly assigned.
- **Confusion Matrices:** Used to investigate characteristic misclassifications between substance classes.
- **Actual versus Predicted Class Distributions:** Used to identify systematic prediction biases, such as a tendency to assign samples to a particular class.

## 6.1 Dummy Classifier

A Dummy classifier serves as a baseline for evaluating the classification models. It predicts classes without using spectral information and therefore provides a reference for assessing whether the trained models learn meaningful patterns from the spectra.

For the MicroNIR dataset, the Dummy classifier uses the class prior (`strategy="prior"`), assigning predictions according to the observed class frequencies. Consequently, cocaine, the most frequent class, receives the highest prediction probability.

| Model | Balanced Accuracy (mean ± std) | Macro-F1 (mean ± std) | Weighted-F1 (mean ± std) |
|---|---:|---:|---:|
| Dummy (MicroNIR) | 0.143 ± 0.000 | 0.073 ± 0.009 | 0.179 ± 0.054 |

The low Macro-F1 reflects the Dummy classifier's inability to distinguish between the different substance classes. Its Weighted-F1 is higher because the score accounts for class frequencies and is therefore more strongly influenced by the majority class.

## 6.2 Initial Model Comparison

Six model configurations were compared to identify suitable classifiers for the seven-class classification task:

- **Dummy:** `DummyClassifier` using the `prior` strategy as a baseline.
- **ExtraTrees:** Extra Trees classifier with default parameters.
- **ExtraTrees_optimized:** Extra Trees classifier with hyperparameters optimized using cross-validation.
- **RFC_default:** Random Forest classifier with default parameters.
- **RFC_balanced:** Random Forest classifier using balanced class weights.
- **SVM_RBF:** Support Vector Machine with an RBF kernel.

The models were evaluated separately for all four portable spectrometers and their respective preprocessing configurations. The comparison used the same five-fold `StratifiedGroupKFold` splits for all model configurations within each instrument.

#### Comparison of model performance

The following table summarizes the best-performing configuration for each instrument based on Macro-F1. All values represent the mean across the five cross-validation folds.

| Instrument | Model | Preprocessing | Balanced Accuracy | Macro-F1 | Weighted-F1 |
| :--- | :--- | :--- | ---: | ---: | ---: |
| MicroNIR | ExtraTrees_optimized | svg_2_snv | 0.850 ± 0.057 | 0.846 ± 0.057 | 0.883 ± 0.051 |
| NIRONE | ExtraTrees | svg_2_snv | 0.838 ± 0.066 | 0.836 ± 0.055 | 0.882 ± 0.024 |
| NeoSpectra | ExtraTrees | svg_2_snv_153_features | 0.874 ± 0.051 | 0.870 ± 0.045 | 0.912 ± 0.017 |
| SCiO | RFC_default | svg_2_snv | 0.799 ± 0.064 | 0.802 ± 0.057 | 0.856 ± 0.041 |

#### Observations

**ExtraTrees and Random Forest** generally achieved the strongest results. The SVM with an RBF kernel performed less consistently and was clearly outperformed by the tree-based models, particularly for MicroNIR and SCiO.

Hyperparameter optimization improved the ExtraTrees results most clearly for MicroNIR. With `svg_2_snv`, the optimized model achieved a Macro-F1 of 0.846, compared with 0.816 for the default ExtraTrees configuration. For the other instruments, optimization did not consistently improve performance. In particular, the default ExtraTrees model performed slightly better for NeoSpectra and NIRONE under their respective best preprocessing configurations.

Applying SNV generally improved or maintained classification performance, although the effect varied between instruments and models. The comparison therefore does not indicate that one preprocessing configuration is universally optimal.

The Dummy classifier provides a reference for performance without spectral information. Its Balanced Accuracy was 0.143 for all instruments, corresponding to the expected level for a seven-class classification task without class-discriminative information. Its Macro-F1 and Weighted-F1 scores were also substantially below those of the trained classifiers.

#### Model selection

Based on the initial comparison, ExtraTrees was selected as the most promising model family for further development. Hyperparameter optimization was retained as a separate evaluation step to determine whether it provides a measurable benefit over the default configuration.

The optimized ExtraTrees model was subsequently used for the detailed model evaluation and cross-instrument investigation described in the following sections.

#### Physical and Chemical Interpretation

The observed classification performance can be discussed in the context of the physical and chemical properties of the samples. However, the aggregate model comparison does not establish the underlying causes of individual classification errors. The following considerations therefore provide possible explanations that require further investigation.

**Amphetamine-type substances:**  
Amphetamine-type substances comprise samples with potentially substantial differences in composition and active-substance content. Cutting agents and other additives can contribute significantly to the measured spectra. Consequently, the spectral response may reflect not only the active substance but also the composition of the mixture. This variation could reduce the spectral consistency within the class and make discrimination from other substance groups, particularly cocaine, more difficult.

**Cathinones:**  
Cathinones form a chemically diverse group, and the number of available samples is comparatively small. Both chemical heterogeneity and limited sample size may contribute to less stable classification performance. Similarities between the spectra of individual cathinone samples and other substance groups could further complicate their classification.

**SCiO wavelength range:**  
The SCiO spectrometer covers only approximately 740–1070 nm. This restricts the spectral information available to the classifier compared with the other instruments. The comparison of instrument wavelength ranges and ASD spectra suggests that relevant spectral features occur beyond the SCiO measurement range, particularly at longer wavelengths. The limited wavelength coverage is therefore a plausible factor contributing to differences in classification performance. However, wavelength coverage alone cannot explain all differences between instruments, as spectral resolution, detector characteristics and measurement conditions also differ.

**MDMA:**  
MDMA is represented by a comparatively large number of samples in the dataset. Its spectral characteristics may also be influenced by the active-substance content and the composition of the tablets. The literature identifies a characteristic MDMA-related feature around 2020 nm, which is accessible to NeoSpectra but outside the measurement ranges of SCiO, MicroNIR and NIRONE as used in this study. This provides a possible explanation for differences in MDMA recognition between instruments, although the contribution of this individual spectral region needs to be assessed in conjunction with the model feature importance.

**Cocaine:**  
Cocaine is the largest target class in the combined dataset. Its comparatively high sample count provides the models with more examples during training than are available for several other classes. This may contribute to its classification performance. At the same time, a large class representation can increase the tendency of a classifier to assign ambiguous samples to cocaine. Class-wise recall and confusion matrices are therefore needed to distinguish reliable recognition from systematic overprediction.

**Ketamine:**  
Ketamine has the smallest sample count in several instrument datasets. Performance estimates for this class are consequently more sensitive to individual samples and the composition of the cross-validation folds. Differences in wavelength coverage and spectral characteristics may also affect its recognition across instruments. The relatively small sample size should be considered when interpreting class-wise performance.

**Unknown:**  
The `unknown` target class combines the original categories `other` and `no_controlled_substance`. These categories do not represent a chemically coherent substance group. Instead, they contain samples with different compositions that do not belong to one of the defined controlled-substance classes. Their spectral variability is therefore expected to be high, which makes the class intrinsically difficult to characterize.

An additional consideration is that the target taxonomy combines different classification levels: individual substances such as cocaine, MDMA and ketamine; chemical families such as amphetamine-type substances and cathinones; and the heterogeneous residual category `unknown`. Similar classification performance across all classes should therefore not be expected.

##### Interim Conclusion

The initial model comparison shows that all trained classifiers substantially outperform the Dummy baseline. Tree-based models, particularly ExtraTrees and Random Forest, achieve the strongest overall results, while the SVM with an RBF kernel generally performs less well.

Hyperparameter optimization provides a measurable improvement for ExtraTrees in some configurations, most notably for MicroNIR with SNV preprocessing. However, it does not consistently improve performance across all instruments. The default ExtraTrees model remains competitive and achieves the highest Macro-F1 for both NIRONE and NeoSpectra in the configurations compared.

Based on these results, ExtraTrees was selected for further investigation. The optimized configuration was retained for subsequent evaluation, with particular attention to class-wise performance, prediction distributions and confusion matrices. These analyses are necessary to determine whether the aggregate performance metrics also reflect reliable recognition

## 6.3 Final Model Configuration

Based on the initial model comparison, the optimized ExtraTrees classifier was selected for the subsequent evaluation. A separate preprocessing configuration was retained for each instrument, reflecting the differences in their spectral characteristics and the results of the model comparison.

| Instrument | Selected model | Preprocessing | Balanced Accuracy | Macro-F1 | Weighted-F1 |
| :--- | :--- | :--- | ---: | ---: | ---: |
| MicroNIR | ExtraTrees_optimized | svg_2_snv | 0.850 ± 0.057 | 0.846 ± 0.057 | 0.883 ± 0.051 |
| NeoSpectra | ExtraTrees_optimized | svg_2_snv_153_features | 0.872 ± 0.051 | 0.868 ± 0.049 | 0.914 ± 0.025 |
| SCiO | ExtraTrees_optimized | svg_2 | 0.797 ± 0.047 | 0.773 ± 0.053 | 0.864 ± 0.064 |
| NIRONE | ExtraTrees_optimized | svg_2 | 0.842 ± 0.071 | 0.836 ± 0.065 | 0.879 ± 0.022 |

![Comparison of baseline and optimized ExtraTrees models across the four portable NIR instruments](figs/model_comparison.png)

### Confusion Matrices

The confusion matrices of the four selected models provide a class-wise overview of their classification performance. The matrices are row-normalized, so each entry represents the proportion of samples of a given true class assigned to each predicted class. The diagonal entries therefore correspond to the recall of each class.

![Confusion matrices of the final models](figs/confusion_matrices.png)

### Class-wise Recall Across Instruments

To facilitate a direct comparison between instruments, the class-wise recall values are summarized in the following table. They correspond to the diagonal entries of the normalized confusion matrices.

| Class | MicroNIR | NeoSpectra | SCiO | NIRONE |
|:---|---:|---:|---:|---:|
| 2C-B_phenethylamine-psychedelics | 1.00 | 1.00 | 0.78 | 0.91 |
| MDMA | 0.95 | 0.98 | 0.90 | 0.95 |
| amphetamine_type | 0.82 | 0.82 | 0.69 | 0.65 |
| cathinone | 0.72 | 0.79 | 0.46 | 0.76 |
| cocaine | 0.93 | 0.96 | 0.96 | 0.93 |
| ketamine | 0.91 | 1.00 | 0.94 | 1.00 |
| unknown | 0.75 | 0.80 | 0.83 | 0.90 |

The results reveal differences in class-wise performance across instruments. Cathinone shows the lowest recall for SCiO (0.46), while amphetamine-type substances are comparatively difficult to classify across all four instruments. In contrast, cocaine and ketamine achieve consistently high recall values.

### Spectral Classes and Feature Importance

The following figure combines the median-centered raw spectra of all substance classes with the feature importance distributions of the selected models.

The grey shaded areas represent the mean feature importance across the cross-validation folds. Red dashed lines indicate the ten most important wavelengths for each instrument. This visualization provides a comparison between the spectral characteristics of the substance classes and the wavelength regions used by the classification models.

![Spectral Classes and Feature Importance](figs/spectral_classes_feature_importance.png)

The selected configurations were used for the subsequent class-wise evaluation and cross-instrument investigation. The same five-fold group-aware cross-validation strategy was retained throughout to ensure that related samples were not distributed across training and test partitions.

The following analyses focus on class-wise recall and precision, confusion matrices and prediction distributions to provide a more detailed assessment of the selected models beyond the aggregate performance metrics.
# 7. Cross-Instrument Evaluation Using ASD

## 7.1 Objective

After selecting the final ExtraTrees configurations, an additional evaluation was performed using spectra measured with the broadband ASD laboratory spectrometer.

The objective was to investigate how well models trained on the four portable NIR spectrometers transfer to spectra obtained with a different instrument. This provides an indication of how strongly classification performance depends on the spectral characteristics and wavelength coverage of the training instrument.

The ASD spectrometer covers a broader wavelength range (approximately 350–2500 nm) than the portable instruments. Its measurements therefore provide a common spectral basis for investigating the effects of different wavelength ranges on classification performance.

**Important distinction:** The ASD measurements originate from the same published dataset and include physical samples that were also measured with the portable instruments. Consequently, this evaluation represents an exploratory cross-instrument transfer assessment rather than independent external validation on previously unseen physical samples.

## 7.2 ASD Data Preparation

The ASD dataset contains 389 spectra with 2151 spectral features covering approximately 350–2500 nm.

To make the ASD measurements compatible with the models trained on the portable instruments, the following preparation steps were applied:

1. **Target assignment:** The seven-class target variable `type_grouped` was assigned using the same class definitions as in the training datasets.
2. **Wavelength interpolation:** Each ASD spectrum was interpolated onto the wavelength grid of the corresponding portable spectrometer.
3. **Spectral preprocessing:** The preprocessing pipeline selected for each instrument was applied to the interpolated ASD spectra.
4. **Model application:** The five saved fold models of each selected ExtraTrees configuration were applied independently to the prepared ASD data.

The preprocessing configurations used for the transfer evaluation were:

| Instrument | Model | Preprocessing |
| :--- | :--- | :--- |
| MicroNIR | ExtraTrees_optimized | svg_2_snv |
| NeoSpectra | ExtraTrees_optimized | svg_2_snv_153_features |
| SCiO | ExtraTrees_optimized | svg_2 |
| NIRONE | ExtraTrees_optimized | svg_2 |

The models were not retrained on the ASD measurements. Only the spectral features were used as model input; the `type_grouped` labels were retained separately as reference labels for performance evaluation.

Each of the five fold models was evaluated on the same set of 389 ASD spectra. This allows the consistency of the predictions across the cross-validation models to be assessed.

**Evaluation limitation:** The ASD evaluation includes measurements of physical samples that may also have been represented in the training data of the individual fold models. Consequently, this assessment does not constitute a sample-independent transfer evaluation. The results demonstrate how well the trained models classify corresponding ASD measurements within the shared dataset, but may overestimate performance on previously unseen physical samples.

## 7.3 Overall Classification Performance

The following table summarizes the mean classification performance across the five saved fold models for each instrument.

| Instrument | Accuracy | Balanced Accuracy |
| :--- | ---: | ---: |
| NeoSpectra | 0.966 | 0.950 |
| MicroNIR | 0.900 | 0.867 |
| NIRONE | 0.755 | 0.755 |
| SCiO | 0.162 | 0.138 |

The results show substantial differences in cross-instrument transfer performance.

**NeoSpectra** achieves the highest performance, with a mean accuracy of 96.6% and a balanced accuracy of 95.0%. The results are consistently high across all five fold models.

**MicroNIR** also achieves strong performance, with a mean accuracy of 90.0% and a balanced accuracy of 86.7%. Although slightly below NeoSpectra, the results indicate that the model retains considerable classification capability when applied to ASD spectra.

**NIRONE** achieves moderate performance, with both accuracy and balanced accuracy of approximately 75.5%. The overall result conceals differences in recognition performance between individual substance classes.

**SCiO** performs substantially worse than the other instruments. Its mean accuracy is only 16.2%, with a balanced accuracy of 13.8%. This indicates that the model does not reliably transfer to the ASD measurements when using the SCiO wavelength range.

## 7.4 Class-wise Performance and Error Patterns

The overall metrics do not fully describe the differences between instruments. Class-wise recall and the confusion matrices reveal distinct prediction patterns.

The row-normalized confusion matrices below show the distribution of predicted classes for each true substance class across the five ASD evaluations.

![Row-normalized confusion matrices for the four portable-instrument models evaluated on ASD spectra](figs/asd_cross_instrument_confusion_matrices.png)

**NeoSpectra:**  
NeoSpectra achieves consistently high recall across all seven target classes. Recall is particularly strong for 2C-B, MDMA, cocaine and ketamine. Even the less frequently represented classes, such as cathinones, are recognized with relatively high recall. This indicates that the selected wavelength range and preprocessing configuration retain substantial class-discriminative information in the ASD measurements.

**MicroNIR:**  
MicroNIR also achieves relatively strong class-wise performance. MDMA, ketamine and cocaine are recognized particularly well. Amphetamine-type substances and 2C-B show somewhat greater variation, while cathinones have lower recall. Nevertheless, the model retains useful discrimination across most classes.

**NIRONE:**  
NIRONE shows more variable class-wise performance. MDMA is recognized reliably, whereas cocaine and 2C-B exhibit lower recall. The results for ketamine vary considerably between fold models, which is particularly relevant given the small number of available ketamine samples. The overall performance therefore masks substantial differences between individual classes.

**SCiO:**  
The SCiO model shows a pronounced collapse in recognition of the known substance classes. Recall for all six known classes is zero across the five fold models, while most ASD samples are assigned to `unknown`. The high recall for `unknown` therefore does not indicate successful classification of the full target taxonomy. Instead, it reflects a strong tendency to reject samples into the residual class.

This behaviour is consistent with the very low balanced accuracy and demonstrates that the SCiO-trained model does not transfer reliably to the ASD measurements.

## 7.5 Influence of Wavelength Coverage

The substantial differences between instruments suggest that wavelength coverage is an important factor in cross-instrument transfer.

The figure shows the median-centered MDMA spectra measured with the ASD spectrometer and the four portable NIR instruments. The shaded regions indicate the wavelength ranges covered by the individual instruments. The example illustrates both the differences in spectral coverage and the extent to which the measured wavelength ranges overlap.

![Median spectra of MDMA and instrument wavelength ranges](figs/median_spectra_and_wavelength_ranges.png)

The spectra were median-centered individually to reduce differences in absolute signal levels and facilitate a comparison of their spectral shapes. Consequently, the figure illustrates spectral patterns and wavelength coverage rather than absolute signal intensity differences between instruments.

SCiO covers only approximately 740–1070 nm and therefore lacks access to the longer-wavelength regions available to the other instruments. In particular, it does not cover the spectral region around 2020 nm, which has been identified in the literature as relevant for MDMA identification.

MicroNIR covers approximately 908–1676 nm in the processed dataset. It therefore includes spectral regions beyond the SCiO range, but does not capture the longer-wavelength region around 2020 nm.

NIRONE starts at approximately 1550 nm and covers part of the longer-wavelength region, but does not include the shorter-wavelength features accessible to MicroNIR.

NeoSpectra covers approximately 1299–2494 nm in the processed dataset. Its wavelength range includes the region around 2020 nm and provides access to a substantial part of the longer-wavelength spectral information.

These differences are consistent with the observed cross-instrument performance. In particular, the strong performance of NeoSpectra and the poor transfer performance of SCiO are consistent with the hypothesis that access to suitable wavelength regions is important for substance classification.

However, wavelength coverage alone cannot explain the observed differences. Spectral resolution, detector characteristics, measurement geometry, signal quality and preprocessing may also contribute. The results should therefore be interpreted as an instrument-level comparison rather than proof of a single causal mechanism.

## 7.6 Interim Conclusion

The cross-instrument evaluation reveals substantial differences in the ability of models trained on portable NIR spectrometers to classify ASD measurements.

NeoSpectra achieves the strongest and most consistent performance, followed by MicroNIR. NIRONE shows moderate transfer performance, while SCiO fails to recognize the known substance classes in the ASD evaluation.

The results suggest that the spectral wavelength range available to an instrument has a substantial influence on the transferability of the trained models. In particular, the strong NeoSpectra results are consistent with the availability of longer-wavelength spectral information, including the region around 2020 nm.

Nevertheless, these findings should be interpreted in the context of the shared physical samples in the underlying dataset. The evaluation demonstrates differences in cross-instrument model transfer, but does not establish generalization to independent samples or new forensic casework.

# 8. Discussion and Conclusion

## 8.1 Main Findings

This project investigated the application of supervised machine learning to near-infrared (NIR) spectra for the classification of forensic drug samples into seven substance groups. Four portable spectrometers were evaluated using different spectral preprocessing configurations and model architectures.

The initial model comparison identified ExtraTrees and Random Forest as the strongest model families. ExtraTrees was selected for the subsequent evaluation because it achieved consistently competitive results across the instruments. Hyperparameter optimization improved performance for some configurations, most notably MicroNIR, but did not provide a universal improvement.

The cross-instrument evaluation using ASD measurements revealed substantial differences between the four portable spectrometers:

- **NeoSpectra** achieved the strongest transfer performance, with a mean accuracy of 96.6% and a balanced accuracy of 95.0%.
- **MicroNIR** also performed well, achieving 90.0% accuracy and 86.7% balanced accuracy.
- **NIRONE** showed moderate performance, with both metrics at approximately 75.5%.
- **SCiO** failed to recognize the six known substance classes in the ASD evaluation and predominantly assigned samples to the `unknown` class.

The results indicate that classification performance depends not only on the model architecture but also strongly on the spectral information accessible to the individual instruments.

## 8.2 Influence of Spectral Characteristics

The comparison of the instrument wavelength ranges suggests that access to suitable spectral regions is an important factor in substance classification.

NeoSpectra provides access to the longest wavelength range among the portable instruments considered here and achieved the strongest cross-instrument results. Its wavelength range includes the region around 2020 nm, which has been identified in previous research as relevant for MDMA identification.

MicroNIR covers a shorter wavelength range but still includes spectral information beyond the SCiO range. Its comparatively strong performance suggests that useful class-discriminative information is already available in the intermediate wavelength region.

NIRONE covers a different spectral region, starting at approximately 1550 nm. Its moderate performance indicates that access to longer wavelengths alone does not guarantee equally reliable classification across all substance groups.

SCiO has the narrowest wavelength range and showed the poorest transfer performance. Its inability to access longer-wavelength spectral features may contribute to this result.

These observations are consistent with the findings of Kranenburg et al. (2022), who highlighted the importance of wavelength selection for on-scene identification of drugs of abuse using portable NIR spectrometers.

However, the comparison does not isolate wavelength coverage as the only influencing factor. Differences in spectral resolution, detector characteristics, measurement conditions and preprocessing may also contribute to the observed performance differences.

## 8.3 Limitations

Several limitations should be considered when interpreting the results.

**Dataset composition:**  
The study uses a single publicly available dataset. Although it contains measurements from multiple instruments and sample types, the number of samples is limited and the class distribution is imbalanced. Some substance groups, particularly ketamine and cathinones, are represented by relatively few samples.

**Target classification:**  
The seven-class target variable combines individual substances, chemical families and a heterogeneous residual category (`unknown`). These classes differ in their chemical coherence and expected spectral variability. Consequently, classification performance is not directly comparable across all classes.

**Cross-validation:**  
StratifiedGroupKFold was used to prevent related samples from being distributed across training and test folds. Grouping relies on the sample identifiers and relationships documented in the original dataset. Since explicit batch identifiers are not available, some uncertainty regarding the physical relationships between samples remains.

**Cross-instrument evaluation:**  
The ASD measurements originate from the same published dataset as the portable-instrument measurements. Some physical samples were measured using multiple instruments. Therefore, the ASD evaluation is not independent external validation and does not demonstrate generalization to entirely new samples or forensic casework.

**Spectral preprocessing and transfer:**  
Interpolation onto the wavelength grids of the portable instruments enables the application of their trained models to ASD spectra. However, interpolation does not eliminate differences in spectral resolution, detector response or measurement geometry. No dedicated calibration-transfer procedure was applied.

**Unknown class:**  
The `unknown` class combines samples originally labelled as `other` and `no_controlled_substance`. It is therefore not a comprehensive representation of all possible substances outside the defined target classes. In particular, successful classification of this class cannot be interpreted as proof that previously unseen or potentially dangerous substances will always be identified as unknown.

## 8.4 Outlook

The results provide several starting points for further investigation:

- **Independent validation:** Evaluate the selected models using independently collected samples that were not part of the original dataset.
- **Calibration transfer:** Investigate methods for reducing instrument-dependent differences, including spectral standardization and calibration-transfer approaches.
- **Feature interpretation:** Examine the most important wavelength regions identified by the ExtraTrees models and relate them to known NIR absorption features.
- **Target refinement:** Investigate whether a more chemically consistent classification scheme can improve the interpretability and reliability of class-wise predictions.
- **Unknown-substance detection:** Develop and validate a dedicated strategy for identifying samples that cannot be assigned reliably to any of the known substance classes.

## 8.5 Conclusion

This project demonstrates that machine-learning models can extract useful classification information from portable NIR spectra and that their performance depends strongly on the spectral characteristics of the measurement instrument.

Among the four instruments investigated, NeoSpectra achieved the strongest classification and cross-instrument transfer performance, followed by MicroNIR. NIRONE showed moderate performance, whereas SCiO exhibited substantial limitations in the evaluated transfer scenario.

The findings emphasize the importance of wavelength selection and instrument characteristics when developing machine-learning-based approaches for rapid forensic drug screening. At the same time, the limitations of the available dataset and the non-independent nature of the ASD evaluation underline the need for further validation before such models can be considered for operational use.

# 9. Installation and usage

### Installation

Clone the repository and install the project in editable mode:

```bash
git clone https://github.com/KKulmus/NIR_spectra_forensics.git
cd NIR_spectra_forensics

python -m venv .venv
source .venv/bin/activate

pip install -e .
```

The project requires Python 3.12 or later.

### Data preparation

The raw spectral data are not included in this repository and must be obtained separately.

Place the raw Excel files in:

```text
dataset/datafiles_raw/
```

The project generates replicate-averaged spectra from these files and stores them as Parquet files in:

```text
dataset/datafiles_avg/
```

To build the averaged datasets, run:

```bash
python -m nir_forensics.dataCache
```

**Important:** If the data archive already contains a `datafiles_avg` folder with precomputed averages, rename or remove that folder before running the data preparation step. The averaged spectra used in this project are generated locally from the raw Excel files.

### Model training and evaluation

Model training and evaluation are handled by `run_model_evaluation()` in `analysis/models.py`. The function supports different instruments, preprocessing configurations, classification models and optional hyperparameter optimization.

The analysis scripts can be run from the repository root:

```bash
python analysis/investigate_data_structure.py
python analysis/model_analysis.py
```

`investigate_data_structure.py` examines the structure of the datasets, while `model_analysis.py` performs post-hoc analyses of previously generated predictions and models.

Cross-instrument evaluation is implemented in:

```bash
python -m nir_forensics.modeling.transfer
```

Model files, predictions and evaluation results are stored locally in the `results/` directory. Existing models and predictions are reused when available.

To train and evaluate the selected ExtraTrees configuration for all four portable instruments, run:

```bash
python analysis/run_model_training.py
```

The script processes MicroNIR, NeoSpectra, SCiO and NIRONE sequentially using the instrument-specific preprocessing configurations listed above. Existing models and prediction files are reused where available.
### Tests

The test suite can be executed from the repository root using:

```bash
python -m unittest discover -s tests -v
```
