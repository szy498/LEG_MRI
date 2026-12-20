# LEG_MRI

Research code for **Automated Thigh Dixon MRI Phenotyping for Interpretable
Early Dysglycemia Risk Stratification**.

| Component | Contents |
| --- | --- |
| [Segmentation](segmentation/) | TransUNet-DFA for the 87 mm mid-thigh ROI, training configurations, and NIfTI inference |
| [Prediction and evaluation](machine_learning/) | Nested cross-validation, feature selection, logistic regression, random forest, XGBoost, and HbA1c comparisons |
| [XGBoost weights](machine_learning/weights/) | 50 fits each for quantitative MRI + radiomics + clinical variables (QRC) and Fixed two + Clinical |

Use separate Python environments for segmentation and machine learning. Input
MRI, labels, clinical tables, participant-level predictions and split records
must be supplied locally by authorized users.

The segmentation inference command uses a compatible checkpoint supplied
locally. The XGBoost release includes the fitted models and their preprocessing.
Earlier imaging and feature-extraction utilities are documented in
[Legacy workflow](LEGACY.md).
