# LEG_MRI

Research code for **Automated Thigh Dixon MRI Phenotyping for Interpretable
Early Dysglycemia Risk Stratification**.

| Component | Contents |
| --- | --- |
| [Segmentation](segmentation/) | TransUNet-DFA for the 87 mm mid-thigh ROI, training configurations, and NIfTI inference |
| [Machine learning](machine_learning/) | Good-R005 nested cross-validation, feature selection, LR/RF/XGBoost, HbA1c benchmarking, statistical analysis, and model inference |
| [ML weights](machine_learning/weights/) | Original XGBoost QRC and Fixed two + Clinical bundles, 50 outer-fold models per strategy |

Use separate Python environments for segmentation and machine learning. Input
MRI, labels, clinical tables, participant-level predictions and split records
must be supplied locally by authorized users.

The earlier `leg-mri` CLI and its imaging and radiomics utilities are documented
in [Legacy workflow](LEGACY.md). The components above correspond to the revised
analysis.
