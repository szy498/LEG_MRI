# Machine learning

The primary analysis uses five outer folds repeated ten times and five inner
folds repeated twice. The scripts regenerate the splits from local inputs and
the seeds in `run.template.json`. Within each fitting partition they apply
training-only feature screening and nomination, then select candidates and
hyperparameters by inner validation. Clinical variables are age, sex and BMI.
The seven primary input strategies combine quantitative MRI (Q), radiomics
(R), and clinical variables (C). Radiomic OOB nominations use a reference
random forest. XGBoost selects a panel from the candidate rules using its own
inner validation scores.

## Predict for new feature rows

Use Python 3.10 and install the dependencies in a dedicated environment.

```bash
python -m pip install -r machine_learning/requirements.txt
python machine_learning/predict.py --input /path/to/features.csv --output /path/to/probabilities.csv
```

`weights/manifest.json` lists the feature columns and settings for each
original AUC-optimized XGBoost bundle. Supply those columns with the same
units and encoding as the training inputs. The prediction script applies each
bundle's saved preprocessing and averages its positive-class probabilities
across the 50 fits for each strategy. The output columns are
`QRC_probability` and `Fixed_two_C_probability`. Study out-of-fold estimates
use ten eligible held-out predictions per participant. Fixed two + Clinical
uses the IMAT-to-muscle ratio, SMFF P25, age, sex and BMI.

## Refit with authorized local inputs

Copy this directory to a separate working directory and copy
`run.template.json` to `run.json` there. Place the five input workbooks in
`00_input/`. Each uses `Sheet1` and a shared `Patient_ID`.

| Workbook | Contents |
| --- | --- |
| `clinic.xlsx` | `Diabetes_Status` (0/1), `Age`, `Sex`, `BMI`, `HbAlc` |
| `direc_quan.xlsx` | Quantitative MRI feature columns in `program/protocol.py` |
| `shape_features.xlsx` | Shape radiomics |
| `firstorder_features.xlsx` | First-order radiomics |
| `glcm_features.xlsx` | GLCM radiomics |

```bash
python /path/to/run/program/pipeline.py resume /path/to/run
```

The pipeline writes split records, fitted models, predictions and statistics
to the working directory. Set `LEG_MRI_EXCLUDED_PARTICIPANT` locally only
when running the prespecified individual-exclusion analysis. After the core
pipeline, `hba1c_benchmark/Code/fit_benchmark.py` fits the benchmarking
models and `analyze_benchmark.py` computes the paired comparisons. The
XGBoost supplement and fixed-two sensitivity scripts use the corresponding
core outputs from the same run.

Use `hba1c_benchmark/Code/compare_mri_to_hba1c.py` for the three
MRI-only versus modeled HbA1c comparisons. Pass the local study run as
`--run`, its curated `03_Source_Data_and_Audit` directory as `--curated`,
and a separate working directory as `--output`. Pass `--benchmark-records`
if the benchmarking tables are stored separately. The fixed-two summary
accepts the archived six-comparison family through `--paired-family`.
