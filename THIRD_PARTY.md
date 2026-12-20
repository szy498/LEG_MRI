# Third-party software

This repository depends on the following implementations:

- [nnU-Net](https://github.com/MIC-DKFZ/nnUNet), Apache-2.0;
  [dynamic-network-architectures](https://github.com/MIC-DKFZ/dynamic-network-architectures), Apache-2.0;
  [PyTorch](https://github.com/pytorch/pytorch), BSD-style license.
- [PyRadiomics](https://github.com/AIM-Harvard/PyRadiomics), BSD-3-Clause;
  [SimpleITK](https://github.com/SimpleITK/SimpleITK), Apache-2.0;
  [pydicom](https://github.com/pydicom/pydicom), MIT.
- [scikit-learn](https://scikit-learn.org/), BSD-3-Clause; [statsmodels](https://www.statsmodels.org/stable/mixed_linear.html), BSD-3-Clause.
- [XGBoost](https://github.com/dmlc/xgboost), Apache-2.0; [SHAP](https://github.com/shap/shap), MIT.
- NumPy, SciPy, pandas, matplotlib and their transitive dependencies
  retain their respective upstream licenses.

The segmentation module retains the [3D TransUNet](https://github.com/Beckschen/3D-TransUNet)
source used by its architecture. Its Apache-2.0 license is included in
[`segmentation/vendor/3D-TransUNet-main`](segmentation/vendor/3D-TransUNet-main/LICENSE).
