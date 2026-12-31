# Applied Classical Machine Learning Benchmarks Suite

A curated collection of leakage-free tabular **Regression**, **Classification**, **Unsupervised Clustering**, and **Mathematical Optimization** studies built with `scikit-learn`, `statsmodels`, and `pandas`.

## Included Projects & Verified Metrics

### 1. Housing Price Regularized Regression (`01_housing_price_regression/`)
- **Scope**: 10-experiment controlled benchmark across `545` residential properties (`13` attributes) with strict train-only `Pipeline` fitting.
- **Highlights**: Compares OLS, `Ridge` ($\alpha=6.26$), `Lasso` ($\alpha=505.11$), and `ElasticNet` across `StandardScaler`, `RobustScaler`, `MinMaxScaler`, and `PowerTransformer`; reduces residual skewness from `0.836` to **`-0.041`** via log-target transformation and prunes Degree-2 polynomial features from `104` down to `52` informative terms via tuned `Lasso`.

### 2. MAGIC Gamma Telescope Particle Classification (`02_magic_gamma_classification/`)
- **Scope**: Binary classification of high-energy Cherenkov gamma-ray signals vs. hadronic background showers (`19,020` events) using stratified splits and 5-Fold `GridSearchCV`.
- **Highlights**: Tuned distance-weighted Manhattan `KNN` (`k=21`) achieves **`0.9111` 5-Fold CV ROC-AUC**, outperforming tuned `L2` `Logistic Regression` (`0.8693` ROC-AUC, `84%` holdout accuracy). Includes full technical PDF report.

### 3. Mall Customers Unsupervised Segmentation (`03_mall_customers_clustering/`)
- **Scope**: Unsupervised behavioral segmentation using `K-Means++` (`n_init=20`), Within-Cluster Sum of Squares (Elbow Method), and **Silhouette Score** validation.
- **Highlights**: Isolates **`K = 5`** actionable retail segments across annual income and spending score dimensions.

### 4. Supporting Technical Reports (`reports/`)
- `Feature_Transformation_Skewness_Report.pdf`: Comparative mathematical study of Log, Square-Root, Box-Cox, and Yeo-Johnson transformations.
- `Deep_Learning_Optimizers_Report.pdf`: Analytical comparison of Batch GD, SGD, Momentum, AdaGrad, RMSProp, and Adam.
