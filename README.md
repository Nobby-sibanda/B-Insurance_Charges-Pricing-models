# Insurance Charges — EDA & Pricing Models

Beginner machine learning project to predict individual medical insurance charges using the Medical Cost Personal Dataset.

## Dataset
- **Source:** [stedy/Machine-Learning-with-R-datasets](https://github.com/stedy/Machine-Learning-with-R-datasets) (original: Kaggle)
- **Records:** 1,338 individuals
- **Features:** age, sex, bmi, children, smoker, region
- **Target:** `charges` — individual medical costs billed by health insurance ($)

## Project Structure
```
├── data/
│   └── insurance.csv          # Raw dataset
├── notebooks/
│   └── Insurance_Charges_EDA_and_ML.ipynb   # Main analysis notebook
├── models/                    # (saved models go here)
└── src/                       # (helper scripts go here)
```

## Contents of the Notebook

### Exploratory Data Analysis (EDA)
- Data overview: shape, dtypes, missing values, duplicates
- Descriptive statistics (mean, median, std, skewness, kurtosis)
- Target variable distribution (histogram, log-transform, box plot)
- Numerical feature distributions with KDE and box plots
- Categorical feature distributions (bar charts, pie charts)
- Feature vs target scatter plots coloured by smoker status
- Box plots and violin plots: categorical features vs charges
- ANOVA tests for categorical variables
- Correlation heatmap and Pearson correlation with target
- Pair plot coloured by smoker status
- Outlier detection: IQR method and Z-score method
- Interaction effect analysis: smoker × BMI, smoker × age, smoker × region
- Age-group heatmap of mean charges

### Feature Engineering
- Label encoding (sex, smoker)
- One-hot encoding (region)
- Interaction terms: `bmi × smoker`, `age × smoker`, `age²`
- Variance Inflation Factor (VIF) for multicollinearity check

### Machine Learning Models
| Model | Notes |
|---|---|
| Linear Regression | Baseline |
| Linear Regression (log target) | Handles skewed target |
| Ridge Regression | L2 regularisation |
| Lasso Regression | L1 regularisation |
| Decision Tree | Depth-limited for simplicity |
| Random Forest | 200 trees, best ensemble |
| Gradient Boosting | Best overall performance |

### Evaluation Metrics
- R² (coefficient of determination)
- MAE (Mean Absolute Error)
| RMSE (Root Mean Squared Error)
- MAPE (Mean Absolute Percentage Error)
- 5-fold cross-validation

## Key Findings

| Finding | Detail |
|---|---|
| **#1 predictor** | Smoking — smokers pay ~4× more on average |
| **Age** | Moderate positive correlation (r ≈ 0.30) |
| **BMI** | Critical when combined with smoking |
| **Best model** | Gradient Boosting — ~87% variance explained |

## Quick Start

```bash
# Clone and install dependencies
git clone https://github.com/Nobby-sibanda/B-Insurance_Charges-Pricing-models.git
cd B-Insurance_Charges-Pricing-models
pip install numpy pandas matplotlib seaborn scikit-learn scipy statsmodels jupyter

# Launch the notebook
jupyter notebook notebooks/Insurance_Charges_EDA_and_ML.ipynb
```

## Requirements
- Python 3.8+
- numpy, pandas, matplotlib, seaborn
- scikit-learn, scipy, statsmodels
- jupyter
