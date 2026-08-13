# Crab Molt Regression Analysis

This project investigates the relationship between Dungeness crab shell sizes before and after molting. It combines exploratory statistics, normality tests, linear regression, residual diagnostics, heteroskedasticity tests, separate Lab and Field models, and five-fold cross-validation.

This is a separate modeling project from the paired crab-growth analysis. Its emphasis is prediction, regression assumptions, and differences between laboratory and field observations.

## Key findings

- The dataset contains 472 complete observations: 361 Lab crabs and 111 Field crabs.
- Pre-molt and post-molt shell sizes have a strong positive linear relationship.
- The Field regression model explains approximately 93.3% of the variation in post-molt size.
- The Lab regression model explains approximately 98.1% of the variation in post-molt size.
- Five-fold cross-validation indicates strong predictive performance for both groups.
- The Lab model has the stronger linear fit, while residual diagnostics show that model assumptions should be evaluated alongside R-squared.
- Multiple tests indicate that the raw pre-molt and post-molt measurements depart from normality.

The results describe the crabs represented in this dataset. Variables such as age, sex, genetics, nutrition, and environmental conditions are not available and therefore cannot be evaluated as possible explanations.

## Methods

- Descriptive statistics, skewness, and kurtosis
- Q-Q plots
- Anderson-Darling, Kolmogorov-Smirnov, Cramer-von Mises, and Shapiro-Wilk tests
- Distribution plots and scatter plots
- Ordinary least-squares linear regression
- Residual normality diagnostics
- Breusch-Pagan and White heteroskedasticity tests
- Separate Lab and Field regression models
- Five-fold cross-validation using R-squared and mean squared error

## Repository contents

| File | Description |
| --- | --- |
| `Crab Molt MTH 2.py` | Python analysis, regression models, and visualizations |
| `Crab.csv` | Pre-molt and post-molt sizes with Lab/Field location labels |
| `MTH522_Project_2.pdf` | Full project report |
| `requirements.txt` | Python dependencies |

## Getting started

### Prerequisites

- Python 3.10 or newer
- `pip`

### Installation

```bash
git clone https://github.com/sahilwalawalkar/Crab-Molt-Regression-Analysis.git
cd Crab-Molt-Regression-Analysis
python -m pip install -r requirements.txt
```

### Run the analysis

```bash
python "Crab Molt MTH 2.py"
```

The script loads `Crab.csv` from the repository directory, prints statistical and model results, and displays the generated plots.

## Dataset fields

- `Pre-molt`: shell size before molting
- `Post-molt`: shell size after molting
- `Location`: observation setting (`Lab` or `Field`)

## Reproducibility

Five-fold cross-validation uses shuffled folds with a fixed random seed (`42`), making the reported validation splits reproducible.

## Data source

The accompanying report references the [MTH 522 course project page](https://mth522.wordpress.com/about/04-course-structure/project-1/) as the dataset source.

## Limitations

High R-squared values do not by themselves establish that every regression assumption is satisfied or that the relationship is causal. Residual behavior and omitted biological or environmental factors should be considered when interpreting predictions.

## Contributors

- Sneha Rangole
- Sahil Walawalkar
- Sakshi Chavan
- Nikhilesh Narkhede

## Report

See [`MTH522_Project_2.pdf`](MTH522_Project_2.pdf) for the complete written report, methodology, results, plots, and contribution details.
