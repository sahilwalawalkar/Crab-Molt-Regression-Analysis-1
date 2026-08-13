#!/usr/bin/env python
# coding: utf-8

# # Crab Molting Statistical Analysis
# 
# ## MTH 522 – Advanced Mathematical Statistics
# 
# ### Project Overview
# 
# This project investigates the statistical relationship between crab shell sizes before and after molting. The analysis uses the Crab Molting dataset to examine whether post-molt and pre-molt crab sizes exhibit a strong linear relationship and whether linear regression provides an appropriate model for prediction.
# 
# The project also investigates whether the relationship differs between crabs observed in laboratory and field environments.
# 
# ### Objectives
# 
# - Explore the distributions of pre-molt and post-molt crab sizes.
# - Calculate descriptive statistics, skewness, and kurtosis.
# - Evaluate normality using Q-Q plots and statistical tests.
# - Analyze the relationship between pre-molt and post-molt sizes.
# - Build and evaluate linear regression models.
# - Examine regression residuals and model assumptions.
# - Test for heteroskedasticity using Breusch-Pagan and White tests.
# - Compare separate regression models for Lab and Field crabs.
# - Evaluate predictive performance using 5-fold cross-validation.
# 
# ### Technologies Used
# 
# - Python
# - Pandas
# - NumPy
# - SciPy
# - Matplotlib
# - Seaborn
# - Scikit-learn
# - Statsmodels
# - Jupyter Notebook

# In[1]:


# Import libraries
import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
import scipy.stats as stats
import sklearn
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_score
from sklearn.metrics import r2_score
from statsmodels.graphics.gofplots import qqplot
from tabulate import tabulate


# In[6]:


DATA_FILE = Path(__file__).resolve().parent / "Crab.csv"
data = pd.read_csv(DATA_FILE)

data.head()


# In[7]:


print(data.columns)


# In[8]:


data.columns = data.columns.str.strip()
data.head()


# In[9]:


print(data.columns)


# ## 1. Descriptive Statistics
# 
# This section summarizes the central tendency, variability, skewness, and kurtosis of the pre-molt and post-molt crab size measurements.

# In[10]:


# Descriptive Statistics for Pre-Molt and Post-Molt Data

descriptive_stats = pd.DataFrame(
    data[['Post-molt', 'Pre-molt']].count(),
    columns=['count']
)

descriptive_stats['min'] = data[['Post-molt', 'Pre-molt']].min()
descriptive_stats['max'] = data[['Post-molt', 'Pre-molt']].max()
descriptive_stats['mean'] = data[['Post-molt', 'Pre-molt']].mean()
descriptive_stats['median'] = data[['Post-molt', 'Pre-molt']].median()
descriptive_stats['std'] = data[['Post-molt', 'Pre-molt']].std()

# Add skewness and kurtosis
descriptive_stats['skewness'] = data[['Post-molt', 'Pre-molt']].skew()
descriptive_stats['kurtosis'] = data[['Post-molt', 'Pre-molt']].kurtosis()

print("Descriptive Statistics:")
print(descriptive_stats)


# ## 2. Distribution and Normality Analysis
# 
# Q-Q plots and statistical normality tests are used to examine whether the pre-molt and post-molt crab size distributions follow a normal distribution.

# In[11]:


# Q-Q plots for Post-molt and Pre-molt data

for column in ['Post-molt', 'Pre-molt']:
    qqplot(data[column], line='s')
    plt.title(f'Q-Q Plot for {column}')
    plt.show()


# In[12]:


# Anderson-Darling Normality Test

anderson_post = stats.anderson(data['Post-molt'], dist='norm')
anderson_pre = stats.anderson(data['Pre-molt'], dist='norm')

results = {
    "Variable": ["Post-molt", "Pre-molt"],
    "Statistic": [
        round(anderson_post.statistic, 3),
        round(anderson_pre.statistic, 3)
    ],
    "5% Critical Value": [
        round(anderson_post.critical_values[2], 3),
        round(anderson_pre.critical_values[2], 3)
    ]
}

results_df = pd.DataFrame(results)

print("Anderson-Darling Test Results:")
print(results_df)


# In[13]:


# Kolmogorov-Smirnov Normality Test

post_standardized = (
    data['Post-molt'] - data['Post-molt'].mean()
) / data['Post-molt'].std(ddof=1)

pre_standardized = (
    data['Pre-molt'] - data['Pre-molt'].mean()
) / data['Pre-molt'].std(ddof=1)

ks_post = stats.kstest(post_standardized, 'norm')
ks_pre = stats.kstest(pre_standardized, 'norm')

results_ks = {
    "Variable": ["Post-molt", "Pre-molt"],
    "Statistic": [
        round(ks_post.statistic, 3),
        round(ks_pre.statistic, 3)
    ],
    "P-value": [
        ks_post.pvalue,
        ks_pre.pvalue
    ]
}

results_ks_df = pd.DataFrame(results_ks)

print("Kolmogorov-Smirnov Test Results:")
print(results_ks_df)


# In[14]:


# Cramér-von Mises Normality Test

cvm_post = stats.cramervonmises(
    post_standardized,
    'norm'
)

cvm_pre = stats.cramervonmises(
    pre_standardized,
    'norm'
)

results_cvm = {
    "Variable": ["Post-molt", "Pre-molt"],
    "Statistic": [
        round(cvm_post.statistic, 4),
        round(cvm_pre.statistic, 4)
    ],
    "P-value": [
        cvm_post.pvalue,
        cvm_pre.pvalue
    ]
}

results_cvm_df = pd.DataFrame(results_cvm)

print("Cramér-von Mises Test Results:")
print(results_cvm_df)


# In[15]:


# Shapiro-Wilk Normality Test

shapiro_post = stats.shapiro(data['Post-molt'])
shapiro_pre = stats.shapiro(data['Pre-molt'])

results_shapiro = {
    "Variable": ["Post-molt", "Pre-molt"],
    "Statistic": [
        round(shapiro_post.statistic, 4),
        round(shapiro_pre.statistic, 4)
    ],
    "P-value": [
        shapiro_post.pvalue,
        shapiro_pre.pvalue
    ]
}

results_shapiro_df = pd.DataFrame(results_shapiro)

print("Shapiro-Wilk Test Results:")
print(results_shapiro_df)


# ## 3. Exploratory Data Analysis
# 
# The distributions of crab sizes are visualized using density plots, while the relationship between pre-molt and post-molt sizes is examined using a scatter plot.

# In[16]:


# Smooth Histogram of Post-molt and Pre-molt

plt.figure(figsize=(10, 6))

sns.histplot(
    data['Post-molt'],
    kde=True,
    stat='density',
    label='Post-molt',
    alpha=0.5
)

sns.histplot(
    data['Pre-molt'],
    kde=True,
    stat='density',
    label='Pre-molt',
    alpha=0.5
)

plt.xlabel('Crab Size')
plt.ylabel('Density')
plt.title('Smooth Histogram of Post-molt and Pre-molt Crab Data')
plt.legend()

plt.show()


# In[17]:


# Scatter Plot of Pre-molt vs Post-molt

plt.figure(figsize=(10, 6))

plt.scatter(
    data['Post-molt'],
    data['Pre-molt'],
    alpha=0.7
)

plt.xlabel('Post-molt Size')
plt.ylabel('Pre-molt Size')
plt.title('Scatter Plot of Pre-molt vs Post-molt Crab Size')
plt.grid(True)

plt.show()


# ## 4. Linear Regression Analysis
# 
# A linear regression model is used to investigate the relationship between pre-molt and post-molt crab sizes and evaluate the strength of the linear association.

# In[18]:


# Linear Regression: Predict Pre-molt size using Post-molt size

X = data[['Post-molt']]
y = data['Pre-molt']

# Create and fit the model
model = LinearRegression()
model.fit(X, y)

# Generate predictions
y_pred = model.predict(X)

# Calculate R-squared
r2 = r2_score(y, y_pred)

print("Intercept:", model.intercept_)
print("Coefficient:", model.coef_[0])
print("R-squared:", r2)


# In[19]:


# Scatter Plot with Linear Regression Line

plt.figure(figsize=(10, 6))

plt.scatter(
    data['Post-molt'],
    data['Pre-molt'],
    alpha=0.7,
    label='Observed Data'
)

plt.plot(
    data['Post-molt'],
    y_pred,
    linewidth=2,
    label='Regression Line'
)

plt.xlabel('Post-molt Size')
plt.ylabel('Pre-molt Size')
plt.title('Linear Regression: Post-molt vs Pre-molt')
plt.legend()
plt.grid(True)

plt.show()


# In[20]:


# Calculate residuals

residuals = y - y_pred

print("First 10 residuals:")
print(residuals.head(10))


# In[21]:


# Residual Q-Q Plot

sm.qqplot(residuals, line='s')

plt.title('Q-Q Plot of Regression Residuals')
plt.xlabel('Theoretical Quantiles')
plt.ylabel('Sample Quantiles')

plt.show()


# In[22]:


# Residuals vs Fitted Values

plt.figure(figsize=(10, 6))

plt.scatter(y_pred, residuals, alpha=0.7)

# Horizontal reference line at zero
plt.axhline(y=0, linestyle='--')

plt.xlabel('Fitted Values')
plt.ylabel('Residuals')
plt.title('Residuals vs Fitted Values')

plt.grid(True)
plt.show()


# In[23]:


# Normality Tests for Regression Residuals

# Standardize residuals for KS and Cramer-von Mises tests
standardized_residuals = (
    (residuals - residuals.mean()) / residuals.std()
)

# Kolmogorov-Smirnov Test
ks_res = stats.kstest(standardized_residuals, 'norm')

# Anderson-Darling Test
ad_res = stats.anderson(residuals, dist='norm')

# Cramer-von Mises Test
cvm_res = stats.cramervonmises(
    standardized_residuals,
    'norm'
)

# Shapiro-Wilk Test
shapiro_res = stats.shapiro(residuals)

print("Residual Normality Test Results")
print("--------------------------------")
print(f"KS Test Statistic: {ks_res.statistic:.4f}")
print(f"KS Test P-value: {ks_res.pvalue:.6f}")

print(f"\nAnderson-Darling Statistic: {ad_res.statistic:.4f}")
print(f"AD 5% Critical Value: {ad_res.critical_values[2]:.4f}")

print(f"\nCramer-von Mises Statistic: {cvm_res.statistic:.4f}")
print(f"Cramer-von Mises P-value: {cvm_res.pvalue:.6f}")

print(f"\nShapiro-Wilk Statistic: {shapiro_res.statistic:.4f}")
print(f"Shapiro-Wilk P-value: {shapiro_res.pvalue:.6f}")


# In[24]:


# Residual Skewness and Kurtosis

print("Residual Skewness:", stats.skew(residuals))
print("Residual Kurtosis:", stats.kurtosis(residuals))


# In[26]:


from statsmodels.stats.diagnostic import het_breuschpagan, het_white


# In[27]:


# Breusch-Pagan Test

X_sm = sm.add_constant(data['Post-molt'])

bp_test = het_breuschpagan(residuals, X_sm)

bp_results = {
    'LM Statistic': bp_test[0],
    'LM P-value': bp_test[1],
    'F Statistic': bp_test[2],
    'F P-value': bp_test[3]
}

print("Breusch-Pagan Test Results:")
for key, value in bp_results.items():
    print(f"{key}: {value:.6f}")


# In[28]:


# White Test

white_test = het_white(residuals, X_sm)

white_results = {
    'LM Statistic': white_test[0],
    'LM P-value': white_test[1],
    'F Statistic': white_test[2],
    'F P-value': white_test[3]
}

print("White Test Results:")
for key, value in white_results.items():
    print(f"{key}: {value:.6f}")


# In[29]:


# Check unique Location values

print(data['Location'].unique())
print(data['Location'].value_counts())


# In[30]:


# Split data into Field and Lab groups

field_data = data[data['Location'] == 'Field'].copy()
lab_data = data[data['Location'] == 'Lab'].copy()

print("Field Crab Observations:", len(field_data))
print("Lab Crab Observations:", len(lab_data))


# In[31]:


field_data.head()


# In[32]:


lab_data.head()


# In[33]:


# Function to fit a linear regression model using statsmodels

def fit_crab_model(dataset, label):
    # Predictor: Pre-molt
    X = dataset['Pre-molt']

    # Response: Post-molt
    y = dataset['Post-molt']

    # Add intercept
    X = sm.add_constant(X)

    # Fit Ordinary Least Squares regression
    model = sm.OLS(y, X).fit()

    print(f"\n{label} Crab Model Summary:")
    print(model.summary())

    print(f"\n{label} R-squared: {model.rsquared:.4f}")

    return model


# In[34]:


# Fit Field and Lab models

field_model = fit_crab_model(field_data, 'Field')
lab_model = fit_crab_model(lab_data, 'Lab')


# In[35]:


# Residual Plot - Field Crab Model

field_residuals = field_model.resid
field_fitted = field_model.fittedvalues

plt.figure(figsize=(10, 6))

sns.residplot(
    x=field_fitted,
    y=field_residuals,
    lowess=True
)

plt.axhline(0, linestyle='--')
plt.xlabel('Fitted Values')
plt.ylabel('Residuals')
plt.title('Residual Plot - Field Crab Model')
plt.grid(True)

plt.show()


# In[36]:


# Residual Plot - Lab Crab Model

lab_residuals = lab_model.resid
lab_fitted = lab_model.fittedvalues

plt.figure(figsize=(10, 6))

sns.residplot(
    x=lab_fitted,
    y=lab_residuals,
    lowess=True
)

plt.axhline(0, linestyle='--')
plt.xlabel('Fitted Values')
plt.ylabel('Residuals')
plt.title('Residual Plot - Lab Crab Model')
plt.grid(True)

plt.show()


# ## 6. Lab vs Field Crab Analysis
# 
# Separate regression models are constructed for laboratory and field crabs to determine whether environmental setting influences the relationship between pre-molt and post-molt size.

# In[37]:


# Residual Diagnostic Tests for Field and Lab Models

from statsmodels.stats.diagnostic import het_breuschpagan, het_white

def residual_diagnostics(model, label):
    
    residuals = model.resid
    X = model.model.exog

    print(f"\n===== {label} Crab Model Diagnostics =====")

    # Skewness and Kurtosis
    print(f"Skewness: {stats.skew(residuals):.4f}")
    print(f"Kurtosis: {stats.kurtosis(residuals):.4f}")

    # Shapiro-Wilk Test
    shapiro = stats.shapiro(residuals)
    print(f"Shapiro-Wilk p-value: {shapiro.pvalue:.6f}")

    # Breusch-Pagan Test
    bp_test = het_breuschpagan(residuals, X)
    print(f"Breusch-Pagan p-value: {bp_test[1]:.6f}")

    # White Test
    white_test = het_white(residuals, X)
    print(f"White Test p-value: {white_test[1]:.6f}")


# In[38]:


# Field Model Diagnostics
residual_diagnostics(field_model, "Field")

# Lab Model Diagnostics
residual_diagnostics(lab_model, "Lab")


# ## 7. Model Validation
# 
# Five-fold cross-validation is used to evaluate the predictive performance and generalizability of the Lab and Field regression models using R-squared and Mean Squared Error (MSE).

# In[39]:


from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error, r2_score

def cross_validate_model(dataset, label):

    X = dataset['Pre-molt'].values.reshape(-1, 1)
    y = dataset['Post-molt'].values

    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    r_squared_values = []
    mse_values = []

    for train_index, test_index in kf.split(X):

        X_train, X_test = X[train_index], X[test_index]
        y_train, y_test = y[train_index], y[test_index]

        model = LinearRegression()
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)

        r_squared = r2_score(y_test, y_pred)
        mse = mean_squared_error(y_test, y_pred)

        r_squared_values.append(r_squared)
        mse_values.append(mse)

    print(f"\n{label} Model - 5 Fold Cross Validation")
    print(
        f"Average R-squared: "
        f"{np.mean(r_squared_values):.4f} +/- "
        f"{np.std(r_squared_values):.4f}"
    )
    print(
        f"Average MSE: "
        f"{np.mean(mse_values):.4f} +/- "
        f"{np.std(mse_values):.4f}"
    )


# In[40]:


cross_validate_model(field_data, "Field")
cross_validate_model(lab_data, "Lab")


# In[41]:


# Compare Field and Lab Regression Models

plt.figure(figsize=(10, 6))

# Field data
plt.scatter(
    field_data['Pre-molt'],
    field_data['Post-molt'],
    alpha=0.6,
    label='Field'
)

# Lab data
plt.scatter(
    lab_data['Pre-molt'],
    lab_data['Post-molt'],
    alpha=0.6,
    label='Lab'
)

# Field regression line
field_x = np.linspace(
    field_data['Pre-molt'].min(),
    field_data['Pre-molt'].max(),
    100
)

field_y = (
    field_model.params['const']
    + field_model.params['Pre-molt'] * field_x
)

plt.plot(
    field_x,
    field_y,
    linewidth=2,
    label='Field Regression'
)

# Lab regression line
lab_x = np.linspace(
    lab_data['Pre-molt'].min(),
    lab_data['Pre-molt'].max(),
    100
)

lab_y = (
    lab_model.params['const']
    + lab_model.params['Pre-molt'] * lab_x
)

plt.plot(
    lab_x,
    lab_y,
    linewidth=2,
    label='Lab Regression'
)

plt.xlabel('Pre-molt Size')
plt.ylabel('Post-molt Size')
plt.title('Comparison of Lab and Field Crab Regression Models')

plt.legend()
plt.grid(True)
plt.show()


# ## 8. Results and Conclusion
# 
# The analysis demonstrates a strong linear relationship between pre-molt and post-molt crab sizes, indicating that crab size before molting is strongly associated with size after molting.
# 
# ### Key Findings
# 
# - Pre-molt and post-molt crab sizes exhibit a strong positive linear relationship.
# - Linear regression provides a strong overall fit for the crab molting data.
# - The Field crab regression model achieved an R-squared value of approximately **0.933**, explaining about **93.3%** of the variability in post-molt size.
# - The Lab crab regression model achieved an R-squared value of approximately **0.981**, explaining about **98.1%** of the variability in post-molt size.
# - The Lab model therefore demonstrated a stronger linear fit than the Field model.
# - Residual diagnostic tests showed differences between the two groups. In this reproducible analysis, the Field model did not show significant evidence of heteroskedasticity, while the Lab model showed significant departures from the regression assumptions.
# - Five-fold cross-validation was used to evaluate the predictive performance and generalizability of both models.
# 
# ### Conclusion
# 
# Crab size before molting is a strong predictor of size after molting. Although both Lab and Field regression models demonstrate high explanatory power, the Lab model achieves the higher R-squared value. Diagnostic testing also highlights the importance of examining regression assumptions rather than relying solely on model fit.
# 
# Overall, the analysis demonstrates how descriptive statistics, statistical hypothesis testing, regression modeling, residual diagnostics, and cross-validation can be combined to evaluate relationships within biological data.

# In[ ]:


