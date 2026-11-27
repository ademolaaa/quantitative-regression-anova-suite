# Quantitative Regression, ANOVA & Reliability Suite (APA 7th)

Reproducible Python analytics suite designed for survey datasets, econometric models, and Q1 journal methodology reporting.

## Capabilities
- Descriptive baselines (`M`, `SD`, `Median`, `IQR`, Shapiro-Wilk normality check)
- Internal scale consistency (`Cronbach's alpha`)
- One-way ANOVA (`F`, `df`, `p`, Eta-squared effect size)
- OLS Multiple Regression (`B`, `SE`, `t`, `p`, `R²`, Adjusted `R²`) formatted cleanly for APA 7th tables

## Usage
```bash
pip install -r requirements.txt
python analyzer.py --csv survey_data.csv --target outcome --predictors var1 var2 var3
```
