"""
Reproducible Quantitative Analysis & APA 7th Summary Engine.
"""
import argparse
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm


def cronbach_alpha(df_items: pd.DataFrame) -> float:
    """Compute Cronbach's alpha internal consistency across Likert scale items."""
    clean = df_items.dropna()
    k = clean.shape[1]
    if k < 2 or len(clean) < 2:
        return float("nan")
    item_vars = clean.var(axis=0, ddof=1).sum()
    total_var = clean.sum(axis=1).var(ddof=1)
    if total_var == 0:
        return 0.0
    return float((k / (k - 1)) * (1.0 - item_vars / total_var))


def descriptive_summary(df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
    """Return APA-style descriptive statistics with Shapiro-Wilk normality p-values."""
    rows: List[Dict[str, object]] = []
    for col in columns:
        series = pd.to_numeric(df[col], errors="coerce").dropna()
        if series.empty:
            continue
        shapiro_p = float(stats.shapiro(series.iloc[:5000]).pvalue) if len(series) >= 3 else float("nan")
        rows.append({
            "Variable": col,
            "N": int(len(series)),
            "M": round(float(series.mean()), 3),
            "SD": round(float(series.std(ddof=1)), 3),
            "Median": round(float(series.median()), 3),
            "Shapiro_p": round(shapiro_p, 4) if not np.isnan(shapiro_p) else None,
        })
    return pd.DataFrame(rows)


def one_way_anova(df: pd.DataFrame, group_col: str, target_col: str) -> Dict[str, float]:
    """Run one-way ANOVA across categorical groups and report partial eta-squared."""
    sub = df[[group_col, target_col]].dropna()
    groups = [g[target_col].astype(float).values for _, g in sub.groupby(group_col) if len(g) >= 2]
    f_stat, p_val = stats.f_oneway(*groups)
    grand_mean = sub[target_col].astype(float).mean()
    ss_between = sum(len(g) * ((g.mean() - grand_mean) ** 2) for g in groups)
    ss_total = ((sub[target_col].astype(float) - grand_mean) ** 2).sum()
    eta_sq = float(ss_between / ss_total) if ss_total > 0 else 0.0
    return {
        "F": round(float(f_stat), 3),
        "df_between": len(groups) - 1,
        "df_within": len(sub) - len(groups),
        "p_value": round(float(p_val), 5),
        "eta_squared": round(eta_sq, 4),
    }


def ols_regression_apa(df: pd.DataFrame, target: str, predictors: List[str]) -> Dict[str, object]:
    """Fit OLS multiple regression and return APA 7th coefficient table + model fit."""
    clean = df[[target] + predictors].apply(pd.to_numeric, errors="coerce").dropna()
    y = clean[target]
    X = sm.add_constant(clean[predictors])
    model = sm.OLS(y, X).fit()

    coef_rows = []
    for name in model.params.index:
        coef_rows.append({
            "Predictor": name,
            "B": round(float(model.params[name]), 4),
            "SE": round(float(model.bse[name]), 4),
            "t": round(float(model.tvalues[name]), 3),
            "p": round(float(model.pvalues[name]), 5),
        })

    return {
        "N": int(model.nobs),
        "R2": round(float(model.rsquared), 4),
        "Adj_R2": round(float(model.rsquared_adj), 4),
        "F": round(float(model.fvalue), 3),
        "Model_p": round(float(model.f_pvalue), 5),
        "Coefficients": pd.DataFrame(coef_rows),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Quantitative APA 7th statistical runner.")
    parser.add_argument("--csv", required=True, help="Path to clean CSV dataset")
    parser.add_argument("--target", required=True, help="Dependent variable column")
    parser.add_argument("--predictors", nargs="+", required=True, help="Independent variable columns")
    args = parser.parse_args()

    data = pd.read_csv(Path(args.csv))
    print("=== DESCRIPTIVES ===")
    print(descriptive_summary(data, [args.target] + args.predictors).to_markdown(index=False))
    reg = ols_regression_apa(data, args.target, args.predictors)
    print(f"\n=== OLS MODEL FIT: N={reg['N']}, R2={reg['R2']}, Adj R2={reg['Adj_R2']}, F={reg['F']}, p={reg['Model_p']} ===")
    print(reg["Coefficients"].to_markdown(index=False))
