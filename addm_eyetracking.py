"""
================================================
Attentional Drift Diffusion Model (aDDM)
Eye Tracking Food Choice — Fisher (2021)
================================================
Author: Dinil

Dataset: Fisher (2021) - osf.io/d2ekr
Study 1: Food choice with eye tracking (10,200 trials)

Model: Simplified aDDM
  Evidence accumulates faster for the attended option.
  
  dV = d * (V_left - theta * V_right) * dt   when looking left
  dV = d * (theta * V_left - V_right) * dt   when looking right

Parameters:
  d     : drift rate (evidence accumulation speed)
  theta : attention discount (how much unattended option is discounted)
  sigma : noise in accumulation
"""

import numpy as np
import pandas as pd
import pymc as pm
import pytensor.tensor as pt
import matplotlib
matplotlib.rcParams['figure.dpi'] = 120
import matplotlib.pyplot as plt
import arviz as az
from pathlib import Path


# ─────────────────────────────────────────────
# 1. LOAD & PREPROCESS DATA
# ─────────────────────────────────────────────

def load_data(data_dir="."):
    data_dir = Path(data_dir)

    choice   = pd.read_csv(data_dir / "choice.csv")
    liking   = pd.read_csv(data_dir / "liking.csv")
    fix_loc  = pd.read_csv(data_dir / "fixLoc.csv",  index_col=0)
    fix_time = pd.read_csv(data_dir / "fixTime.csv", index_col=0)

    # Replace R's NA sentinel with 0
    R_NA = -2147483648
    fix_time = fix_time.replace(R_NA, 0)

    print(f"Choice trials : {choice.shape}")
    print(f"Liking entries: {liking.shape}")
    print(f"Fixation locs : {fix_loc.shape}")
    print(f"Fixation times: {fix_time.shape}")

    return choice, liking, fix_loc, fix_time


def compute_attention(fix_loc, fix_time):
    """
    For each trial compute:
      - total time looking left  (lt + lb locations)
      - total time looking right (rt + rb locations)
      - proportion attention left = t_left / (t_left + t_right)
    """
    left_locs  = {"lt", "lb"}
    right_locs = {"rt", "rb"}

    n_trials = fix_loc.shape[0]
    t_left   = np.zeros(n_trials)
    t_right  = np.zeros(n_trials)

    loc_cols  = fix_loc.columns.tolist()
    time_cols = fix_time.columns.tolist()

    for i in range(len(loc_cols)):
        loc  = fix_loc.iloc[:, i].astype(str)
        time = fix_time.iloc[:, i].values.astype(float)

        t_left  += np.where(loc.isin(left_locs),  time, 0)
        t_right += np.where(loc.isin(right_locs), time, 0)

    total = t_left + t_right
    # Avoid division by zero
    prop_left = np.where(total > 0, t_left / total, 0.5)

    return t_left, t_right, prop_left


def merge_liking(choice, liking):
    """
    Add liking ratings for each food item into the choice dataframe.
    Clean food names (remove quotes and .bmp).
    """
    liking = liking.copy()
    liking['food'] = (liking['food'].astype(str)
                      .str.replace("'", "")
                      .str.replace(".bmp", "", regex=False)
                      .str.strip())

    # Build lookup: (subid, food) -> liking
    like_dict = {(row['subid'], row['food']): row['likeAvg']
                 for _, row in liking.iterrows()}

    def clean(s):
        return (str(s).replace("'", "")
                .replace(".bmp", "")
                .strip())

    def get_like(subid, food):
        return like_dict.get((subid, clean(food)), np.nan)

    choice = choice.copy()
    choice['likeLT'] = [get_like(r['subid'], r['foodLT'])
                        for _, r in choice.iterrows()]
    choice['likeRT'] = [get_like(r['subid'], r['foodRT'])
                        for _, r in choice.iterrows()]
    choice['likeLB'] = [get_like(r['subid'], r['foodLB'])
                        for _, r in choice.iterrows()]
    choice['likeRB'] = [get_like(r['subid'], r['foodRB'])
                        for _, r in choice.iterrows()]

    # Left value = mean of LT and LB liking
    choice['V_left']  = choice[['likeLT', 'likeLB']].mean(axis=1)
    choice['V_right'] = choice[['likeRT', 'likeRB']].mean(axis=1)

    return choice


# ─────────────────────────────────────────────
# 2. BEHAVIORAL ANALYSIS (no model needed)
# ─────────────────────────────────────────────

def behavioral_analysis(choice, prop_left):
    """
    Test the core aDDM prediction purely from data:
    Does more attention to left predict choosing left?
    """
    df = choice.copy()
    df['prop_left_attention'] = prop_left

    # Bin attention into quintiles
    df['attn_bin'] = pd.qcut(df['prop_left_attention'], q=5,
                              labels=['0-20%', '20-40%', '40-60%',
                                      '60-80%', '80-100%'])

    choice_by_attn = df.groupby('attn_bin')['choiceLeft'].mean()

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Attention & Choice — Behavioral Analysis",
                 fontsize=13, fontweight='bold')

    # Plot 1: Attention predicts choice
    axes[0].bar(range(5), choice_by_attn.values,
                color=['#E53935','#FB8C00','#9E9E9E','#43A047','#1E88E5'],
                alpha=0.85, edgecolor='white')
    axes[0].axhline(0.5, color='gray', linestyle='--', alpha=0.5,
                    label='Chance (0.5)')
    axes[0].set_xticks(range(5))
    axes[0].set_xticklabels(choice_by_attn.index, fontsize=10)
    axes[0].set_xlabel("Proportion of attention to LEFT option", fontsize=11)
    axes[0].set_ylabel("P(choose left)", fontsize=11)
    axes[0].set_title("More attention → more likely to choose\n(core aDDM prediction)",
                      fontweight='bold')
    axes[0].set_ylim(0, 1)
    axes[0].legend()
    axes[0].grid(True, alpha=0.3, axis='y')

    # Plot 2: Value difference predicts choice (sanity check)
    df['V_diff'] = df['V_left'] - df['V_right']
    df['vdiff_bin'] = pd.qcut(df['V_diff'].dropna(), q=5,
                               labels=['V_R >> V_L', 'V_R > V_L',
                                       'Equal', 'V_L > V_R', 'V_L >> V_R'])
    choice_by_vdiff = df.groupby('vdiff_bin')['choiceLeft'].mean()

    axes[1].bar(range(len(choice_by_vdiff)), choice_by_vdiff.values,
                color=['#E53935','#FB8C00','#9E9E9E','#43A047','#1E88E5'],
                alpha=0.85, edgecolor='white')
    axes[1].axhline(0.5, color='gray', linestyle='--', alpha=0.5)
    axes[1].set_xticks(range(len(choice_by_vdiff)))
    axes[1].set_xticklabels(choice_by_vdiff.index, fontsize=9)
    axes[1].set_xlabel("Value difference (Left - Right)", fontsize=11)
    axes[1].set_ylabel("P(choose left)", fontsize=11)
    axes[1].set_title("Higher value → more likely to choose\n(sanity check)",
                      fontweight='bold')
    axes[1].set_ylim(0, 1)
    axes[1].grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig("addm_behavioral.png", dpi=150, bbox_inches='tight')
    plt.show()
    print("Saved: addm_behavioral.png")

    return df


# ─────────────────────────────────────────────
# 3. BAYESIAN aDDM
# ─────────────────────────────────────────────

def fit_addm(df, n_trials_fit=1000):
    """
    Simplified Bayesian aDDM.

    For each trial we compute the expected drift given fixation pattern:
      mu_trial = d * (V_left - theta * V_right) * prop_left
              + d * (theta * V_left - V_right) * (1 - prop_left)
            = d * (V_left - V_right) * (prop_left * (1-theta) + theta)
              ... simplifies to a linear function of attention and value

    Choice modeled as Bernoulli with probability = sigmoid(mu_trial / sigma)
    """
    # Filter clean trials
    df_fit = df.dropna(subset=['V_left', 'V_right', 'prop_left_attention']).copy()
    df_fit = df_fit[df_fit['prop_left_attention'].between(0.01, 0.99)]

    # Sample subset for speed
    rng = np.random.default_rng(42)
    idx = rng.choice(len(df_fit), size=min(n_trials_fit, len(df_fit)),
                     replace=False)
    df_fit = df_fit.iloc[idx].reset_index(drop=True)

    V_left   = df_fit['V_left'].values.astype(float)
    V_right  = df_fit['V_right'].values.astype(float)
    prop_left = df_fit['prop_left_attention'].values.astype(float)
    choices  = df_fit['choiceLeft'].values.astype(int)

    print(f"\nFitting aDDM on {len(df_fit)} trials...")

    with pm.Model() as addm_model:

        # ── Priors ──────────────────────────────
        # d: drift rate — how fast evidence accumulates
        d = pm.HalfNormal("d", sigma=1.0)

        # theta: attention discount in (0,1)
        # theta=1 means attention has no effect (standard DDM)
        # theta<1 means unattended option is discounted
        theta = pm.Beta("theta", alpha=2, beta=2)

        # sigma: noise
        sigma = pm.HalfNormal("sigma", sigma=1.0)

        # ── Expected drift per trial ─────────────
        # When looking left:  drift = d*(V_L - theta*V_R)
        # When looking right: drift = d*(theta*V_L - V_R)
        # Weighted by proportion of time looking left/right:
        mu = d * (
            prop_left       * (V_left - theta * V_right) +
            (1 - prop_left) * (theta * V_left - V_right)
        )

        # ── Likelihood ───────────────────────────
        # Choice probability via logistic (soft threshold)
        p_left = pm.math.sigmoid(mu / sigma)
        pm.Bernoulli("choice", p=p_left, observed=choices)

        # ── Fit with ADVI ────────────────────────
        print("Running ADVI...")
        approx = pm.fit(
            n=20000,
            method="advi",
            progressbar=True,
            random_seed=42
        )
        trace = approx.sample(1000)

    return trace, approx, addm_model, df_fit


# ─────────────────────────────────────────────
# 4. PLOTS
# ─────────────────────────────────────────────

def plot_model_results(trace, approx, df_fit):

    # ── Plot: ELBO convergence ───────────────
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(approx.hist[50:], color="#9C27B0", lw=1.2, alpha=0.8)
    ax.set_xlabel("ADVI iteration", fontsize=12)
    ax.set_ylabel("Negative ELBO", fontsize=12)
    ax.set_title("ADVI Convergence", fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("addm_convergence.png", dpi=150, bbox_inches='tight')
    plt.show()
    print("Saved: addm_convergence.png")

    # ── Plot: Posterior distributions ────────
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    fig.suptitle("aDDM Posterior Distributions", fontsize=13, fontweight='bold')

    colors = ["#2196F3", "#E91E63", "#FF9800"]
    params = ["d", "theta", "sigma"]
    titles = ["d — drift rate", "theta — attention discount", "sigma — noise"]

    for ax, param, color, title in zip(axes, params, colors, titles):
        az.plot_posterior(trace, var_names=[param], ax=ax, color=color)
        ax.set_title(title, fontweight='bold')

    plt.tight_layout()
    plt.savefig("addm_posteriors.png", dpi=150, bbox_inches='tight')
    plt.show()
    print("Saved: addm_posteriors.png")

    # ── Plot: Predicted vs actual choice rate ─
    d_mean     = float(trace.posterior["d"].mean())
    theta_mean = float(trace.posterior["theta"].mean())
    sigma_mean = float(trace.posterior["sigma"].mean())

    V_left    = df_fit['V_left'].values
    V_right   = df_fit['V_right'].values
    prop_left = df_fit['prop_left_attention'].values

    mu_pred = d_mean * (
        prop_left       * (V_left - theta_mean * V_right) +
        (1 - prop_left) * (theta_mean * V_left - V_right)
    )
    p_pred = 1 / (1 + np.exp(-mu_pred / sigma_mean))

    # Bin by predicted probability
    df_plot = df_fit.copy()
    df_plot['p_pred'] = p_pred
    df_plot['pred_bin'] = pd.qcut(p_pred, q=10)
    grouped = df_plot.groupby('pred_bin').agg(
        p_actual=('choiceLeft', 'mean'),
        p_predicted=('p_pred', 'mean')
    )

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(grouped['p_predicted'], grouped['p_actual'],
               s=60, color="#2196F3", alpha=0.8, zorder=3)
    ax.plot([0, 1], [0, 1], 'r--', lw=1.5, label="Perfect prediction")
    ax.set_xlabel("Predicted P(choose left)", fontsize=12)
    ax.set_ylabel("Actual P(choose left)", fontsize=12)
    ax.set_title("Posterior Predictive Check\nPredicted vs Actual Choice Rates",
                 fontsize=12, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)

    corr = np.corrcoef(grouped['p_predicted'], grouped['p_actual'])[0, 1]
    ax.text(0.05, 0.92, f"r = {corr:.3f}", transform=ax.transAxes,
            fontsize=11, bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()
    plt.savefig("addm_ppc.png", dpi=150, bbox_inches='tight')
    plt.show()
    print("Saved: addm_ppc.png")

    # ── Print key results ────────────────────
    print(f"\n  d     (drift rate)         : {d_mean:.3f}")
    print(f"  theta (attention discount) : {theta_mean:.3f}")
    print(f"  sigma (noise)              : {sigma_mean:.3f}")
    print(f"\n  theta < 1 means unattended option is discounted by "
          f"{(1-theta_mean)*100:.1f}%")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

if __name__ == "__main__":

    # ── Load data ─────────────────────────────
    choice, liking, fix_loc, fix_time = load_data(".")

    # ── Compute attention per trial ───────────
    print("\nComputing attention per trial...")
    t_left, t_right, prop_left = compute_attention(fix_loc, fix_time)
    print(f"Mean proportion attention to left: {prop_left.mean():.3f}")

    # ── Merge liking ratings ──────────────────
    print("Merging liking ratings...")
    choice = merge_liking(choice, liking)
    missing = choice[['V_left', 'V_right']].isna().sum()
    print(f"Missing values — V_left: {missing['V_left']}, "
          f"V_right: {missing['V_right']}")

    # ── Behavioral analysis ───────────────────
    print("\nRunning behavioral analysis...")
    df = behavioral_analysis(choice, prop_left)

    # ── Fit aDDM ──────────────────────────────
    trace, approx, addm_model, df_fit = fit_addm(df, n_trials_fit=2000)

    # ── Summary ───────────────────────────────
    print("\n── Posterior Summary ──────────────────")
    print(az.summary(trace, var_names=["d", "theta", "sigma"]))

    # ── Model plots ───────────────────────────
    plot_model_results(trace, approx, df_fit)

    print("\nAll done! 4 plots saved.")
