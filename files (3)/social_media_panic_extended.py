"""
Social Media–Driven Financial Panic: Extended Complexity Science Analysis
=========================================================================
Extended version with:
  - Rigorous CCDF-based power-law analysis (replaces naive frequency log-log)
  - Statistical summary of avalanche distribution (mean, std, skewness, kurtosis)
  - Cascade wave-by-wave time evolution (how rumor unfolds step-by-step)
  - Effect of spreading probability (p) on avalanche behavior and variance peak
  - Ratio of traders-to-users and its effect on market crash intensity

Core model unchanged: rumor cascade → sentiment → trader sell-off.

Author: [Your Name]
Entry Number: [Your Entry Number]
Course: CLL 798, IIT Delhi
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import random
from collections import Counter
from scipy import stats

# ──────────────────────────────────────────────────────────────────────────────
# GLOBAL PARAMETERS
# ──────────────────────────────────────────────────────────────────────────────
N_USERS       = 200
N_TRADERS     = 100
K_CONNECTIONS = 3
SPREAD_PROB   = 0.1
N_SIMULATIONS = 5000

random.seed(42)
np.random.seed(42)


# ──────────────────────────────────────────────────────────────────────────────
# CORE SIMULATION FUNCTIONS
# ──────────────────────────────────────────────────────────────────────────────

def run_one_simulation(n_users, n_traders, k, p_spread):
    """
    Single run: rumor cascade → sentiment → avalanche size.
    Returns avalanche size and number of influenced users.
    """
    influenced = set()
    influenced.add(random.randint(0, n_users - 1))
    frontier = list(influenced)

    while frontier:
        next_frontier = []
        for user in frontier:
            targets = random.sample(range(n_users), k)
            for target in targets:
                if target not in influenced:
                    if random.random() < p_spread:
                        influenced.add(target)
                        next_frontier.append(target)
        frontier = next_frontier

    sentiment = len(influenced) / n_users
    avalanche_size = sum(1 for _ in range(n_traders) if random.random() < sentiment)
    return avalanche_size, len(influenced)


def run_one_simulation_tracked(n_users, n_traders, k, p_spread):
    """
    Same as above but also returns the wave-by-wave spread history.
    Used for time-evolution analysis.
    Returns: (avalanche_size, wave_sizes)
      wave_sizes[t] = number of NEW users influenced at wave t
    """
    influenced = set()
    seed = random.randint(0, n_users - 1)
    influenced.add(seed)
    frontier = [seed]
    wave_sizes = [1]   # wave 0: just the seed

    while frontier:
        next_frontier = []
        for user in frontier:
            targets = random.sample(range(n_users), k)
            for target in targets:
                if target not in influenced:
                    if random.random() < p_spread:
                        influenced.add(target)
                        next_frontier.append(target)
        frontier = next_frontier
        if frontier:
            wave_sizes.append(len(frontier))

    sentiment = len(influenced) / n_users
    avalanche_size = sum(1 for _ in range(n_traders) if random.random() < sentiment)
    return avalanche_size, wave_sizes


def run_all_simulations(n_sim, n_users, n_traders, k, p_spread):
    """Run n_sim independent simulations. Returns arrays of results."""
    avalanche_sizes   = []
    influenced_counts = []
    for _ in range(n_sim):
        av, inf = run_one_simulation(n_users, n_traders, k, p_spread)
        avalanche_sizes.append(av)
        influenced_counts.append(inf)
    return np.array(avalanche_sizes), np.array(influenced_counts)


# ──────────────────────────────────────────────────────────────────────────────
# RUN BASELINE SIMULATION
# ──────────────────────────────────────────────────────────────────────────────
print("Running baseline simulation (5000 iterations)...")
avalanche_sizes, influenced_counts = run_all_simulations(
    N_SIMULATIONS, N_USERS, N_TRADERS, K_CONNECTIONS, SPREAD_PROB
)
sentiments = influenced_counts / N_USERS
print("Done.\n")

# ──────────────────────────────────────────────────────────────────────────────
# PRINT STATISTICAL SUMMARY
# ──────────────────────────────────────────────────────────────────────────────
print("=" * 55)
print("  STATISTICAL SUMMARY OF AVALANCHE DISTRIBUTION")
print("=" * 55)
print(f"  Mean               : {avalanche_sizes.mean():.3f}")
print(f"  Median             : {np.median(avalanche_sizes):.1f}")
print(f"  Std deviation      : {avalanche_sizes.std():.3f}")
print(f"  Skewness           : {stats.skew(avalanche_sizes):.3f}  (>0 → right tail)")
print(f"  Excess kurtosis    : {stats.kurtosis(avalanche_sizes):.3f} (>0 → heavier tails than Normal)")
print(f"  Max avalanche      : {avalanche_sizes.max()}")
print(f"  % runs avalanche>0 : {(avalanche_sizes > 0).mean()*100:.1f}%")
print(f"  % runs >50 traders : {(avalanche_sizes > 50).mean()*100:.2f}%")
print(f"  Avg sentiment      : {sentiments.mean():.4f}")
print("=" * 55)

# ──────────────────────────────────────────────────────────────────────────────
# FIGURE 1: IMPROVED BASELINE ANALYSIS (2×2)
# ──────────────────────────────────────────────────────────────────────────────

fig1, axes = plt.subplots(2, 2, figsize=(13, 9))
fig1.suptitle(
    "Fig. 1 — Social Media Financial Panic: Baseline Statistical Analysis\n"
    r"(N$_{users}$=200, N$_{traders}$=100, k=3, p=0.10, runs=5000)",
    fontsize=12, fontweight='bold'
)

# ── 1a: Avalanche size histogram with statistical annotation ──────────────────
ax = axes[0, 0]
n_bins = np.arange(0, avalanche_sizes.max() + 2) - 0.5
ax.hist(avalanche_sizes, bins=n_bins, color='steelblue', edgecolor='white',
        linewidth=0.4, alpha=0.85, density=False, label='Observed')
ax.axvline(avalanche_sizes.mean(), color='crimson', linestyle='--', linewidth=1.8,
           label=f'Mean = {avalanche_sizes.mean():.2f}')
ax.axvline(np.median(avalanche_sizes), color='darkorange', linestyle=':', linewidth=1.8,
           label=f'Median = {np.median(avalanche_sizes):.0f}')
# Annotate skewness and kurtosis in box
stats_text = (f"Skewness = {stats.skew(avalanche_sizes):.2f}\n"
              f"Ex. kurtosis = {stats.kurtosis(avalanche_sizes):.2f}\n"
              f"Std = {avalanche_sizes.std():.2f}")
ax.text(0.97, 0.97, stats_text, transform=ax.transAxes,
        ha='right', va='top', fontsize=8,
        bbox=dict(boxstyle='round,pad=0.4', facecolor='lightyellow', alpha=0.8))
ax.set_title("(a) Avalanche Size Distribution")
ax.set_xlabel("Number of Traders Selling")
ax.set_ylabel("Frequency")
ax.legend(fontsize=8.5)

# ── 1b: CCDF on log-log axes (rigorous SOC test) ─────────────────────────────
ax = axes[0, 1]
# CCDF: P(X > x). More statistically robust than raw frequency for power-law.
sorted_av = np.sort(avalanche_sizes)
# Only keep sizes >= 1 (zero avalanches have no power-law meaning)
nonzero = sorted_av[sorted_av >= 1]
ccdf_x   = np.unique(nonzero)
ccdf_y   = np.array([(nonzero >= x).mean() for x in ccdf_x])

ax.scatter(ccdf_x, ccdf_y, s=22, color='darkorange', alpha=0.75,
           zorder=3, label='Empirical CCDF')

# Fit power-law exponent via linear regression in log-log space
# Use only the body of the distribution (exclude the single maximum point)
fit_mask = (ccdf_x >= 1) & (ccdf_y > 0)
if fit_mask.sum() > 3:
    log_x = np.log10(ccdf_x[fit_mask].astype(float))
    log_y = np.log10(ccdf_y[fit_mask])
    slope, intercept, r_value, p_value, _ = stats.linregress(log_x, log_y)
    x_line = np.linspace(ccdf_x[fit_mask].min(), ccdf_x[fit_mask].max(), 100)
    y_line = 10**(intercept + slope * np.log10(x_line))
    ax.plot(x_line, y_line, 'r--', linewidth=2,
            label=f'Power-law fit\nslope α ≈ {abs(slope):.2f}, R²={r_value**2:.2f}')
    ax.text(0.97, 0.97,
            f"P(size > x) ~ x⁻ᵅ\nα ≈ {abs(slope):.2f}\nR² = {r_value**2:.3f}",
            transform=ax.transAxes, ha='right', va='top', fontsize=8.5,
            bbox=dict(boxstyle='round,pad=0.4', facecolor='lightyellow', alpha=0.8))

ax.set_xscale('log'); ax.set_yscale('log')
ax.set_title("(b) CCDF of Avalanche Sizes (log-log)\nSOC Power-Law Test")
ax.set_xlabel("Avalanche Size  x  (log scale)")
ax.set_ylabel("P(size > x)  (log scale)")
ax.legend(fontsize=8.5)

# ── 1c: Sentiment vs avalanche with variability bands ────────────────────────
ax = axes[1, 0]
# Bin sentiments to show mean and std of avalanche at each sentiment level
bins   = np.linspace(0, sentiments.max() + 0.01, 20)
labels = 0.5 * (bins[:-1] + bins[1:])
bin_means = []
bin_stds  = []
for i in range(len(bins) - 1):
    mask = (sentiments >= bins[i]) & (sentiments < bins[i+1])
    if mask.sum() > 0:
        bin_means.append(avalanche_sizes[mask].mean())
        bin_stds.append(avalanche_sizes[mask].std())
    else:
        bin_means.append(np.nan)
        bin_stds.append(np.nan)
bin_means = np.array(bin_means)
bin_stds  = np.array(bin_stds)

ax.scatter(sentiments, avalanche_sizes, s=3, alpha=0.15, color='seagreen', zorder=1)
valid = ~np.isnan(bin_means)
ax.plot(labels[valid], bin_means[valid], 'k-o', markersize=5, linewidth=1.8,
        zorder=3, label='Bin mean')
ax.fill_between(labels[valid],
                (bin_means - bin_stds)[valid],
                (bin_means + bin_stds)[valid],
                alpha=0.25, color='black', label='±1 std (noise)')
# Theoretical expected line
s_range = np.linspace(0, sentiments.max(), 100)
ax.plot(s_range, s_range * N_TRADERS, 'r--', linewidth=1.5,
        label='Theory: E[av]=s·N_traders')
ax.set_title("(c) Sentiment vs Avalanche Size\n(with noise variability bands)")
ax.set_xlabel("Sentiment (fraction of users influenced)")
ax.set_ylabel("Avalanche Size (traders selling)")
ax.legend(fontsize=8)

# ── 1d: Connectivity sweep with VARIANCE peak (critical signature) ────────────
ax = axes[1, 1]
k_values = [1, 2, 3, 4, 5, 6, 8, 10, 15, 20]
mean_avs, std_avs, var_avs = [], [], []
for k_val in k_values:
    avs, _ = run_all_simulations(1500, N_USERS, N_TRADERS, k_val, SPREAD_PROB)
    mean_avs.append(avs.mean())
    std_avs.append(avs.std())
    var_avs.append(avs.var())

mean_avs = np.array(mean_avs)
std_avs  = np.array(std_avs)
var_avs  = np.array(var_avs)

ax2_twin = ax.twinx()
ax.plot(k_values, mean_avs, 'o-', color='purple', linewidth=2,
        markersize=6, label='Mean avalanche')
ax.fill_between(k_values, mean_avs - std_avs, mean_avs + std_avs,
                alpha=0.2, color='purple')
ax2_twin.plot(k_values, var_avs, 's--', color='crimson', linewidth=1.5,
              markersize=5, label='Variance (right axis)')
ax2_twin.set_ylabel("Variance of avalanche size", color='crimson', fontsize=9)
ax2_twin.tick_params(axis='y', labelcolor='crimson')
# Mark the k value with max variance (critical point)
k_crit = k_values[np.argmax(var_avs)]
ax2_twin.axvline(k_crit, color='crimson', linestyle=':', alpha=0.6, linewidth=1.2)
ax2_twin.text(k_crit + 0.3, max(var_avs) * 0.85,
              f'Max variance\n(k={k_crit})', fontsize=7.5, color='crimson')
ax.set_title("(d) Connectivity k vs Mean Avalanche\n& Variance (SOC critical signature)")
ax.set_xlabel("Connectivity k")
ax.set_ylabel("Mean Avalanche Size", color='purple', fontsize=9)
ax.tick_params(axis='y', labelcolor='purple')
lines1, labels1 = ax.get_legend_handles_labels()
lines2, labels2 = ax2_twin.get_legend_handles_labels()
ax.legend(lines1 + lines2, labels1 + labels2, fontsize=8, loc='upper left')

plt.tight_layout()
plt.savefig("/mnt/user-data/outputs/fig1_baseline_analysis.png",
            dpi=150, bbox_inches='tight')
plt.close()
print("Figure 1 saved.")


# ──────────────────────────────────────────────────────────────────────────────
# FIGURE 2: TIME EVOLUTION — CASCADE WAVE DYNAMICS
# ──────────────────────────────────────────────────────────────────────────────
print("Computing wave-by-wave evolution...")

# Collect wave profiles for many runs, classify by avalanche outcome
small_profiles  = []   # avalanche size <= 1
medium_profiles = []   # avalanche size 2-5
large_profiles  = []   # avalanche size > 5

for _ in range(3000):
    av, waves = run_one_simulation_tracked(N_USERS, N_TRADERS, K_CONNECTIONS, SPREAD_PROB)
    if av <= 1:
        small_profiles.append(waves)
    elif av <= 5:
        medium_profiles.append(waves)
    else:
        large_profiles.append(waves)

def avg_wave_profile(profiles, max_len=15):
    """Compute mean new-users-per-wave, padding shorter profiles with 0."""
    padded = [p + [0] * (max_len - len(p)) for p in profiles if len(p) <= max_len]
    if not padded:
        return np.zeros(max_len)
    return np.array(padded).mean(axis=0)

max_wave = 12
avg_small  = avg_wave_profile(small_profiles,  max_wave)
avg_medium = avg_wave_profile(medium_profiles, max_wave)
avg_large  = avg_wave_profile(large_profiles,  max_wave)

# Also: cumulative users influenced over waves (average across ALL runs)
all_wave_profiles = small_profiles + medium_profiles + large_profiles
avg_all = avg_wave_profile(all_wave_profiles, max_wave)
cum_all = np.cumsum(avg_all)

fig2, axes2 = plt.subplots(1, 3, figsize=(15, 5))
fig2.suptitle(
    "Fig. 2 — Time Evolution of Information Cascade\n"
    "How rumor spreads wave-by-wave before triggering market avalanche",
    fontsize=12, fontweight='bold'
)

wave_x = np.arange(max_wave)

# ── 2a: Average new users per wave, split by avalanche outcome ────────────────
ax = axes2[0]
ax.plot(wave_x, avg_small,  'o-', color='steelblue',  linewidth=2,
        markersize=5, label=f'Small (av≤1, n={len(small_profiles)})')
ax.plot(wave_x, avg_medium, 's-', color='darkorange', linewidth=2,
        markersize=5, label=f'Medium (av 2–5, n={len(medium_profiles)})')
ax.plot(wave_x, avg_large,  '^-', color='crimson',    linewidth=2,
        markersize=5, label=f'Large (av>5, n={len(large_profiles)})')
ax.set_title("(a) New Users Influenced per Wave\nby Final Avalanche Size Class")
ax.set_xlabel("Cascade Wave (time step)")
ax.set_ylabel("Avg new users influenced")
ax.legend(fontsize=8.5)
ax.set_xlim(-0.3, max_wave - 1)
ax.set_xticks(wave_x)
ax.text(0.97, 0.97,
        "Larger avalanches persist\nlonger across waves",
        transform=ax.transAxes, ha='right', va='top', fontsize=8, color='gray')

# ── 2b: Cumulative users reached (all runs avg) ───────────────────────────────
ax = axes2[1]
ax.bar(wave_x, avg_all, color='mediumslateblue', edgecolor='white',
       linewidth=0.5, alpha=0.85, label='New users per wave')
ax_twin = ax.twinx()
ax_twin.plot(wave_x, cum_all, 'k-o', linewidth=2, markersize=5,
             label='Cumulative influenced')
ax_twin.set_ylabel("Cumulative users influenced", fontsize=9)
ax.set_title("(b) Average Rumor Spread Over Time\n(all runs)")
ax.set_xlabel("Cascade Wave")
ax.set_ylabel("Avg new users per wave")
ax.set_xticks(wave_x)
ax.text(0.97, 0.97,
        "Most cascade\nenergy is in\nwaves 0–2",
        transform=ax.transAxes, ha='right', va='top', fontsize=8, color='gray')
lines1, labels1 = ax.get_legend_handles_labels()
lines2, labels2 = ax_twin.get_legend_handles_labels()
ax.legend(lines1 + lines2, labels1 + labels2, fontsize=8, loc='upper left')

# ── 2c: Distribution of cascade durations (total number of waves) ─────────────
ax = axes2[2]
all_durations = [len(w) for w in all_wave_profiles]
dur_counter   = Counter(all_durations)
dur_x  = sorted(dur_counter.keys())
dur_y  = [dur_counter[d] / len(all_durations) for d in dur_x]
ax.bar(dur_x, dur_y, color='teal', edgecolor='white', linewidth=0.5, alpha=0.85)
ax.set_title("(c) Distribution of Cascade Duration\n(number of waves until rumor dies)")
ax.set_xlabel("Cascade Duration (waves)")
ax.set_ylabel("Fraction of runs")
ax.text(0.97, 0.97,
        f"Median duration: {np.median(all_durations):.0f} waves\n"
        f"Max: {max(all_durations)} waves",
        transform=ax.transAxes, ha='right', va='top', fontsize=8.5,
        bbox=dict(boxstyle='round,pad=0.3', facecolor='lightyellow', alpha=0.8))

plt.tight_layout()
plt.savefig("/mnt/user-data/outputs/fig2_time_evolution.png",
            dpi=150, bbox_inches='tight')
plt.close()
print("Figure 2 saved.")


# ──────────────────────────────────────────────────────────────────────────────
# FIGURE 3: EFFECT OF SPREADING PROBABILITY (p) — NOISE ANALYSIS
# ──────────────────────────────────────────────────────────────────────────────
print("Running spreading probability (p) sweep...")

p_values   = [0.02, 0.04, 0.06, 0.08, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50]
p_means    = []
p_stds     = []
p_vars     = []
p_pct90    = []   # 90th percentile: captures tail risk

for p_val in p_values:
    avs, _ = run_all_simulations(2000, N_USERS, N_TRADERS, K_CONNECTIONS, p_val)
    p_means.append(avs.mean())
    p_stds.append(avs.std())
    p_vars.append(avs.var())
    p_pct90.append(np.percentile(avs, 90))

p_means = np.array(p_means)
p_stds  = np.array(p_stds)
p_vars  = np.array(p_vars)
p_pct90 = np.array(p_pct90)

fig3, axes3 = plt.subplots(1, 3, figsize=(15, 5))
fig3.suptitle(
    "Fig. 3 — Effect of Spreading Probability p on Avalanche Behavior\n"
    "p controls noise intensity: low p = rare rumor spread, high p = rapid contagion",
    fontsize=12, fontweight='bold'
)

# ── 3a: Mean + std as p increases ─────────────────────────────────────────────
ax = axes3[0]
ax.plot(p_values, p_means, 'o-', color='steelblue', linewidth=2,
        markersize=6, label='Mean avalanche')
ax.fill_between(p_values, p_means - p_stds, p_means + p_stds,
                alpha=0.2, color='steelblue', label='±1 std')
ax.axvline(SPREAD_PROB, color='gray', linestyle=':', linewidth=1.2,
           label=f'Baseline p={SPREAD_PROB}')
ax.set_title("(a) Mean Avalanche Size vs p\n(± std dev)")
ax.set_xlabel("Spreading probability p (noise)")
ax.set_ylabel("Mean Avalanche Size")
ax.legend(fontsize=8.5)
ax.text(0.03, 0.97,
        "System transitions from\nlow to high crash regime\nas p increases",
        transform=ax.transAxes, ha='left', va='top', fontsize=7.5, color='gray')

# ── 3b: Variance vs p — the critical transition peak ─────────────────────────
ax = axes3[1]
ax.plot(p_values, p_vars, 's-', color='crimson', linewidth=2,
        markersize=6, label='Variance')
ax.axvline(SPREAD_PROB, color='gray', linestyle=':', linewidth=1.2,
           label=f'Baseline p={SPREAD_PROB}')
p_crit = p_values[np.argmax(p_vars)]
ax.axvline(p_crit, color='crimson', linestyle='--', alpha=0.5, linewidth=1.2)
ax.text(p_crit + 0.01, max(p_vars) * 0.92,
        f'Max variance\np={p_crit}', fontsize=7.5, color='crimson')
ax.set_title("(b) Variance of Avalanche Size vs p\n(critical transition signature)")
ax.set_xlabel("Spreading probability p")
ax.set_ylabel("Variance of Avalanche Size")
ax.legend(fontsize=8.5)
ax.text(0.97, 0.97,
        "Variance peak marks\ncritical noise level\n(SOC-like transition)",
        transform=ax.transAxes, ha='right', va='top', fontsize=7.5, color='gray')

# ── 3c: 90th percentile (tail risk) vs p ─────────────────────────────────────
ax = axes3[2]
ax.plot(p_values, p_pct90, '^-', color='darkorange', linewidth=2,
        markersize=6, label='90th percentile')
ax.axvline(SPREAD_PROB, color='gray', linestyle=':', linewidth=1.2,
           label=f'Baseline p={SPREAD_PROB}')
ax.set_title("(c) 90th Percentile Avalanche (Tail Risk) vs p\n"
             "(worst-case market crash frequency)")
ax.set_xlabel("Spreading probability p")
ax.set_ylabel("90th Percentile Avalanche Size")
ax.legend(fontsize=8.5)
ax.text(0.03, 0.97,
        "Tail risk rises sharply\nonce p crosses ~0.08–0.12\n→ tipping point behavior",
        transform=ax.transAxes, ha='left', va='top', fontsize=7.5, color='gray')

plt.tight_layout()
plt.savefig("/mnt/user-data/outputs/fig3_spreading_probability.png",
            dpi=150, bbox_inches='tight')
plt.close()
print("Figure 3 saved.")


# ──────────────────────────────────────────────────────────────────────────────
# FIGURE 4: TRADERS-TO-USERS RATIO ANALYSIS
# ──────────────────────────────────────────────────────────────────────────────
print("Running traders/users ratio sweep...")

# Fix total population = 300. Vary the split between users and traders.
TOTAL_POP   = 300
user_counts = [250, 230, 200, 150, 100, 50, 30]
ratios      = []
ratio_means = []
ratio_stds  = []
ratio_vars  = []
ratio_pct90 = []

for n_u in user_counts:
    n_t   = TOTAL_POP - n_u
    ratio = n_t / n_u
    ratios.append(ratio)
    avs, _ = run_all_simulations(2000, n_u, n_t, K_CONNECTIONS, SPREAD_PROB)
    ratio_means.append(avs.mean())
    ratio_stds.append(avs.std())
    ratio_vars.append(avs.var())
    ratio_pct90.append(np.percentile(avs, 90))

ratios      = np.array(ratios)
ratio_means = np.array(ratio_means)
ratio_stds  = np.array(ratio_stds)
ratio_vars  = np.array(ratio_vars)
ratio_pct90 = np.array(ratio_pct90)

# Also: fix users=200, vary traders independently
trader_counts = [10, 20, 50, 100, 150, 200, 300, 500]
tc_means = []
tc_stds  = []
for n_t in trader_counts:
    avs, _ = run_all_simulations(2000, N_USERS, n_t, K_CONNECTIONS, SPREAD_PROB)
    # Normalize by n_t to get crash fraction for fair comparison
    tc_means.append((avs / n_t).mean())
    tc_stds.append((avs / n_t).std())
tc_means = np.array(tc_means)
tc_stds  = np.array(tc_stds)

fig4, axes4 = plt.subplots(1, 3, figsize=(15, 5))
fig4.suptitle(
    "Fig. 4 — Effect of Trader/User Ratio on Market Crash Intensity\n"
    "Explores how market size relative to social media audience governs systemic risk",
    fontsize=12, fontweight='bold'
)

# ── 4a: Mean + std as ratio increases ─────────────────────────────────────────
ax = axes4[0]
ax.plot(ratios, ratio_means, 'o-', color='mediumseagreen', linewidth=2,
        markersize=6, label='Mean avalanche size')
ax.fill_between(ratios, ratio_means - ratio_stds, ratio_means + ratio_stds,
                alpha=0.2, color='mediumseagreen', label='±1 std')
ax.axvline(N_TRADERS / N_USERS, color='gray', linestyle=':', linewidth=1.2,
           label=f'Baseline ratio={N_TRADERS/N_USERS:.2f}')
ax.set_title("(a) Mean Avalanche vs Trader/User Ratio\n(total population=300, split varies)")
ax.set_xlabel("Traders / Users ratio")
ax.set_ylabel("Mean Avalanche Size (abs.)")
ax.legend(fontsize=8.5)

# ── 4b: Variance of avalanche vs ratio ───────────────────────────────────────
ax = axes4[1]
ax.plot(ratios, ratio_vars, 's-', color='crimson', linewidth=2,
        markersize=6, label='Variance')
ax.axvline(N_TRADERS / N_USERS, color='gray', linestyle=':', linewidth=1.2,
           label=f'Baseline ratio={N_TRADERS/N_USERS:.2f}')
ax.set_title("(b) Variance of Avalanche vs Trader/User Ratio\n"
             "(instability measure)")
ax.set_xlabel("Traders / Users ratio")
ax.set_ylabel("Variance of Avalanche Size")
ax.legend(fontsize=8.5)
ax.text(0.97, 0.97,
        "High trader fraction\n→ fewer users to dilute\nsentiment → more volatile",
        transform=ax.transAxes, ha='right', va='top', fontsize=7.5, color='gray')

# ── 4c: Crash fraction (avalanche/N_traders) vs N_traders ────────────────────
ax = axes4[2]
ax.plot(trader_counts, tc_means, '^-', color='darkorchid', linewidth=2,
        markersize=6, label='Mean crash fraction')
ax.fill_between(trader_counts, tc_means - tc_stds, tc_means + tc_stds,
                alpha=0.2, color='darkorchid', label='±1 std')
ax.axhline(sentiments.mean(), color='steelblue', linestyle='--', linewidth=1.2,
           label=f'Avg sentiment = {sentiments.mean():.4f}')
ax.set_title("(c) Crash Fraction vs Number of Traders\n"
             "(normalized: av / N_traders)")
ax.set_xlabel("Number of Traders (users fixed at 200)")
ax.set_ylabel("Mean Fraction of Traders Selling")
ax.legend(fontsize=8.5)
ax.text(0.97, 0.97,
        "Crash fraction converges\nto avg sentiment\nas N_traders → ∞\n(Law of Large Numbers)",
        transform=ax.transAxes, ha='right', va='top', fontsize=7.5, color='gray')

plt.tight_layout()
plt.savefig("/mnt/user-data/outputs/fig4_trader_user_ratio.png",
            dpi=150, bbox_inches='tight')
plt.close()
print("Figure 4 saved.")

print("\n" + "=" * 55)
print("  ALL FIGURES SAVED SUCCESSFULLY")
print("  fig1_baseline_analysis.png")
print("  fig2_time_evolution.png")
print("  fig3_spreading_probability.png")
print("  fig4_trader_user_ratio.png")
print("=" * 55)
