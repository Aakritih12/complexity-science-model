"""
Fig. 5 — Fractal Cascade Propagation & Large-Cascade Anatomy
=============================================================
WHITE BACKGROUND version — publication-ready.

Two panels:
  (a) Avalanche Size vs Duration (log-log scatter) — fractal propagation
  (b) Anatomy of a Large Cascade — spatial network visualization
      showing seed user, wave-by-wave spread, and triggered traders

Author: [Your Name]
Entry Number: [Your Entry Number]
Course: CLL 798, IIT Delhi
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
from matplotlib.colors import LinearSegmentedColormap
from scipy import stats as sp_stats
import random

# ── Reproducibility ──────────────────────────────────────────────────────────
random.seed(7)
np.random.seed(7)

# ── Model parameters ─────────────────────────────────────────────────────────
N_USERS       = 200
N_TRADERS     = 100
K_CONNECTIONS = 3
SPREAD_PROB   = 0.10


# ─────────────────────────────────────────────────────────────────────────────
# SIMULATION CORE
# ─────────────────────────────────────────────────────────────────────────────

def run_tracked(n_users, n_traders, k, p, seed_user=None):
    """
    Single simulation run with full wave tracking.
    Returns: (avalanche_size, wave_sizes, wave_members, sell_traders)
    """
    influenced   = set()
    s            = seed_user if seed_user is not None else random.randint(0, n_users - 1)
    influenced.add(s)
    frontier     = [s]
    wave_members = [[s]]

    while frontier:
        next_frontier = []
        for user in frontier:
            targets = random.sample(range(n_users), k)
            for t in targets:
                if t not in influenced and random.random() < p:
                    influenced.add(t)
                    next_frontier.append(t)
        if next_frontier:
            wave_members.append(next_frontier)
        frontier = next_frontier

    sentiment    = len(influenced) / n_users
    sell_traders = [i for i in range(n_traders) if random.random() < sentiment]
    wave_sizes   = [len(w) for w in wave_members]
    return len(sell_traders), wave_sizes, wave_members, sell_traders


# ─────────────────────────────────────────────────────────────────────────────
# PANEL A DATA — 3000 runs → (duration, size) pairs
# ─────────────────────────────────────────────────────────────────────────────
print("Running 3000 simulations for duration-vs-size scatter...")
durations, sizes = [], []
for _ in range(3000):
    av, ws, _, _ = run_tracked(N_USERS, N_TRADERS, K_CONNECTIONS, SPREAD_PROB)
    dur = len(ws)
    if av >= 1 and dur >= 1:
        durations.append(dur)
        sizes.append(av)

durations = np.array(durations, dtype=float)
sizes     = np.array(sizes,     dtype=float)
print(f"  Non-zero avalanche runs: {len(sizes)}")


# ─────────────────────────────────────────────────────────────────────────────
# PANEL B DATA — hunt for a large cascade
# ─────────────────────────────────────────────────────────────────────────────
print("Hunting for a large cascade to photograph...")
target_min = 6
best_av, best_ws, best_wm, best_st = 0, None, None, None
for attempt in range(20000):
    av, ws, wm, st = run_tracked(N_USERS, N_TRADERS, K_CONNECTIONS, SPREAD_PROB)
    if av > best_av:
        best_av, best_ws, best_wm, best_st = av, ws, wm, st
    if av >= target_min:
        print(f"  Found: avalanche={av}, waves={len(wm)}, "
              f"users reached={sum(len(w) for w in wm)}, attempt={attempt+1}")
        break

# Spatial positions
np.random.seed(99)
user_pos   = np.random.rand(N_USERS, 2)
trader_pos = np.column_stack([
    np.random.rand(N_TRADERS) * 0.85 + 0.075,
    np.random.rand(N_TRADERS) * 0.18 - 0.22
])

# Build wave map
user_wave = {}
for w_idx, members in enumerate(best_wm):
    for u in members:
        user_wave[u] = w_idx

n_inf         = sum(len(w) for w in best_wm)
sentiment_val = n_inf / N_USERS


# ─────────────────────────────────────────────────────────────────────────────
# COLOUR SCHEME — white background
# ─────────────────────────────────────────────────────────────────────────────

# Panel A: light coral → crimson → dark red
scatter_cmap = LinearSegmentedColormap.from_list(
    'coral_red', ['#f4a6b8', '#d62b4b', '#7a0019'], N=256
)

# Panel B wave colours — vivid on white
wave_palette = [
    '#E6A817',   # wave 0 — seed (rich gold)
    '#E85D04',   # wave 1 — deep orange
    '#C1121F',   # wave 2 — crimson
    '#780000',   # wave 3 — dark red
    '#3D0000',   # wave 4+ — near black-red
]

def wave_color(w):
    return wave_palette[min(w, len(wave_palette) - 1)]


# ─────────────────────────────────────────────────────────────────────────────
# FIGURE LAYOUT
# ─────────────────────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(16, 7.5))
fig.patch.set_facecolor('white')

# Thin border around the whole figure
fig.patch.set_linewidth(1)


# ══════════════════════════════════════════════════════════════════════════════
# PANEL A — Fractal Propagation: Avalanche Duration vs. Size
# ══════════════════════════════════════════════════════════════════════════════
ax1 = fig.add_axes([0.06, 0.13, 0.40, 0.74])
ax1.set_facecolor('#fafafa')   # very light grey background — easy on eyes

log_d = np.log10(durations)
log_s = np.log10(sizes)

# Scatter — colour by combined size+duration "energy"
sc = ax1.scatter(durations, sizes,
                 c=log_s + log_d * 0.5,
                 cmap=scatter_cmap,
                 s=20, alpha=0.70, linewidths=0,
                 zorder=2)

# Power-law fit
slope, intercept, r_val, p_val, _ = sp_stats.linregress(log_d, log_s)
x_fit = np.linspace(durations.min(), durations.max(), 200)
y_fit = 10 ** (intercept + slope * np.log10(x_fit))
ax1.plot(x_fit, y_fit,
         color='#333333', linewidth=2.0, linestyle='--', alpha=0.75,
         zorder=3, label=f'Power-law fit  (slope ≈ {slope:.2f})')

ax1.set_xscale('log')
ax1.set_yscale('log')

# Spine & tick styling
for spine in ax1.spines.values():
    spine.set_color('#aaaaaa')
    spine.set_linewidth(0.8)
ax1.tick_params(colors='#333333', labelsize=9, which='both', length=4,
                direction='in')
ax1.set_xlabel("Duration  (number of cascade waves)", fontsize=10,
               color='#222222', labelpad=6)
ax1.set_ylabel("Avalanche Size  (traders selling)", fontsize=10,
               color='#222222', labelpad=6)

# Light grid
ax1.grid(True, which='both', color='#dddddd', linewidth=0.6, linestyle='-')
ax1.set_axisbelow(True)

# Title
ax1.set_title("Fractal Propagation: Avalanche Duration vs. Size",
              color='#111111', fontsize=11.5, fontweight='bold', pad=10)

# Stats annotation box
ann_text = (f"Slope ≈ {slope:.2f}   R² = {r_val**2:.2f}\n"
            f"n = {len(sizes)} runs  (avalanche ≥ 1)\n"
            "Larger crashes take longer to unfold")
ax1.text(0.03, 0.97, ann_text,
         transform=ax1.transAxes, ha='left', va='top',
         color='#222222', fontsize=8.5,
         bbox=dict(boxstyle='round,pad=0.5',
                   facecolor='white', edgecolor='#bbbbbb',
                   alpha=0.92))

ax1.legend(fontsize=8.5,
           facecolor='white', edgecolor='#bbbbbb',
           labelcolor='#222222', loc='lower right')


# ══════════════════════════════════════════════════════════════════════════════
# PANEL B — Anatomy of a Large Cascade
# ══════════════════════════════════════════════════════════════════════════════
ax2 = fig.add_axes([0.54, 0.13, 0.44, 0.74])
ax2.set_facecolor('#fafafa')

influenced_ids = set(user_wave.keys())
uninf_ids      = set(range(N_USERS)) - influenced_ids

# Uninfluenced users — small light grey dots
ux = user_pos[list(uninf_ids), 0]
uy = user_pos[list(uninf_ids), 1]
ax2.scatter(ux, uy,
            s=18, color='#cccccc', edgecolors='#aaaaaa',
            linewidths=0.4, zorder=1, alpha=0.9)

# Spread edges — thin coloured lines connecting wave parents to children
random.seed(42)   # reproducible edge layout
for w_idx in range(1, len(best_wm)):
    prev_wave = best_wm[w_idx - 1]
    curr_wave = best_wm[w_idx]
    col = wave_color(w_idx)
    for u in curr_wave:
        parent = random.choice(prev_wave)
        ax2.plot([user_pos[parent, 0], user_pos[u, 0]],
                 [user_pos[parent, 1], user_pos[u, 1]],
                 color=col, alpha=0.35, linewidth=1.0, zorder=2)

# Influenced users — coloured by wave
for u_id, w_idx in user_wave.items():
    col    = wave_color(w_idx)
    size   = 160 if w_idx == 0 else (70 if w_idx == 1 else 40)
    marker = '*'  if w_idx == 0 else 'o'
    ax2.scatter(user_pos[u_id, 0], user_pos[u_id, 1],
                s=size, c=col, marker=marker,
                edgecolors='white', linewidths=0.8,
                zorder=4, alpha=1.0)

# Traders — red squares = selling, light green = holding
sell_set = set(best_st)
for t_id in range(N_TRADERS):
    if t_id in sell_set:
        col, ec = '#C1121F', '#f28b82'
    else:
        col, ec = '#d8f3dc', '#74c69d'
    ax2.scatter(trader_pos[t_id, 0], trader_pos[t_id, 1],
                s=28, c=col, marker='s',
                edgecolors=ec, linewidths=0.5,
                zorder=3, alpha=0.95)

# Separator line
ax2.axhline(-0.05,
            color='#999999', linewidth=0.9, linestyle='--', alpha=0.7)
ax2.text(0.5, -0.07, "◀   Market traders   ▶",
         ha='center', va='top', color='#666666', fontsize=8.5,
         transform=ax2.get_xaxis_transform())

# Sentiment annotation with arrow
ax2.annotate(
    f"Sentiment = {n_inf}/{N_USERS} = {sentiment_val:.2f}\n"
    f"→  {len(best_st)} traders sell",
    xy=(0.50, -0.04), xycoords='data',
    xytext=(0.76, 0.32), textcoords='data',
    color='#5c4400', fontsize=8.5, fontweight='500',
    arrowprops=dict(arrowstyle='->', color='#E6A817', lw=1.5),
    bbox=dict(boxstyle='round,pad=0.45',
              facecolor='#fff8e1', edgecolor='#E6A817', alpha=0.95)
)

# Legend
legend_elements = [
    mlines.Line2D([0], [0], marker='*', color='none',
                  markerfacecolor='#E6A817', markeredgecolor='white',
                  markersize=12, label='Seed user (wave 0)', linestyle='None'),
    mlines.Line2D([0], [0], marker='o', color='none',
                  markerfacecolor='#E85D04', markeredgecolor='white',
                  markersize=7,  label='Wave 1',  linestyle='None'),
    mlines.Line2D([0], [0], marker='o', color='none',
                  markerfacecolor='#C1121F', markeredgecolor='white',
                  markersize=7,  label='Wave 2',  linestyle='None'),
    mlines.Line2D([0], [0], marker='o', color='none',
                  markerfacecolor='#780000', markeredgecolor='white',
                  markersize=7,  label='Wave 3+', linestyle='None'),
    mlines.Line2D([0], [0], marker='o', color='none',
                  markerfacecolor='#cccccc', markeredgecolor='#aaaaaa',
                  markersize=7,  label='Uninfluenced user', linestyle='None'),
    mlines.Line2D([0], [0], marker='s', color='none',
                  markerfacecolor='#C1121F', markeredgecolor='#f28b82',
                  markersize=7,  label='Trader selling', linestyle='None'),
    mlines.Line2D([0], [0], marker='s', color='none',
                  markerfacecolor='#d8f3dc', markeredgecolor='#74c69d',
                  markersize=7,  label='Trader holding', linestyle='None'),
]
ax2.legend(handles=legend_elements, fontsize=8.5,
           facecolor='white', edgecolor='#bbbbbb',
           labelcolor='#222222', loc='upper left',
           framealpha=0.95)

# Axis limits & spines
ax2.set_xlim(-0.02, 1.02)
ax2.set_ylim(-0.30, 1.02)
for spine in ax2.spines.values():
    spine.set_color('#aaaaaa')
    spine.set_linewidth(0.8)
ax2.tick_params(left=False, bottom=False,
                labelleft=False, labelbottom=False)

ax2.set_title(
    f"Anatomy of a Large Cascade  (avalanche = {best_av} traders)\n"
    f"Gold Star = Seed User  │  Waves = {len(best_wm)}"
    f"  │  Users reached = {n_inf}",
    color='#111111', fontsize=11, fontweight='bold', pad=10
)

# ── Overall figure title ──────────────────────────────────────────────────────
fig.text(0.5, 0.997,
         "Social Media–Driven Financial Panic — Cascade Structure & Dynamics",
         ha='center', va='top',
         color='#111111', fontsize=13, fontweight='bold')

# ── Thin divider between panels ───────────────────────────────────────────────
fig.add_artist(
    plt.Line2D([0.515, 0.515], [0.05, 0.97],
               transform=fig.transFigure,
               color='#dddddd', linewidth=1.0)
)

plt.savefig("/mnt/user-data/outputs/fig5_fractal_cascade_white.png",
            dpi=180, bbox_inches='tight',
            facecolor='white')
plt.close()
print("Saved: fig5_fractal_cascade_white.png")
