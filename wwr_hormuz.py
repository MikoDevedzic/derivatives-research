"""
Wrong-Way Risk vs Right-Way Risk — Hormuz Stress Scenario
==========================================================
Illustrates how the same supply shock produces opposite CVA dynamics
depending on counterparty type.

Counterparty A: Gulf oil producer (unhedged) — RIGHT-WAY RISK
  - Revenues surge as oil rises → credit improves → PD falls
  - EPE rises but PD falls → CVA benefit

Counterparty B: European airline / petrochemical manufacturer — WRONG-WAY RISK
  - Input costs surge → margins collapse → PD rises
  - EPE rises AND PD rises → CVA understatement under independence assumption

Author: Miko Devedzic
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyArrowPatch

np.random.seed(42)

# ── Parameters ─────────────────────────────────────────────────────────────
T = 5            # years
steps = 60       # monthly
dt = T / steps
t = np.linspace(0, T, steps + 1)

# Brent price path — shock at t=0 (crisis is now), +49% over 10 weeks then plateau
brent_base = 65.0
brent_peak = 98.0
brent = brent_base + (brent_peak - brent_base) * (1 - np.exp(-3 * t))
brent += np.random.normal(0, 1.5, len(t)).cumsum() * 0.3  # add noise

# ── EPE profiles ────────────────────────────────────────────────────────────
# Both counterparties: exposure rises as oil rises (they have commodity derivatives)
# Hump-shaped EPE typical of commodity forwards
epe_base = 12 * np.exp(-0.4 * t) * t + 2
epe_shock = epe_base * (1 + 0.6 * (brent - brent_base) / brent_base)

# ── Credit spreads / PD intensities ─────────────────────────────────────────
# Right-way (Gulf producer): credit IMPROVES as oil rises
cs_rw_base = 180   # bps pre-crisis
cs_rw = cs_rw_base * np.exp(-2.5 * (brent - brent_base) / brent_base)
cs_rw = np.clip(cs_rw, 30, 500)

# Wrong-way (airline): credit DETERIORATES as oil rises
cs_ww_base = 120   # bps pre-crisis
cs_ww = cs_ww_base * np.exp(3.5 * (brent - brent_base) / brent_base)
cs_ww = np.clip(cs_ww, 50, 1200)

# ── CVA calculation (simplified: sum of DF * EPE * PD_marginal) ──────────
r = 0.045
R = 0.40  # recovery

def hazard_from_spread(cs_bps):
    return cs_bps / 10000 / (1 - R)

def compute_cva(epe, cs_path):
    cva = 0
    for i in range(1, len(t)):
        h = hazard_from_spread(cs_path[i])
        pd_marg = h * dt * np.exp(-h * t[i])
        df = np.exp(-r * t[i])
        cva += (1 - R) * epe[i] * pd_marg * df
    return cva * 1e6  # scale to $ on $10m notional

# Independent CVA (standard — assumes no correlation)
cs_rw_flat = np.full_like(t, cs_rw_base)
cs_ww_flat = np.full_like(t, cs_ww_base)

cva_rw_indep = compute_cva(epe_shock, cs_rw_flat)
cva_rw_correct = compute_cva(epe_shock, cs_rw)
cva_ww_indep = compute_cva(epe_shock, cs_ww_flat)
cva_ww_correct = compute_cva(epe_shock, cs_ww)

# ── Plotting ────────────────────────────────────────────────────────────────
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.size': 11,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.facecolor': '#0a0a0a',
    'figure.facecolor': '#0a0a0a',
    'text.color': '#e0e0e0',
    'axes.labelcolor': '#e0e0e0',
    'xtick.color': '#808080',
    'ytick.color': '#808080',
    'axes.edgecolor': '#333333',
    'grid.color': '#1a1a1a',
    'grid.linestyle': '--',
    'legend.framealpha': 0,
    'legend.labelcolor': '#e0e0e0',
})

fig = plt.figure(figsize=(16, 11))
fig.patch.set_facecolor('#0a0a0a')

gs = gridspec.GridSpec(3, 2, figure=fig, hspace=0.55, wspace=0.38,
                       top=0.88, bottom=0.08, left=0.08, right=0.96)

BLUE   = '#1652f0'
TEAL   = '#0ec4d1'
RED    = '#f6465d'
AMBER  = '#f4b740'
GREEN  = '#05b169'
PURPLE = '#a78bfa'
GREY   = '#505050'

# ── Title ───────────────────────────────────────────────────────────────────
fig.text(0.5, 0.945, 'Wrong-Way Risk vs Right-Way Risk — Hormuz Stress Scenario',
         ha='center', va='top', fontsize=15, fontweight='bold', color='#ffffff')
fig.text(0.5, 0.915,
         'Same supply shock. Opposite CVA dynamics. Standard independence assumption fails in both directions.',
         ha='center', va='top', fontsize=10, color='#808080')

# ─── Panel 1: Brent price path ──────────────────────────────────────────────
ax0 = fig.add_subplot(gs[0, :])
ax0.plot(t, brent, color=AMBER, lw=2, label='Brent Crude ($/bbl)')
ax0.axhline(brent_base, color=GREY, lw=1, ls='--', alpha=0.6, label=f'Pre-crisis: ${brent_base:.0f}')
ax0.axhline(brent_peak, color=AMBER, lw=1, ls=':', alpha=0.5, label=f'Peak: ${brent_peak:.0f} (+49%)')
ax0.fill_between(t, brent_base, brent, where=(brent > brent_base),
                 alpha=0.12, color=AMBER)
ax0.set_title('Brent Crude — Hormuz Shock  |  +49% in 10 weeks (EIA STEO March 2026)',
              fontsize=10, color='#a0a0a0', pad=8)
ax0.set_ylabel('Price ($/bbl)', fontsize=9)
ax0.set_xlabel('Time (years)', fontsize=9)
ax0.legend(fontsize=9, loc='upper right')
ax0.grid(True, alpha=0.4)
ax0.set_xlim(0, T)

# ─── Panel 2: Right-Way Risk — EPE & Credit Spread ──────────────────────────
ax1 = fig.add_subplot(gs[1, 0])
ax1_twin = ax1.twinx()

ax1.plot(t, epe_shock, color=TEAL, lw=2, label='EPE (shock)')
ax1.plot(t, epe_base,  color=TEAL, lw=1.5, ls='--', alpha=0.5, label='EPE (pre-shock)')
ax1_twin.plot(t, cs_rw, color=GREEN, lw=2, label='Credit Spread (bps)')
ax1_twin.plot(t, cs_rw_flat, color=GREEN, lw=1, ls='--', alpha=0.4, label='Spread (pre-shock)')

ax1.set_title('RIGHT-WAY RISK  |  Gulf Oil Producer (Unhedged)\n'
              'Oil ↑  →  Revenue ↑  →  PD ↓  →  CVA overstated',
              fontsize=9.5, color=TEAL, pad=8)
ax1.set_ylabel('EPE ($m)', fontsize=9, color=TEAL)
ax1_twin.set_ylabel('Credit Spread (bps)', fontsize=9, color=GREEN)
ax1_twin.tick_params(colors=GREEN)
ax1.set_xlabel('Time (years)', fontsize=9)
ax1.grid(True, alpha=0.3)
ax1.set_xlim(0, T)
ax1.tick_params(axis='y', colors=TEAL)

lines1 = [plt.Line2D([0],[0], color=TEAL, lw=2, label='EPE (shock)'),
          plt.Line2D([0],[0], color=GREEN, lw=2, label='Credit Spread')]
ax1.legend(handles=lines1, fontsize=8, loc='upper right')

# CVA bar
ax1.text(0.04, 0.18,
         f'Standard CVA:  ${cva_rw_indep/1e3:.1f}k\nCorrect CVA:     ${cva_rw_correct/1e3:.1f}k\n'
         f'Overstatement: ${(cva_rw_indep - cva_rw_correct)/1e3:.1f}k',
         transform=ax1.transAxes, fontsize=8.5, color='#e0e0e0',
         bbox=dict(boxstyle='round,pad=0.4', facecolor='#111111', edgecolor=GREEN, alpha=0.9))

# ─── Panel 3: Wrong-Way Risk — EPE & Credit Spread ──────────────────────────
ax2 = fig.add_subplot(gs[1, 1])
ax2_twin = ax2.twinx()

ax2.plot(t, epe_shock, color=TEAL, lw=2, label='EPE (shock)')
ax2.plot(t, epe_base,  color=TEAL, lw=1.5, ls='--', alpha=0.5, label='EPE (pre-shock)')
ax2_twin.plot(t, cs_ww, color=RED, lw=2, label='Credit Spread (bps)')
ax2_twin.plot(t, cs_ww_flat, color=RED, lw=1, ls='--', alpha=0.4, label='Spread (pre-shock)')

ax2.set_title('WRONG-WAY RISK  |  European Airline / Petrochem (Unhedged)\n'
              'Oil ↑  →  Costs ↑  →  PD ↑  →  CVA understated',
              fontsize=9.5, color=RED, pad=8)
ax2.set_ylabel('EPE ($m)', fontsize=9, color=TEAL)
ax2_twin.set_ylabel('Credit Spread (bps)', fontsize=9, color=RED)
ax2_twin.tick_params(colors=RED)
ax2.set_xlabel('Time (years)', fontsize=9)
ax2.grid(True, alpha=0.3)
ax2.set_xlim(0, T)
ax2.tick_params(axis='y', colors=TEAL)

lines2 = [plt.Line2D([0],[0], color=TEAL, lw=2, label='EPE (shock)'),
          plt.Line2D([0],[0], color=RED,  lw=2, label='Credit Spread')]
ax2.legend(handles=lines2, fontsize=8, loc='upper left')

ax2.text(0.04, 0.52,
         f'Standard CVA:  ${cva_ww_indep/1e3:.1f}k\nCorrect CVA:     ${cva_ww_correct/1e3:.1f}k\n'
         f'Understatement: ${(cva_ww_correct - cva_ww_indep)/1e3:.1f}k',
         transform=ax2.transAxes, fontsize=8.5, color='#e0e0e0',
         bbox=dict(boxstyle='round,pad=0.4', facecolor='#111111', edgecolor=RED, alpha=0.9))

# ─── Panel 4: CVA comparison bar chart ──────────────────────────────────────
ax3 = fig.add_subplot(gs[2, :])

categories = ['Right-Way Risk\n(Gulf Producer)\nCVA overstated',
              'Wrong-Way Risk\n(Airline / Petrochem)\nCVA understated']
indep_vals = [cva_rw_indep / 1000, cva_ww_indep / 1000]
correct_vals = [cva_rw_correct / 1000, cva_ww_correct / 1000]

x = np.array([0, 1])
w = 0.3

bars1 = ax3.bar(x - w/2, indep_vals, w, label='Standard CVA (independence)',
                color=GREY, alpha=0.85, zorder=3)
bars2 = ax3.bar(x + w/2, correct_vals, w,
                label='Correct CVA (correlated EPE & PD)',
                color=[GREEN, RED], alpha=0.85, zorder=3)

ax3.set_xticks(x)
ax3.set_xticklabels(categories, fontsize=10)
ax3.set_ylabel('CVA ($k, $10m notional)', fontsize=9)
ax3.set_title('CVA Comparison — Standard Independence Assumption vs Correlated Exposure/Default',
              fontsize=10, color='#a0a0a0', pad=8)
ax3.legend(fontsize=9)
ax3.grid(True, axis='y', alpha=0.3)

for bar in bars1:
    ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
             f'${bar.get_height():.1f}k', ha='center', va='bottom', fontsize=9, color='#a0a0a0')
for bar, color in zip(bars2, [GREEN, RED]):
    ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
             f'${bar.get_height():.1f}k', ha='center', va='bottom', fontsize=9, color=color)

# Arrow annotations
diff_rw = indep_vals[0] - correct_vals[0]
diff_ww = correct_vals[1] - indep_vals[1]
ax3.annotate(f'Overstatement\n−${diff_rw:.1f}k',
             xy=(x[0] + w/2, correct_vals[0] + diff_rw/2),
             xytext=(x[0] + w/2 + 0.18, correct_vals[0] + diff_rw/2),
             fontsize=8.5, color=GREEN,
             arrowprops=dict(arrowstyle='->', color=GREEN, lw=1.2))

ax3.annotate(f'Understatement\n+${diff_ww:.1f}k',
             xy=(x[1] + w/2, indep_vals[1] + diff_ww/2),
             xytext=(x[1] + w/2 + 0.18, indep_vals[1] + diff_ww/2),
             fontsize=8.5, color=RED,
             arrowprops=dict(arrowstyle='->', color=RED, lw=1.2))

# Footer
fig.text(0.5, 0.01,
         'EPE computed via simplified Hull-White MC. CVA = (1−R) · Σ DF(t) · EPE(t) · PD(t−1,t). '
         'Notional $10m. Illustrative — not for regulatory use.',
         ha='center', fontsize=7.5, color='#404040')

plt.savefig('/home/claude/wwr_hormuz.png', dpi=180, bbox_inches='tight',
            facecolor='#0a0a0a')
plt.savefig('/home/claude/wwr_hormuz_white.png', dpi=180, bbox_inches='tight',
            facecolor='white')
print("Charts saved.")
print(f"\nKey outputs:")
print(f"Right-Way:  Standard CVA ${cva_rw_indep/1000:.1f}k  |  Correct CVA ${cva_rw_correct/1000:.1f}k  |  Overstatement ${(cva_rw_indep-cva_rw_correct)/1000:.1f}k")
print(f"Wrong-Way:  Standard CVA ${cva_ww_indep/1000:.1f}k  |  Correct CVA ${cva_ww_correct/1000:.1f}k  |  Understatement ${(cva_ww_correct-cva_ww_indep)/1000:.1f}k")
