"""
SIMM Cryptocurrency Risk Weight Calibration
============================================
SIMM v2.8+2506 has no cryptocurrency risk class.
Crypto derivatives are either uncleared (no IM framework)
or mapped to the Commodity risk class — calibrated for crude
oil, not assets with 68–124% annualised volatility.

This script derives proposed SIMM-style risk weights for BTC,
ETH and altcoins using the standard SIMM methodology:
  RW = (σ_annual / √252) × √10 × 2.326  [10-day, 99% VaR]

Stress period adjustment per SIMM methodology:
  25% of the 4-year calibration window must come from a
  continuous period of significant stress specific to that
  risk class. For crypto: COVID crash (Q1 2020), LUNA
  collapse (Q2 2022), FTX (Q4 2022).

Reference: Federal Reserve FEDS Working Paper 2026-009
"Initial Margin for Crypto Currencies Risks in Uncleared Markets"
February 2026.

Author: Miko Devedzic
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

np.random.seed(42)

# ── Annualised volatility inputs ──────────────────────────────────────────────
# Approximate 4-year historical annualised volatility (Bloomberg / CoinMarketCap)
btc_vol  = 0.681   # Bitcoin
eth_vol  = 0.892   # Ethereum
alt_vol  = 1.241   # Altcoins (XRP, ADA representative)
stbl_vol = 0.008   # Stablecoins (USDC — pegged)
notional = 10_000_000
simm_rw_commodity = 0.22  # SIMM v2.8+2506 Commodity bucket (Bucket 2, crude)

def simm_rw(vol):
    """SIMM risk weight from annualised vol: 10-day 99% VaR scaling."""
    return vol / np.sqrt(252) * np.sqrt(10) * 2.326

# ── Quarterly volatility for stress period identification ─────────────────────
quarters = [
    'Q1 2020','Q2 2020','Q3 2020','Q4 2020',
    'Q1 2021','Q2 2021','Q3 2021','Q4 2021',
    'Q1 2022','Q2 2022','Q3 2022','Q4 2022',
    'Q1 2023','Q2 2023','Q3 2023','Q4 2023',
    'Q1 2024','Q2 2024','Q3 2024','Q4 2024',
]

btc_qvol = np.array([
    1.45, 0.72, 0.62, 0.95,   # 2020
    0.88, 1.12, 0.68, 0.72,   # 2021
    0.72, 0.95, 0.62, 1.35,   # 2022: LUNA + FTX
    0.62, 0.55, 0.48, 0.58,   # 2023
    0.68, 0.75, 0.62, 0.72,   # 2024
])

eth_qvol = np.array([
    1.62, 0.85, 0.75, 1.12,
    1.05, 1.35, 0.82, 0.88,
    0.88, 1.18, 0.75, 1.65,
    0.72, 0.68, 0.58, 0.72,
    0.82, 0.92, 0.75, 0.88,
])

# Top 25% of 20 quarters = 5 most volatile quarters
btc_stress_idx = np.argsort(btc_qvol)[-5:]
eth_stress_idx = np.argsort(eth_qvol)[-5:]

# Stress-adjusted RW: 75% base + 25% stress period vol
btc_stress_vol = np.mean(btc_qvol[btc_stress_idx])
eth_stress_vol = np.mean(eth_qvol[eth_stress_idx])
btc_rw_stressed = simm_rw(0.75 * btc_vol + 0.25 * btc_stress_vol)
eth_rw_stressed = simm_rw(0.75 * eth_vol + 0.25 * eth_stress_vol)
alt_rw_stressed = simm_rw(0.75 * alt_vol + 0.25 * alt_vol * 1.4)

# Simulated daily returns
days = 1500
btc_ret = np.random.normal(0, btc_vol/np.sqrt(252), days)
eth_ret = np.random.normal(0, eth_vol/np.sqrt(252), days)
alt_ret = np.random.normal(0, alt_vol/np.sqrt(252), days)

# ── Plot ──────────────────────────────────────────────────────────────────────
plt.rcParams.update({
    'font.family':'DejaVu Sans','font.size':11,
    'axes.spines.top':False,'axes.spines.right':False,
    'axes.facecolor':'#ffffff','figure.facecolor':'#ffffff',
    'text.color':'#1a1a1a','axes.labelcolor':'#1a1a1a',
    'xtick.color':'#555555','ytick.color':'#555555',
    'axes.edgecolor':'#cccccc','grid.color':'#eeeeee',
    'grid.linestyle':'--','legend.framealpha':0.9,
    'legend.edgecolor':'#cccccc',
})

AMBER='#f59e0b'; ORANGE='#f97316'; RED='#dc2626'
GREEN='#16a34a'; GREY='#9ca3af'

fig = plt.figure(figsize=(18, 15))
gs  = gridspec.GridSpec(3, 2, figure=fig, hspace=0.58, wspace=0.38,
                        top=0.90, bottom=0.07, left=0.07, right=0.97)

fig.text(0.5, 0.955, 'Cryptocurrency SIMM — Proposed Risk Weight Calibration',
         ha='center', fontsize=16, fontweight='bold', color='#111111')
fig.text(0.5, 0.928,
         'SIMM v2.8+2506 has no crypto risk class. Mapping crypto to Commodity (RW=22%) understates IM by 1.4x-2.6x.\n'
         'With stress period calibration (25% of window from stressed quarters), the gap widens further.\n'
         'Reference: Federal Reserve FEDS Working Paper 2026-009, February 2026.',
         ha='center', fontsize=10, color='#555555')

# Panel 1: Risk weights
ax0 = fig.add_subplot(gs[0, 0])
assets_rw = ['BTC','ETH','Altcoins\n(XRP/ADA)','Stablecoins\n(USDC)']
rw_base   = [simm_rw(btc_vol)*100, simm_rw(eth_vol)*100,
             simm_rw(alt_vol)*100, simm_rw(stbl_vol)*100]
rw_stress = [btc_rw_stressed*100, eth_rw_stressed*100,
             alt_rw_stressed*100, simm_rw(stbl_vol)*100]
cols_rw   = [AMBER, ORANGE, RED, GREEN]
x = np.arange(len(assets_rw)); w = 0.32
ax0.bar(x-w/2, rw_base,   w, color=cols_rw, alpha=0.85, label='Base calibration', zorder=3)
ax0.bar(x+w/2, rw_stress, w, color=cols_rw, alpha=0.45, label='With stress period (25%)',
        zorder=3, edgecolor=cols_rw, linewidth=1.5)
ax0.axhline(simm_rw_commodity*100, color=GREY, lw=2, ls='--',
            label='Current SIMM Commodity RW: 22%')
ax0.set_xticks(x); ax0.set_xticklabels(assets_rw, fontsize=10)
ax0.set_ylabel('SIMM Risk Weight (%)')
ax0.set_title('Proposed Risk Weights\nvs Current Commodity Bucket',
              fontsize=10, color='#555555', pad=8, fontweight='bold')
ax0.legend(fontsize=8.5); ax0.grid(True, axis='y', alpha=0.5)
for xi, rb, rs in zip(x, rw_base, rw_stress):
    ax0.text(xi-w/2, rb+0.5, f'{rb:.0f}%', ha='center', fontsize=9,
             fontweight='bold', color=cols_rw[int(xi)])
    if rs > simm_rw_commodity*100:
        ax0.text(xi+w/2, rs+0.5, f'{rs:.0f}%', ha='center', fontsize=9,
                 color=cols_rw[int(xi)])

# Panel 2: Return distributions
ax1 = fig.add_subplot(gs[0, 1])
bins = np.linspace(-0.30, 0.30, 80)
ax1.hist(btc_ret, bins=bins, alpha=0.6, color=AMBER,
         label=f'BTC  sigma={btc_vol*100:.0f}%/yr', density=True)
ax1.hist(eth_ret, bins=bins, alpha=0.5, color=ORANGE,
         label=f'ETH  sigma={eth_vol*100:.0f}%/yr', density=True)
ax1.hist(alt_ret, bins=bins, alpha=0.4, color=RED,
         label=f'Alts sigma={alt_vol*100:.0f}%/yr', density=True)
for ret, col, name in [(btc_ret,AMBER,'BTC'),(eth_ret,ORANGE,'ETH'),(alt_ret,RED,'Alt')]:
    p = np.percentile(ret, 1)
    ax1.axvline(p, color=col, lw=2, ls='--',
                label=f'{name} VaR(99%,1d): {p*100:.1f}%')
ax1.set_xlabel('Daily Return'); ax1.set_ylabel('Density')
ax1.set_title('Daily Return Distributions\n& 99th Percentile VaR (1-day)',
              fontsize=10, color='#555555', pad=8, fontweight='bold')
ax1.legend(fontsize=8, ncol=2); ax1.grid(True, alpha=0.4); ax1.set_xlim(-0.30, 0.30)

# Panel 3: Stress period identification
ax2 = fig.add_subplot(gs[1, :])
bar_colors_q = [RED if i in btc_stress_idx else AMBER for i in range(len(quarters))]
ax2.bar(quarters, btc_qvol*100, color=bar_colors_q, alpha=0.85, width=0.7, zorder=3)
ax2.bar(quarters, eth_qvol*100,
        color=[ORANGE if i in eth_stress_idx else '#fed7aa' for i in range(len(quarters))],
        alpha=0.4, width=0.7, zorder=2)
ax2.axhline(btc_vol*100, color=AMBER, lw=2, ls='--',
            label=f'BTC 4yr avg vol: {btc_vol*100:.0f}%')
ax2.axhline(eth_vol*100, color=ORANGE, lw=1.5, ls=':',
            label=f'ETH 4yr avg vol: {eth_vol*100:.0f}%')
ax2.set_ylabel('Annualised Volatility (%)')
ax2.set_title('BTC & ETH Quarterly Volatility — SIMM Stress Period Identification  |  '
              'Red = top 25% stress quarters\n'
              'Key events: COVID crash (Q1 2020)  x  LUNA collapse (Q2 2022)  x  FTX (Q4 2022)',
              fontsize=10, color='#555555', pad=8, fontweight='bold')
ax2.legend(fontsize=9); ax2.grid(True, axis='y', alpha=0.4)
plt.setp(ax2.get_xticklabels(), rotation=45, ha='right', fontsize=8.5)
for q, label in [('Q1 2020','COVID\ncrash'),('Q2 2022','LUNA\ncollapse'),('Q4 2022','FTX')]:
    idx = quarters.index(q)
    ax2.text(idx, btc_qvol[idx]*100+3, label, ha='center',
             fontsize=7.5, color=RED, fontweight='bold')
for idx in btc_stress_idx:
    ax2.axvspan(idx-0.45, idx+0.45, alpha=0.08, color=RED, zorder=0)

# Panel 4: IM gap
ax3 = fig.add_subplot(gs[2, :])
curr_im   = [notional*simm_rw_commodity/1e6]*3
base_im   = [notional*simm_rw(btc_vol)/1e6,
             notional*simm_rw(eth_vol)/1e6,
             notional*simm_rw(alt_vol)/1e6]
stress_im = [notional*btc_rw_stressed/1e6,
             notional*eth_rw_stressed/1e6,
             notional*alt_rw_stressed/1e6]
x3 = np.array([0.0,1.0,2.0]); w3 = 0.25
ax3.bar(x3-w3, curr_im,   w3, label='Current IM — Commodity (RW=22%)',
        color=GREY, alpha=0.85, zorder=3)
ax3.bar(x3,    base_im,   w3, label='Proposed — Base calibration',
        color=[AMBER,ORANGE,RED], alpha=0.85, zorder=3)
ax3.bar(x3+w3, stress_im, w3, label='Proposed — With stress period (25%)',
        color=[AMBER,ORANGE,RED], alpha=0.45, zorder=3,
        edgecolor=[AMBER,ORANGE,RED], linewidth=1.5)
ax3.set_xticks(x3)
ax3.set_xticklabels(['BTC\n(Bitcoin)','ETH\n(Ethereum)','Altcoins\n(XRP/ADA)'], fontsize=12)
ax3.set_ylabel('Initial Margin ($m, $10m notional)')
ax3.set_title('IM Gap — Current Commodity Bucket vs Proposed Crypto Risk Class\n'
              '$10m Notional Bilateral OTC Derivative',
              fontsize=10, color='#555555', pad=8, fontweight='bold')
ax3.legend(fontsize=9); ax3.grid(True, axis='y', alpha=0.4)
for bar in ax3.patches[:3]:
    ax3.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.04,
             f'${bar.get_height():.2f}m', ha='center', fontsize=9, color='#555555')
for patches, cols, ims in [(ax3.patches[3:6],[AMBER,ORANGE,RED],base_im),
                            (ax3.patches[6:9],[AMBER,ORANGE,RED],stress_im)]:
    for bar, col, im in zip(patches, cols, ims):
        mult = im / (notional*simm_rw_commodity/1e6)
        ax3.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.04,
                 f'${bar.get_height():.2f}m', ha='center', fontsize=9,
                 color=col, fontweight='bold')
        ax3.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.30,
                 f'{mult:.1f}x', ha='center', fontsize=10,
                 color=col, fontweight='bold')

fig.text(0.5, 0.01,
         'RW = (sigma_annual/sqrt(252)) x sqrt(10) x 2.326 (SIMM 10-day 99% VaR methodology). '
         'Stress-adjusted RW: 75% base vol + 25% stress period vol. '
         'Illustrative only -- not for regulatory use. Reference: Fed FEDS 2026-009.',
         ha='center', fontsize=7.5, color='#aaaaaa')

plt.savefig('simm_crypto_calibration.png', dpi=180, bbox_inches='tight', facecolor='white')
print("Saved: simm_crypto_calibration.png")

print("\nSummary:")
for a, bv, sv in zip(['BTC','ETH','Altcoins'],
                     [simm_rw(btc_vol),simm_rw(eth_vol),simm_rw(alt_vol)],
                     [btc_rw_stressed,eth_rw_stressed,alt_rw_stressed]):
    print(f"  {a}: Base RW={bv*100:.0f}%  Stress RW={sv*100:.0f}%  "
          f"Base IM=${notional*bv/1e6:.2f}m  Stress IM=${notional*sv/1e6:.2f}m")
