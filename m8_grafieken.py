"""M8 figures in Nature style. usage: python plots.py <outdir>"""
import sys, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, AutoMinorLocator
from matplotlib import font_manager as fm

# Inter: modern neo-grotesque, close to the Helvetica-style sans Nature uses in figures
INTER = os.path.join(os.environ.get('LOCALAPPDATA', ''), 'Microsoft', 'Windows', 'Fonts', 'Inter-VariableFont_opsz,wght.ttf')
if os.path.exists(INTER):
    fm.fontManager.addfont(INTER)

OUT = sys.argv[1]
MM = 1 / 25.4
G = 9.81

# --- Nature-style defaults: sans serif 7 pt, thin lines, outward ticks, no top/right spines
plt.rcParams.update({
    'font.family': 'sans-serif', 'font.sans-serif': ['Inter', 'Helvetica', 'Arial', 'DejaVu Sans'],
    'mathtext.fontset': 'custom', 'mathtext.rm': 'Inter', 'mathtext.it': 'Inter:italic',
    'font.size': 7, 'axes.labelsize': 7, 'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5,
    'legend.fontsize': 6.5, 'axes.linewidth': 0.6,
    'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.minor.width': 0.4, 'ytick.minor.width': 0.4,
    'xtick.major.size': 3, 'ytick.major.size': 3, 'xtick.minor.size': 1.6, 'ytick.minor.size': 1.6,
    'xtick.direction': 'out', 'ytick.direction': 'out',
    'axes.spines.top': False, 'axes.spines.right': False,
    'legend.frameon': False, 'savefig.dpi': 600, 'pdf.fonttype': 42, 'svg.fonttype': 'none',
    'axes.unicode_minus': True,
})
BLUE = '#2F6EBA'     # meetpunten
BLACK = '#222222'    # beste lijn
GREY = '#9A9A9A'
RED = '#C0392B'      # verwachting BINAS

def comma(dec):
    return FuncFormatter(lambda v, _: (f'{v:.{dec}f}').replace('.', ',').replace('-', '−'))

def nl(x, d):
    return f'{x:.{d}f}'.replace('.', ',')

# --- data (tabel 1); 0,100 m weggelaten (timer gaf 0,0 ms)
h = np.array([0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
T = np.array([[171.4, 170.8, 172.2], [232.5, 216.2, 216.4], [261.6, 276.2, 261.8], [292.4, 292.4, 294.2],
              [307.5, 322.8, 322.1], [353.9, 353.2, 358.2], [367.9, 368.1, 368.3], [399.5, 399.5, 401.3],
              [413.8, 379.2, 413.9]])  # ms
tm = T.mean(axis=1) / 1000
t2 = tm ** 2
t2lo, t2hi = (T.min(axis=1) / 1000) ** 2, (T.max(axis=1) / 1000) ** 2

# least squares h = a t^2 + b with standard errors (LIJNSCH)
A = np.vstack([t2, np.ones_like(t2)]).T
(a, b), res, *_ = np.linalg.lstsq(A, h, rcond=None)
n = len(h); s2 = res[0] / (n - 2)
cov = s2 * np.linalg.inv(A.T @ A)
sa, sb = np.sqrt(np.diag(cov))
print(f'helling {a:.4f} ± {sa:.4f} m/s²   snijpunt {b:.4f} ± {sb:.4f} m   g = {2*a:.3f} ± {2*sa:.3f}')

# ---------------------------------------------------------------- Figuur 1
fig, ax = plt.subplots(figsize=(120 * MM, 78 * MM))
x = np.linspace(0, 0.18, 50)
ax.plot(x, G / 2 * x, ls=(0, (1, 1.6)), lw=1.0, color=RED,
        label=f'verwacht (BINAS): h = {nl(G/2, 3)}·t²')
ax.plot(x, a * x + b, lw=1.0, color=BLACK, label=f'beste lijn: h = {nl(a, 2)}·t² + {nl(b, 3)}')
# steilste / vlakste lijn: helling ± standaardfout, gedraaid om het zwaartepunt van de punten
xc, yc = t2.mean(), h.mean()
for k, sgn in enumerate((+1, -1)):
    ak = a + sgn * sa
    ax.plot(x, ak * (x - xc) + yc, lw=0.7, ls=(0, (4, 2.5)), color=GREY, zorder=2,
            label=f'steilste / vlakste lijn: helling {nl(a, 2)} ± {nl(sa, 2)} m/s²' if k == 0 else None)
    print('lijn', sgn, f'h = {ak:.4f} t2 + {yc - ak*xc:.4f}')
ax.errorbar(t2, h, xerr=[t2 - t2lo, t2hi - t2], fmt='o', ms=4.6, mfc=BLUE, mec='white', mew=0.5,
            ecolor=GREY, elinewidth=0.6, capsize=1.6, capthick=0.6, zorder=4,
            label='meetpunten (gemiddelde en bereik)')
ax.set_xlim(0, 0.18); ax.set_ylim(0, 1.1)
ax.set_xlabel('Kwadraat van de valtijd t² (s²)'); ax.set_ylabel('Valhoogte h (m)')
ax.xaxis.set_major_formatter(comma(2)); ax.yaxis.set_major_formatter(comma(1))
ax.xaxis.set_minor_locator(AutoMinorLocator(2)); ax.yaxis.set_minor_locator(AutoMinorLocator(2))
hd, lb = ax.get_legend_handles_labels()
order = [3, 1, 2, 0]
ax.legend([hd[i] for i in order], [lb[i] for i in order], loc='upper left', handlelength=2.2, borderaxespad=0.2)
fig.tight_layout(pad=0.4)
for ext in ('png', 'pdf', 'svg'):
    fig.savefig(os.path.join(OUT, f'figuur1.{ext}'))
plt.close(fig)

# ---------------------------------------------------------------- Figuur 2
texp = np.sqrt(2 * h / G) * 1000
diff = texp[:, None] - T                 # ms, verwacht min gemeten
fig, ax = plt.subplots(figsize=(120 * MM, 52 * MM))
ax.axhline(0, color=BLACK, lw=0.6, zorder=1)
off = np.array([-0.014, 0, 0.014])
for k in range(3):
    xx = h + off[k]
    ax.vlines(xx, 0, diff[:, k], color=GREY, lw=0.5, zorder=2)
    ax.scatter(xx, diff[:, k], s=13, color=BLUE, edgecolor='white', linewidth=0.5, zorder=3,
               )
ax.set_xlim(0.14, 1.06); ax.set_ylim(0, 80)
ax.set_xticks(h)
ax.xaxis.set_major_formatter(comma(1)); ax.yaxis.set_minor_locator(AutoMinorLocator(2))
ax.set_xlabel('Valhoogte h (m)'); ax.set_ylabel('t$_{\\mathrm{BINAS}}$ − t$_{\\mathrm{gemeten}}$ (ms)')
fig.tight_layout(pad=0.4)
for ext in ('png', 'pdf', 'svg'):
    fig.savefig(os.path.join(OUT, f'figuur2.{ext}'))
plt.close(fig)
print('mean diff', diff.mean(), 'min', diff.min(), 'max', diff.max())
