"""
3_KarlWeierstrass_NEXT1_2a3b — POGODNI deo iz 1_KarlWeierstrass_v2.py
Aparat 2a: Brownovo kretanje  +  Test 3b: Autokorelacija (ACF)

Self-contained:
  - KORAK 1: ucitavanje 4624 izvlacenja i izgradnja f(t) = lex-indeks
  - KORAK 2a: Brown inkrementi (priprema)
  - KORAK 2a3b: ACF nad centriranim Brown inkrementima,
                ACF nad Brown-putanjom kao kontrola,
                Ljung-Box i shuffled max|ACF| referenca

Output:
  3_KarlWeierstrass_NEXT1_2a3b.png
  3_KarlWeierstrass_NEXT1_2a3b.txt
"""

import csv
import math
import os
import time
from datetime import timedelta

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats


T0 = time.time()

CSV_DRAWS = "/Users/4c/Desktop/GHQ/data/loto7_4624_k43.csv"

HERE = os.path.dirname(os.path.abspath(__file__))
PNG_PATH = os.path.join(HERE, "3_KarlWeierstrass_NEXT1_2a3b.png")
TXT_PATH = os.path.join(HERE, "3_KarlWeierstrass_NEXT1_2a3b.txt")

N_MAX = 39
K_PICK = 7
TOTAL_COMBOS = math.comb(N_MAX, K_PICK)


# ─── helperi (samo oni potrebni za 2a + 2a3b) ────────────────────────
def read_loto_csv(path):
    rows = []
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        for row in reader:
            if len(row) < K_PICK:
                continue
            try:
                nums = tuple(sorted(int(x) for x in row[:K_PICK]))
            except ValueError:
                continue
            if len(nums) == K_PICK and len(set(nums)) == K_PICK:
                rows.append(nums)
    return rows


def lex_rank_1based(combo, n=N_MAX, k=K_PICK):
    """1-based lex indeks (poklapa se sa rednim brojem u kombinacije_39C7.csv)."""
    combo = tuple(sorted(combo))
    rank0 = 0
    prev = 0
    for i, value in enumerate(combo):
        remaining = k - i - 1
        for candidate in range(prev + 1, value):
            rank0 += math.comb(n - candidate, remaining)
        prev = value
    return rank0 + 1


def autocorr_values(series, max_lag=60):
    """ACF za lagove 0..max_lag."""
    x = np.asarray(series, dtype=float)
    x = x - x.mean()
    denom = float(np.dot(x, x))
    vals = []
    for lag in range(max_lag + 1):
        if lag == 0:
            vals.append(1.0)
        else:
            vals.append(float(np.dot(x[:-lag], x[lag:]) / denom))
    return np.asarray(vals, dtype=float)


def ljung_box_approx(acf_vals, n, h):
    """Ljung-Box Q aproksimacija za prvih h ACF lagova."""
    lags = np.arange(1, h + 1, dtype=float)
    q = n * (n + 2) * float(np.sum((acf_vals[1:h + 1] ** 2) / (n - lags)))
    p = float(stats.chi2.sf(q, h))
    return float(q), p


# ─── KORAK 1: f(t) = lex-indeks ──────────────────────────────────────
draws = read_loto_csv(CSV_DRAWS)
N = len(draws)
lex_idx = np.array([lex_rank_1based(c) for c in draws], dtype=np.float64)

print()
print("3_KarlWeierstrass_NEXT1_2a3b — KORAK 1: formiranje krive f(t)")
print(f"  CSV:                  {CSV_DRAWS}")
print(f"  Ucitano izvlacenja:    {N}")
print(f"  C(39,7):              {TOTAL_COMBOS:,}")
print()

with open(TXT_PATH, "w", encoding="utf-8") as f:
    f.write("3_KarlWeierstrass_NEXT1_2a3b — Brownovo kretanje + ACF (POGODNO)\n")
    f.write("=" * 60 + "\n\n")
    f.write("KORAK 1: Weierstrass-ova funkcija nad svih izvucenih kombinacija\n\n")
    f.write(f"  CSV izvucenih:        {CSV_DRAWS}\n")
    f.write(f"  Ucitano izvlacenja:    {N}\n")
    f.write(f"  C(39,7):              {TOTAL_COMBOS:,}\n")
    f.write("  f(t) = lex-indeks izvucene kombinacije u skupu svih 39C7\n\n")


# ─── KORAK 2a: priprema Brown inkremenata (samo ono sto 2a3b koristi) ─
incr = np.diff(lex_idx)
brown_incr_centered = incr - incr.mean()
brown_path = np.cumsum(brown_incr_centered)


# ─── KORAK 2a3b: ACF nad Brown inkrementima ──────────────────────────
T0_2A3B = time.time()

acf_max_lag = 60
acf_lags = np.arange(0, acf_max_lag + 1)
acf_brown_incr = autocorr_values(brown_incr_centered, acf_max_lag)
acf_brown_path = autocorr_values(brown_path, acf_max_lag)
acf_band = 1.96 / np.sqrt(len(brown_incr_centered))

acf_incr_lags = acf_brown_incr[1:]
max_abs_acf_incr = float(np.max(np.abs(acf_incr_lags)))
sig_lag_count = int(np.sum(np.abs(acf_incr_lags) > acf_band))
top_acf_idx = np.argsort(np.abs(acf_incr_lags))[-10:][::-1] + 1
top_acf_pairs = [(int(lag), float(acf_brown_incr[lag])) for lag in top_acf_idx]

lb_h = 20
lb_q, lb_p = ljung_box_approx(acf_brown_incr, len(brown_incr_centered), lb_h)

rng_2a3b = np.random.default_rng(43)
acf_shuffle_runs = 200
shuffle_max_abs_acf = []
for _ in range(acf_shuffle_runs):
    shuffled = rng_2a3b.permutation(brown_incr_centered)
    shuffled_acf = autocorr_values(shuffled, acf_max_lag)
    shuffle_max_abs_acf.append(float(np.max(np.abs(shuffled_acf[1:]))))
shuffle_max_abs_acf = np.asarray(shuffle_max_abs_acf, dtype=float)
shuffle_acf_mean = float(shuffle_max_abs_acf.mean())
shuffle_acf_std = float(shuffle_max_abs_acf.std(ddof=1))
shuffle_acf_p = float(np.mean(shuffle_max_abs_acf >= max_abs_acf_incr))
shuffle_acf_z = (max_abs_acf_incr - shuffle_acf_mean) / (shuffle_acf_std + 1e-12)

if lb_p <= 0.05 or shuffle_acf_p <= 0.05:
    acf_note = "postoji ACF signal iznad Brown/white-noise reference"
else:
    acf_note = "nema jak ACF signal iznad Brown/white-noise reference"

print()
print("KORAK 2a3b: Aparat 2a Brownovo kretanje + Test 3b Autokorelacija (ACF)")
print(f"  max |ACF(dX)| lag 1..{acf_max_lag}: {max_abs_acf_incr:.4f}")
print(f"  95% band: +/-{acf_band:.4f}   znacajnih lagova: {sig_lag_count}/{acf_max_lag}")
print(f"  Ljung-Box aproks. h={lb_h}: Q={lb_q:.2f}  p={lb_p:.4f}")
print(f"  shuffled max|ACF|: mean={shuffle_acf_mean:.4f} std={shuffle_acf_std:.4f} "
      f"z={shuffle_acf_z:.2f} p={shuffle_acf_p:.4f}")
print(f"  ⇒ {acf_note}")
print()

fig2a3b, ax2a3b = plt.subplots(1, 3, figsize=(16, 5))
fig2a3b.suptitle("KORAK 2a3b: Brownovo kretanje + ACF test  (POGODNO)",
                 fontsize=13, fontweight="bold")

ax2a3b[0].bar(acf_lags[1:], acf_brown_incr[1:], width=0.8, color="darkorange")
ax2a3b[0].axhline(acf_band, color="crimson", linestyle="--", linewidth=1.2)
ax2a3b[0].axhline(-acf_band, color="crimson", linestyle="--", linewidth=1.2)
ax2a3b[0].axhline(0, color="black", linewidth=0.6)
ax2a3b[0].set_title("ACF centriranih Brown inkremenata")
ax2a3b[0].set_xlabel("lag")
ax2a3b[0].set_ylabel("ACF")

ax2a3b[1].bar(acf_lags[1:], acf_brown_path[1:], width=0.8, color="steelblue")
ax2a3b[1].axhline(acf_band, color="crimson", linestyle="--", linewidth=1.2)
ax2a3b[1].axhline(-acf_band, color="crimson", linestyle="--", linewidth=1.2)
ax2a3b[1].axhline(0, color="black", linewidth=0.6)
ax2a3b[1].set_title("Kontrola: ACF Brown-putanje")
ax2a3b[1].set_xlabel("lag")
ax2a3b[1].set_ylabel("ACF")

ax2a3b[2].hist(shuffle_max_abs_acf, bins=24, color="lightgray", edgecolor="white")
ax2a3b[2].axvline(max_abs_acf_incr, color="crimson", linewidth=2,
                  label=f"observed={max_abs_acf_incr:.3f}")
ax2a3b[2].axvline(shuffle_acf_mean, color="black", linestyle="--",
                  label=f"shuffle mean={shuffle_acf_mean:.3f}")
ax2a3b[2].set_title("Shuffled max |ACF| referenca")
ax2a3b[2].set_xlabel("max |ACF|")
ax2a3b[2].set_ylabel("broj")
ax2a3b[2].legend(fontsize=8)

for a in ax2a3b:
    a.spines["top"].set_visible(False)
    a.spines["right"].set_visible(False)
    a.grid(True, alpha=0.2)

fig2a3b.tight_layout()
fig2a3b.savefig(PNG_PATH, dpi=150, bbox_inches="tight")
plt.show()

with open(TXT_PATH, "a", encoding="utf-8") as f:
    f.write("\n")
    f.write("=" * 60 + "\n")
    f.write("KORAK 2a3b: Aparat 2a Brownovo kretanje + Test 3b Autokorelacija (ACF)\n")
    f.write("=" * 60 + "\n\n")
    f.write(f"  PNG:                  {PNG_PATH}\n\n")
    f.write("ACF nad centriranim Brown inkrementima:\n")
    f.write(f"  max lag               = {acf_max_lag}\n")
    f.write(f"  95% band              = +/-{acf_band:.6f}\n")
    f.write(f"  max |ACF|             = {max_abs_acf_incr:.6f}\n")
    f.write(f"  znacajnih lagova      = {sig_lag_count}/{acf_max_lag}\n")
    f.write(f"  Ljung-Box h           = {lb_h}\n")
    f.write(f"  Ljung-Box Q           = {lb_q:.6f}\n")
    f.write(f"  Ljung-Box p           = {lb_p:.6f}\n\n")
    f.write("Shuffled max |ACF| referenca:\n")
    f.write(f"  runs                  = {acf_shuffle_runs}\n")
    f.write(f"  mean                  = {shuffle_acf_mean:.6f}\n")
    f.write(f"  std                   = {shuffle_acf_std:.6f}\n")
    f.write(f"  z                     = {shuffle_acf_z:.6f}\n")
    f.write(f"  p(shuffled >= obs)    = {shuffle_acf_p:.6f}\n")
    f.write(f"  interpret.            = {acf_note}\n\n")
    f.write("Top 10 ACF lagova po apsolutnoj vrednosti:\n")
    f.write(f"  {'lag':<8}{'ACF':>16}\n")
    for lag, val in top_acf_pairs:
        f.write(f"  {lag:<8}{val:>16,.8f}\n")
    f.write("\n")

    elapsed_2a3b = time.time() - T0_2A3B
    f.write(f"Vreme KORAKA 2a3b: {timedelta(seconds=int(elapsed_2a3b))} ({elapsed_2a3b:.1f} s)\n")
    f.write(f"Ukupno vreme:       {timedelta(seconds=int(time.time()-T0))} ({time.time()-T0:.1f} s)\n")

print(f"PNG saved → {PNG_PATH}")
print(f"TXT saved → {TXT_PATH}")
print(f"Vreme KORAKA 2a3b: {timedelta(seconds=int(time.time()-T0_2A3B))} "
      f"({time.time()-T0_2A3B:.1f} s)")
print(f"Ukupno vreme:      {timedelta(seconds=int(time.time()-T0))} "
      f"({time.time()-T0:.1f} s)")
print()
print("KRAJ 3_KarlWeierstrass_NEXT1_2a3b.")
print()

"""
3_KarlWeierstrass_NEXT1_2a3b — KORAK 1: formiranje krive f(t)
  CSV:                  /data/loto7_4624_k43.csv
  Ucitano izvlacenja:   4624
  C(39,7):              15,380,937


KORAK 2a3b: Aparat 2a Brownovo kretanje + Test 3b Autokorelacija (ACF)
  max |ACF(dX)| lag 1..60: 0.5019
  95% band: +/-0.0288   znacajnih lagova: 9/60
  Ljung-Box aproks. h=20: Q=1187.84  p=0.0000
  shuffled max|ACF|: mean=0.0373 std=0.0052 z=88.77 p=0.0000
  ⇒ postoji ACF signal iznad Brown/white-noise reference

PNG saved → /3_KarlWeierstrass_NEXT1_2a3b.png
TXT saved → /3_KarlWeierstrass_NEXT1_2a3b.txt
Vreme KORAKA 2a3b: 0:00:29 (29.6 s)
Ukupno vreme:      0:00:29 (29.6 s)

KRAJ 3_KarlWeierstrass_NEXT1_2a3b.
"""

###############   PREDIKCIJA 1  ###############################

"""
NEXT1 (2a3b, ACF) — AR(1) inkremenata: ρ·dX_last → kandidat lex.
"""


def lex_unrank_1based(rank, n=N_MAX, k=K_PICK):
    """Vracanje 1-based lex indeksa u Loto 7/39 kombinaciju."""
    rank0 = int(rank) - 1
    combo = []
    prev = 0
    for i in range(k):
        remaining = k - i - 1
        for candidate in range(prev + 1, n + 1):
            count = math.comb(n - candidate, remaining)
            if rank0 >= count:
                rank0 -= count
            else:
                combo.append(candidate)
                prev = candidate
                break
    return tuple(combo)


T0_PRED1 = time.time()

# AR(1) nad centriranim inkrementima: dXc[t+1] ~= rho1 * dXc[t]
rho1 = float(acf_brown_incr[1])
last_lex = float(lex_idx[-1])
last_incr = float(incr[-1])
mean_incr = float(incr.mean())
last_centered_incr = float(brown_incr_centered[-1])
pred_centered_incr = rho1 * last_centered_incr
pred_incr = mean_incr + pred_centered_incr
pred_lex_float = last_lex + pred_incr
pred_lex = int(np.clip(round(pred_lex_float), 1, TOTAL_COMBOS))
pred_combo = lex_unrank_1based(pred_lex)

# Sirina oko AR(1) prognoze: rezidualna sigma modela.
ar_x = brown_incr_centered[:-1]
ar_y = brown_incr_centered[1:]
ar_resid = ar_y - rho1 * ar_x
ar_resid_std = float(ar_resid.std(ddof=1))
z_grid = [-1.28, -0.84, -0.43, 0.0, 0.43, 0.84, 1.28]
candidate_rows = []
seen_lex = set()
for z in z_grid:
    cand_lex = int(np.clip(round(pred_lex_float + z * ar_resid_std), 1, TOTAL_COMBOS))
    if cand_lex in seen_lex:
        continue
    seen_lex.add(cand_lex)
    candidate_rows.append((z, cand_lex, lex_unrank_1based(cand_lex)))

print()
print("PREDIKCIJA 1 — NEXT1 / 2a3b / ACF / AR(1) inkremenata")
print(f"  rho lag-1 ACF          = {rho1:.8f}")
print(f"  zadnji lex             = {int(last_lex):,}")
print(f"  zadnji inkrement       = {last_incr:,.2f}")
print(f"  pred. inkrement        = {pred_incr:,.2f}")
print(f"  pred. lex              = {pred_lex:,}")
print(f"  pred. kombinacija      = {pred_combo}")
print("  kandidati oko AR(1) prognoze:")
for z, cand_lex, combo in candidate_rows:
    print(f"    z={z:>5.2f}  lex={cand_lex:>10,}  combo={combo}")
print()

with open(TXT_PATH, "a", encoding="utf-8") as f:
    f.write("\n")
    f.write("=" * 60 + "\n")
    f.write("PREDIKCIJA 1: NEXT1 / 2a3b / ACF / AR(1) inkremenata\n")
    f.write("=" * 60 + "\n\n")
    f.write("Model:\n")
    f.write("  dXc[t+1] ~= rho1 * dXc[t]\n")
    f.write("  dXc = dX - mean(dX)\n")
    f.write("  lex_next = zadnji_lex + mean(dX) + rho1 * zadnji_dXc\n\n")
    f.write("Parametri:\n")
    f.write(f"  rho lag-1 ACF          = {rho1:.8f}\n")
    f.write(f"  mean(dX)               = {mean_incr:,.8f}\n")
    f.write(f"  zadnji lex             = {int(last_lex):,}\n")
    f.write(f"  zadnji inkrement       = {last_incr:,.8f}\n")
    f.write(f"  zadnji centrirani dX   = {last_centered_incr:,.8f}\n")
    f.write(f"  pred. centrirani dX    = {pred_centered_incr:,.8f}\n")
    f.write(f"  pred. inkrement        = {pred_incr:,.8f}\n")
    f.write(f"  AR rezidual std        = {ar_resid_std:,.8f}\n\n")
    f.write("Glavna prognoza:\n")
    f.write(f"  pred. lex float        = {pred_lex_float:,.8f}\n")
    f.write(f"  pred. lex              = {pred_lex:,}\n")
    f.write(f"  pred. kombinacija      = {pred_combo}\n\n")
    f.write("Kandidati oko AR(1) prognoze:\n")
    f.write(f"  {'z':>8}{'lex':>14}  kombinacija\n")
    for z, cand_lex, combo in candidate_rows:
        f.write(f"  {z:>8.2f}{cand_lex:>14,}  {combo}\n")
    f.write("\n")
    elapsed_pred1 = time.time() - T0_PRED1
    f.write(f"Vreme PREDIKCIJE 1: {timedelta(seconds=int(elapsed_pred1))} ({elapsed_pred1:.1f} s)\n")

print(f"TXT updated → {TXT_PATH}")
print(f"Vreme PREDIKCIJE 1: {timedelta(seconds=int(time.time()-T0_PRED1))} "
      f"({time.time()-T0_PRED1:.1f} s)")
print()


"""
AR(1) model nad centriranim inkrementima: dXc[t+1] = rho1 * dXc[t]
predikciju sledećeg lex indeksa
vraćanje lex indeksa u Loto 7/39 kombinaciju
listu kandidata oko prognoze preko rezidualne širine modela
append u isti 3_KarlWeierstrass_NEXT1_2a3b.txt
"""


"""
3_KarlWeierstrass_NEXT1_2a3b — KORAK 1: formiranje krive f(t)
  CSV:                  /data/loto7_4624_k43.csv
  Ucitano izvlacenja:   4624
  C(39,7):              15,380,937


KORAK 2a3b: Aparat 2a Brownovo kretanje + Test 3b Autokorelacija (ACF)
  max |ACF(dX)| lag 1..60: 0.5019
  95% band: +/-0.0288   znacajnih lagova: 9/60
  Ljung-Box aproks. h=20: Q=1187.84  p=0.0000
  shuffled max|ACF|: mean=0.0373 std=0.0052 z=88.77 p=0.0000
  ⇒ postoji ACF signal iznad Brown/white-noise reference

PNG saved → /3_KarlWeierstrass_NEXT1_2a3b.png
TXT saved → /3_KarlWeierstrass_NEXT1_2a3b.txt
Vreme KORAKA 2a3b: 0:00:04 (4.3 s)
Ukupno vreme:      0:00:04 (4.3 s)

KRAJ 3_KarlWeierstrass_NEXT1_2a3b.


PREDIKCIJA 1 — NEXT1 / 2a3b / ACF / AR(1) inkremenata
  rho lag-1 ACF          = -0.50189288
  zadnji lex             = 513,114
  zadnji inkrement       = -2,143,496.00
  pred. inkrement        = 1,072,796.69
  pred. lex              = 1,585,911
  pred. kombinacija      = (1, 6, 13, 24, 31, 37, 39)
  kandidati oko AR(1) prognoze:
    z=-1.28  lex=         1  combo=(1, 2, 3, 4, 5, 6, 7)
    z= 0.00  lex= 1,585,911  combo=(1, 6, 13, 24, 31, 37, 39)
    z= 0.43  lex= 3,920,527  combo=(2, 6, 14, 20, 25, 38, 39)
    z= 0.84  lex= 6,146,557  combo=(3, 8, 9, 17, 23, 30, 37)
    z= 1.28  lex= 8,535,468  combo=(4, 16, 19, 20, 23, 28, 32)

TXT updated → /3_KarlWeierstrass_NEXT1_2a3b.txt
Vreme PREDIKCIJE 1: 0:00:00 (0.0 s)
"""
