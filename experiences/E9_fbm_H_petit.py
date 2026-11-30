"""E9 — fBm sans bruit quand H -> 0 : leaders des coefficients orthonormés d_{j,k}.

Question : quand H devient très petit (0.1, 0.01, 0.001, 0.0001), l'estimateur par leaders en L2
retrouve-t-il zeta(p) = pH et un spectre réduit au point (H, 1) ?
Référence : H = 0.3 (E1). Pas de bruit, pas de seuil.

Ce qui est testé (CR du 30 nov.) :
  - en L2, les leaders voient la régularité h + 1/2 >= 1/2 : la condition h_min > 0 du formalisme
    par leaders reste satisfaite même quand H -> 0 ;
  - la conversion zeta = zeta_d - p/2 n'est démontrée en général que pour p > 1/H (inégalité sinon) :
    quand H -> 0, c'est elle que l'on teste numériquement ;
  - le défaut d'initialisation de la DWT (échantillons au lieu de projections) pèse plus pour un signal rugueux.
Estimateur : d_{j,k} (L2), leaders jusqu'à j = 14, S(j,p) = (1/N_j) sum_k L^p, régression sur [6, 13],
  zeta_hat(p) = zeta_d_hat(p) - p/2 ; spectre de la médiane (forme paramétrique).

Usage :  python experiences/E9_fbm_H_petit.py [--refaire]
Sorties : resultats/E9_H*.npz, figures/E9_*.png
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from spectre.legendre import legendre_parametrique
from spectre.modeles.fbm import simuler_fbm
from spectre.multiechelle.leaders import leaders
from spectre.multiechelle.ondelettes import coefficients_ondelettes
from spectre.regression import estimer_zeta
from spectre.structure import log2_structure

# ---------------- paramètres ----------------
H_VALEURS = (0.3, 1e-1, 1e-2, 1e-3, 1e-4)
n = 2**15
R = 200
ONDELETTE = "db3"
J1, J2 = 6, 13
ECHELLES = list(range(3, 15))
P = np.round(np.arange(-5, 5.0001, 0.25), 2)
GRAINE = 20261130
COULEURS = ["#8a8a8a", "#1baf7a", "#2a78d6", "#e3a21a", "#d9534f"]

RACINE = Path(__file__).resolve().parents[1]
DOSSIER_RES, DOSSIER_FIG = RACINE / "resultats", RACINE / "figures"


def etiquette(H):
    return f"{H:g}"


# ---------------- simulation ----------------
def simuler(H):
    rng = np.random.default_rng([GRAINE, int(round(1e6 * H))])
    log2S = np.empty((R, len(ECHELLES), P.size))
    for r in range(R):
        d = coefficients_ondelettes(simuler_fbm(n, H, rng), ONDELETTE, normalisation="L2")
        js, log2S[r], _ = log2_structure(leaders(d), P, ECHELLES)
    zeta_d = np.array([estimer_zeta(js, log2S[r], J1, J2) for r in range(R)])
    return dict(H=H, js=js, p=P, log2S=log2S, zeta_d=zeta_d, zeta=zeta_d - P / 2)


def charger_ou_simuler(H, refaire):
    f = DOSSIER_RES / f"E9_H{etiquette(H)}.npz"
    if f.exists() and not refaire:
        return dict(np.load(f))
    print(f"Simulation H = {etiquette(H)} ({R} répétitions)...")
    res = simuler(H)
    DOSSIER_RES.mkdir(exist_ok=True)
    np.savez(f, **res)
    return res


# ---------------- figures ----------------
def fig_log2S_sur_p(tous):
    """Lignes : H ; colonnes : p. Moyenne de log2 S_d(j,p)/p (bande 5–95 %) et cible de pente -(H+1/2)
    (ordonnée ajustée sur [J1, J2] à pente imposée)."""
    p_choisis = (-3, -1, 1, 3)
    js = tous[0]["js"]
    sel = (js >= J1) & (js <= J2)
    fig, axes = plt.subplots(len(tous), len(p_choisis), figsize=(15, 2.9 * len(tous)), sharex=True)
    for i, res in enumerate(tous):
        H = float(res["H"])
        for k, v in enumerate(p_choisis):
            ax = axes[i, k]
            b = int(np.argmin(np.abs(P - v)))
            y = res["log2S"][:, :, b] / v
            moy = y.mean(axis=0)
            ax.axvspan(J1, J2, color="0.92")
            ax.fill_between(js, np.percentile(y, 5, 0), np.percentile(y, 95, 0), color=COULEURS[i], alpha=0.25, lw=0)
            ax.plot(js, moy, "o-", color=COULEURS[i], ms=3, lw=1.5)
            c = np.mean(moy[sel] + (H + 0.5) * js[sel])
            ax.plot(js, c - (H + 0.5) * js, "k--", lw=1)
            ax.grid(alpha=0.3)
            if i == 0: ax.set_title(rf"$p={v}$")
            if k == 0: ax.set_ylabel(rf"$H={etiquette(H)}$" + "\n" + r"$\log_2 S_d(j,p)/p$", fontsize=9)
            if i == len(tous) - 1: ax.set_xlabel(r"$j$")
    fig.suptitle(rf"E9 — fBm sans bruit, leaders des $d_{{j,k}}$, $n=2^{{15}}$, $R={R}$ ; tirets : pente cible $-(H+1/2)$ ; gris : $[{J1},{J2}]$")
    return fig


def fig_boites(tous):
    """zeta_hat(p) - pH selon H, pour quelques p."""
    p_choisis = (-5, -3, -1, 1, 3, 5)
    fig, axes = plt.subplots(1, len(p_choisis), figsize=(18, 4), sharey=True)
    for a, v in enumerate(p_choisis):
        ax = axes[a]
        b = int(np.argmin(np.abs(P - v)))
        err = [res["zeta"][:, b] - v * float(res["H"]) for res in tous]
        bp = ax.boxplot(err, widths=0.6, patch_artist=True, flierprops=dict(markersize=2, alpha=0.4))
        for box, coul in zip(bp["boxes"], COULEURS):
            box.set_facecolor(coul); box.set_alpha(0.6)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(range(1, len(tous) + 1), [etiquette(float(r["H"])) for r in tous], rotation=45)
        ax.set_xlabel(r"$H$"); ax.set_title(rf"$p={v}$"); ax.grid(alpha=0.3, axis="y")
    axes[0].set_ylabel(r"$\hat\zeta(p)-pH$")
    fig.suptitle(rf"E9 — erreur sur $\zeta$ quand $H\to0$, fBm sans bruit, $R={R}$, $j\in[{J1},{J2}]$")
    return fig


def fig_spectre_param(tous, n_indiv=40):
    """Spectre de la médiane, forme paramétrique ; croix : médiane et écarts interquartiles à p fixé.
    Abscisse : h - H (pour comparer les différents H sur un même axe)."""
    marques = (-4, -2, -1, 0, 1, 2, 4)
    fig, axes = plt.subplots(1, len(tous), figsize=(4 * len(tous), 3.8), sharex=True, sharey=True)
    for ax, res, coul in zip(axes, tous, COULEURS):
        H = float(res["H"])
        Z = res["zeta"]
        for zr in Z[:n_indiv]:
            hp, Dp = legendre_parametrique(P, zr)
            ax.plot(hp - H, Dp, color=coul, lw=0.6, alpha=0.2)
        hm, Dm = legendre_parametrique(P, np.median(Z, axis=0))
        ax.plot(hm - H, Dm, "k", lw=2)
        HD = np.array([legendre_parametrique(P, zr) for zr in Z])
        for v in marques:
            b = int(np.argmin(np.abs(P - v)))
            hq = np.percentile(HD[:, 0, b] - H, [25, 50, 75])
            Dq = np.percentile(HD[:, 1, b], [25, 50, 75])
            ax.errorbar(hq[1], Dq[1], xerr=[[hq[1] - hq[0]], [hq[2] - hq[1]]], yerr=[[Dq[1] - Dq[0]], [Dq[2] - Dq[1]]],
                        fmt="o", color="#d9534f", ms=3.5, capsize=2, lw=1)
            ax.annotate(f"{v:g}", (hq[1], Dq[1]), textcoords="offset points", xytext=(3, -9), fontsize=6.5, color="#d9534f")
        ax.plot([0], [1], "k*", ms=9)
        ax.set_title(rf"$H={etiquette(H)}$"); ax.set_xlabel(r"$h-H$"); ax.grid(alpha=0.3)
    axes[0].set_xlim(-0.55, 0.15); axes[0].set_ylim(0.7, 1.05); axes[0].set_ylabel(r"$\hat D$")
    fig.suptitle(rf"E9 — spectre de la médiane (paramétrique), fBm sans bruit ; étoile : théorie $(H,1)$ ; $R={R}$")
    return fig


def resume(tous):
    p_choisis = (-5, -3, -1, 1, 3, 5)
    print(f"\n=== E9 : médiane [écart interquartile] de zeta_hat(p) - pH ; translation a (ajustement zeta_hat - pH = a p + b) ===")
    print("H".ljust(10) + "".join(f"{'p=' + str(v):>16}" for v in p_choisis) + "        a")
    for res in tous:
        H = float(res["H"])
        ligne = etiquette(H).ljust(10)
        for v in p_choisis:
            b = int(np.argmin(np.abs(P - v)))
            q1, med, q3 = np.percentile(res["zeta"][:, b] - v * H, [25, 50, 75])
            ligne += f"{med:>+8.3f} [{q3 - q1:.3f}]".rjust(16)
        a = np.polyfit(P, np.median(res["zeta"], axis=0) - P * H, 1)[0]
        ligne += f"{a:>+9.3f}"
        print(ligne)


if __name__ == "__main__":
    refaire = "--refaire" in sys.argv
    DOSSIER_FIG.mkdir(exist_ok=True)
    tous = [charger_ou_simuler(H, refaire) for H in H_VALEURS]
    resume(tous)
    for nom, f in [("log2S_sur_p", fig_log2S_sur_p), ("boites", fig_boites), ("spectre_param", fig_spectre_param)]:
        fig = f(tous)
        fig.tight_layout()
        fig.savefig(DOSSIER_FIG / f"E9_{nom}.png", dpi=120)
        plt.close(fig)
    print(f"\nFigures écrites dans {DOSSIER_FIG}")
