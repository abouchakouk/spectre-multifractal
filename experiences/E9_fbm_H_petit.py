"""E9 — fBm sans bruit quand H -> 0 : leaders des coefficients orthonormés d_{j,k}.

Question : quand H devient très petit (0.1, 0.01, 0.001, 0.0001), l'estimateur par leaders en L2
retrouve-t-il zeta(p) = pH et un spectre réduit au point (H, 1) ? Si non, pourquoi ?
Référence : H = 0.3 (E1). Pas de bruit, pas de seuil.

Trois modèles, mêmes leaders, même régression :
  (a) « échantillonné » : x_i = B_H(i/n), DWT des échantillons (ce que l'on fait d'habitude) ;
  (b) « dans la base »  : d_{j,k} = s_j Z_{j,k}, Z i.i.d. N(0,1), avec s_j^2 = variance VRAIE (non repliée)
      des coefficients à l'échelle j (spectre.repliement) : même niveau par échelle, sans échantillonnage.
  (c) « base + repli » : comme (b) mais s_j^2 = variance TOTALE (vraie + repliée), toujours indépendants.
Si (b) est sans biais et (a) biaisé, le biais vient de l'échantillonnage, pas des leaders.
Si (c) reproduit (a), le NIVEAU de variance replié suffit à l'expliquer (les corrélations ne jouent pas).

Prédiction théorique (spectre.repliement, densité de Sinai du fGn) : la variance des coefficients du fBm
échantillonné est la somme d'une part vraie (~ 2^{-j(2H+1)}) et d'une part repliée (échelles plus fines
que 1/n), qui devient plate en j quand H -> 0. j_c = première échelle où la part repliée dépasse la vraie.

Estimateur : leaders jusqu'à j = 14, S(j,p) = (1/N_j) sum_k L^p, régression sur [6, 13],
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
from spectre.multiechelle.base import Multiechelle
from spectre.multiechelle.leaders import leaders
from spectre.multiechelle.ondelettes import coefficients_ondelettes
from spectre.regression import estimer_zeta
from spectre.repliement import variances_coefficients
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
MODELES = ("échantillonné", "dans la base", "base + repli")

RACINE = Path(__file__).resolve().parents[1]
DOSSIER_RES, DOSSIER_FIG = RACINE / "resultats", RACINE / "figures"


def etiquette(H):
    return f"{H:g}"


# ---------------- simulation ----------------
def simuler(H):
    rng = np.random.default_rng([GRAINE, int(round(1e6 * H))])
    gabarit = coefficients_ondelettes(np.zeros(n), ONDELETTE)            # échelles et masques de bord
    V = variances_coefficients(n, H, gabarit.echelles, ONDELETTE)        # (vraie, repliée) par échelle
    s_vrai = dict(zip(gabarit.echelles, np.sqrt(V[:, 0])))
    s_tot = dict(zip(gabarit.echelles, np.sqrt(V[:, 0] + V[:, 1])))
    log2S = np.empty((R, 3, len(ECHELLES), P.size))
    var_emp = np.zeros(len(gabarit.echelles))
    for r in range(R):
        d = coefficients_ondelettes(simuler_fbm(n, H, rng), ONDELETTE, normalisation="L2")
        var_emp += np.array([d.valeurs_valides(j).var() for j in gabarit.echelles]) / R
        js, log2S[r, 0], _ = log2_structure(leaders(d), P, ECHELLES)
        base = Multiechelle("ondelettes", gabarit.J,
                            {j: s_vrai[j] * rng.standard_normal(2**j) for j in gabarit.echelles}, gabarit.valide)
        _, log2S[r, 1], _ = log2_structure(leaders(base), P, ECHELLES)
        base_t = Multiechelle("ondelettes", gabarit.J,
                              {j: s_tot[j] * rng.standard_normal(2**j) for j in gabarit.echelles}, gabarit.valide)
        _, log2S[r, 2], _ = log2_structure(leaders(base_t), P, ECHELLES)
    zeta_d = np.array([[estimer_zeta(js, log2S[r, m], J1, J2) for m in range(3)] for r in range(R)])
    return dict(H=H, js=js, p=P, log2S=log2S, zeta_d=zeta_d, zeta=zeta_d - P / 2,
                echelles_var=np.array(gabarit.echelles), var_vraie=V[:, 0], var_repliee=V[:, 1], var_emp=var_emp)


def charger_ou_simuler(H, refaire):
    f = DOSSIER_RES / f"E9_H{etiquette(H)}.npz"
    if f.exists() and not refaire:
        res = dict(np.load(f))
        if res["zeta"].ndim == 3 and res["zeta"].shape[1] == 3:                  # format actuel (trois modèles)
            return res
    print(f"Simulation H = {etiquette(H)} ({R} répétitions)...")
    res = simuler(H)
    DOSSIER_RES.mkdir(exist_ok=True)
    np.savez(f, **res)
    return res


def j_critique(res):
    """Première échelle où la variance repliée dépasse la vraie (NaN si aucune)."""
    js, vv, vr = res["echelles_var"], res["var_vraie"], res["var_repliee"]
    au_dessus = vr > vv
    return float(js[np.argmax(au_dessus)]) if au_dessus.any() else np.nan


# ---------------- figures ----------------
def fig_niveaux(tous):
    """Niveau des coefficients par échelle : log2 sd mesuré (points) contre prédiction (vraie, repliée, totale)."""
    fig, axes = plt.subplots(1, len(tous), figsize=(4 * len(tous), 3.8), sharex=True)
    for ax, res, coul in zip(axes, tous, COULEURS):
        js = res["echelles_var"]
        ax.plot(js, 0.5 * np.log2(res["var_vraie"]), "k--", lw=1, label="prédit : part vraie")
        ax.plot(js, 0.5 * np.log2(res["var_repliee"]), "k:", lw=1.3, label="prédit : part repliée")
        ax.plot(js, 0.5 * np.log2(res["var_vraie"] + res["var_repliee"]), "k-", lw=1, label="prédit : total")
        ax.plot(js, 0.5 * np.log2(res["var_emp"]), "o", color=coul, ms=4, label=f"mesuré ($R={R}$)")
        jc = j_critique(res)
        if np.isfinite(jc):
            ax.axvline(jc, color="#d9534f", lw=1, ls="--", label=rf"$j_c={jc:.0f}$")
        ax.axvspan(J1, J2, color="0.93", zorder=0)
        ax.set_title(rf"$H={etiquette(float(res['H']))}$"); ax.set_xlabel(r"$j$"); ax.grid(alpha=0.3)
    axes[0].set_ylabel(r"$\log_2 \mathrm{sd}(d_{j,\cdot})$")
    axes[0].legend(fontsize=7)
    fig.suptitle(r"E9 — niveau des coefficients du fBm échantillonné : prédiction (densité de Sinai, part vraie $k=0$ / repliée $k\neq0$) contre mesure ; gris : plage de régression")
    return fig


def fig_log2S_sur_p(tous):
    """Lignes : H ; colonnes : p. Moyenne de log2 S_d(j,p)/p pour le modèle échantillonné (couleur) et le modèle
    dans la base (gris), cible de pente -(H+1/2) (ordonnée ajustée sur [J1, J2] pour le modèle dans la base)."""
    p_choisis = (-3, -1, 1, 3)
    js = tous[0]["js"]
    sel = (js >= J1) & (js <= J2)
    fig, axes = plt.subplots(len(tous), len(p_choisis), figsize=(15, 2.9 * len(tous)), sharex=True)
    for i, res in enumerate(tous):
        H = float(res["H"])
        for k, v in enumerate(p_choisis):
            ax = axes[i, k]
            b = int(np.argmin(np.abs(P - v)))
            ax.axvspan(J1, J2, color="0.93")
            for m, (coul, style) in enumerate(((COULEURS[i], "o-"), ("0.45", "s--"), ("k", "x:"))):
                y = res["log2S"][:, m, :, b] / v
                ax.plot(js, y.mean(axis=0), style, color=coul, ms=3, lw=1.3, label=MODELES[m])
            moy_b = (res["log2S"][:, 1, :, b] / v).mean(axis=0)
            c = np.mean(moy_b[sel] + (H + 0.5) * js[sel])
            ax.plot(js, c - (H + 0.5) * js, "k:", lw=1, label="cible")
            ax.grid(alpha=0.3)
            if i == 0: ax.set_title(rf"$p={v}$")
            if k == 0: ax.set_ylabel(rf"$H={etiquette(H)}$" + "\n" + r"$\log_2 S_d(j,p)/p$", fontsize=9)
            if i == len(tous) - 1: ax.set_xlabel(r"$j$")
    axes[0, 0].legend(fontsize=7)
    fig.suptitle(rf"E9 — fonctions de structure des leaders : fBm échantillonné (couleur), dans la base (gris), base + repli (croix), $R={R}$")
    return fig


def fig_boites(tous):
    """zeta_hat(p) - pH selon H : fBm échantillonné (couleur) contre modèle dans la base (gris)."""
    p_choisis = (-5, -3, -1, 1, 3, 5)
    fig, axes = plt.subplots(1, len(p_choisis), figsize=(18, 4), sharey=True)
    x = np.arange(len(tous))
    for a, v in enumerate(p_choisis):
        ax = axes[a]
        b = int(np.argmin(np.abs(P - v)))
        for m, dx in ((0, -0.26), (1, 0.0), (2, 0.26)):
            err = [res["zeta"][:, m, b] - v * float(res["H"]) for res in tous]
            bp = ax.boxplot(err, positions=x + dx, widths=0.22, patch_artist=True, flierprops=dict(markersize=2, alpha=0.4))
            for box, coul in zip(bp["boxes"], COULEURS):
                box.set_facecolor((coul, "0.75", "white")[m]); box.set_alpha(0.7)
                if m == 2: box.set_hatch("///")
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(x, [etiquette(float(r["H"])) for r in tous], rotation=45)
        ax.set_xlabel(r"$H$"); ax.set_title(rf"$p={v}$"); ax.grid(alpha=0.3, axis="y")
    axes[0].set_ylabel(r"$\hat\zeta(p)-pH$")
    axes[0].legend([plt.Rectangle((0, 0), 1, 1, fc=COULEURS[1], alpha=0.7), plt.Rectangle((0, 0), 1, 1, fc="0.75"),
                    plt.Rectangle((0, 0), 1, 1, fc="white", ec="k", hatch="///")],
                   list(MODELES), fontsize=8)
    fig.suptitle(rf"E9 — erreur sur $\zeta$ quand $H\to0$ : échantillonné (couleur), dans la base (gris), base + repli (hachuré), $R={R}$")
    return fig


def fig_spectre_param(tous, n_indiv=40):
    """Spectre de la médiane, forme paramétrique, abscisse h - H. Ligne 1 : échantillonné ; ligne 2 : dans la base."""
    marques = (-4, -2, -1, 0, 1, 2, 4)
    fig, axes = plt.subplots(2, len(tous), figsize=(4 * len(tous), 7), sharex=True, sharey=True)
    for i, (res, coul) in enumerate(zip(tous, COULEURS)):
        H = float(res["H"])
        for m in range(2):
            ax = axes[m, i]
            Z = res["zeta"][:, m]  # m = 0 échantillonné, 1 dans la base
            for zr in Z[:n_indiv]:
                hp, Dp = legendre_parametrique(P, zr)
                ax.plot(hp - H, Dp, color=coul if m == 0 else "0.6", lw=0.6, alpha=0.2)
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
            ax.grid(alpha=0.3)
            if m == 0: ax.set_title(rf"$H={etiquette(H)}$")
            if i == 0: ax.set_ylabel(f"{MODELES[m]}\n" + r"$\hat D$")
            if m == 1: ax.set_xlabel(r"$h-H$")
    axes[0, 0].set_xlim(-0.55, 0.15); axes[0, 0].set_ylim(0.7, 1.05)
    fig.suptitle(rf"E9 — spectre de la médiane (paramétrique) ; étoile : théorie $(H,1)$ ; croix : médiane et écarts interquartiles à $p$ fixé ; $R={R}$")
    return fig


def resume(tous):
    p_choisis = (-5, -3, -1, 1, 3, 5)
    print(f"\n=== E9 : médiane [écart interquartile] de zeta_hat(p) - pH ; translation a (zeta_hat - pH = a p + b) ; j_c prédit ===")
    print("H         modèle".ljust(26) + "".join(f"{'p=' + str(v):>16}" for v in p_choisis) + "        a    j_c")
    for res in tous:
        H = float(res["H"])
        for m in range(3):
            ligne = f"{etiquette(H):<9} {MODELES[m]}".ljust(26)
            for v in p_choisis:
                b = int(np.argmin(np.abs(P - v)))
                q1, med, q3 = np.percentile(res["zeta"][:, m, b] - v * H, [25, 50, 75])
                ligne += f"{med:>+8.3f} [{q3 - q1:.3f}]".rjust(16)
            a = np.polyfit(P, np.median(res["zeta"][:, m], axis=0) - P * H, 1)[0]
            ligne += f"{a:>+9.3f}" + (f"{j_critique(res):>7.0f}" if m == 0 else "")
            print(ligne)


if __name__ == "__main__":
    refaire = "--refaire" in sys.argv
    DOSSIER_FIG.mkdir(exist_ok=True)
    tous = [charger_ou_simuler(H, refaire) for H in H_VALEURS]
    resume(tous)
    for nom, f in [("niveaux", fig_niveaux), ("log2S_sur_p", fig_log2S_sur_p), ("boites", fig_boites),
                   ("spectre_param", fig_spectre_param)]:
        fig = f(tous)
        fig.tight_layout()
        fig.savefig(DOSSIER_FIG / f"E9_{nom}.png", dpi=120)
        plt.close(fig)
    print(f"\nFigures écrites dans {DOSSIER_FIG}")
