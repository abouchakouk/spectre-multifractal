"""E10 — Un fBm bruité, analysé avec la toolbox des auteurs de la méthode, imite-t-il les spectres de Toledo et al. ?

Toledo et al. (2021, Entropy 23, 558) découpent une série en fenêtres de 256 points et rapportent, fenêtre par
fenêtre, le sommet H et la largeur Delta H du spectre (1-leaders, L1, Daubechies N_psi = 3, q dans [-2, 2],
toolbox de H. Wendt) : Delta H ~ 1 à 3 et parfois H < 0.
Question : un signal MONOFRACTAL (fBm : vrai spectre = un point, Delta H = 0) plus un bruit blanc donne-t-il
déjà ces valeurs ?

Modèle : R fenêtres indépendantes, n = 256,  Y_i = x_i + sigma eps_i,  x_i = B_H(i) (pas 1 : accroissements
d'écart-type 1, donc sigma est en unités de la fluctuation du signal à l'échelle d'un point).

Estimateur : pymultifracs 0.3.1 (Dumeur, Darwiche Domingues, Leonarduzzi ; groupe Wendt–Abry), portage Python
de la chaîne MATLAB : wavelet_analysis (db3, normalisation L1) -> get_leaders(p_exp=1) (1-leaders, avec la
correction de résolution finie de Leonarduzzi et al. 2017, appliquée seulement si eta(1) > 0)
-> mfa(q dans [-2, 2]). Convention de pymultifracs : j = 1 est l'échelle la plus FINE.
Plages : (1, 4) principale, (1, 5) contrôle (Toledo ne donne pas la sienne).
Ce n'est PAS la version MATLAB utilisée par Toledo : différences possibles (bords, régression, version).

Mesures par fenêtre :
  H_hat     = h(q = 0) (sommet du spectre, D = 1) ;
  DH_grille = h(-2) - h(2) (largeur sur la grille de q) ;
  DH_extrap = largeur de la parabole ajustée à (h(q), D(q)) prolongée jusqu'à D = 0
              (notre lecture de « par extrapolation » chez Toledo ; hypothèse) ;
  eta1      = eta(1) estimé ; eta1 <= 0 : p-leaders non définis (Leonarduzzi et al. 2017, §II-F).
              La toolbox MATLAB PLBMF (réglage par défaut plead_corr = 2) N'APPLIQUE PAS la correction
              à une telle fenêtre, affiche un avertissement et rend quand même ses estimations : on fait
              pareil (pymultifracs, lui, lèverait une erreur si toutes les fenêtres étaient dans ce cas).
Vérification (5 déc. 2026) : sur 4 800 fenêtres identiques, PLBMF exécutée sous GNU Octave et pymultifracs
donnent le même eta(1) (écart < 1e-8) et le même H_hat (écart médian 0,003, maximal 0,02).
On ne jette rien.

Usage :  python experiences/E10_fenetres_courtes_toledo.py [--refaire]
Sorties : resultats/E10.npz, figures/E10_*.png
"""
import logging
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pymultifracs import mfa, wavelet_analysis
from pymultifracs.estimation import estimate_eta_p

from spectre.modeles.fbm import simuler_fbm

warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)

# ---------------- paramètres ----------------
n = 256
R = 1000
H_VALEURS = (0.1, 0.3, 0.5, 0.7)
SIGMAS = (0.0, 0.1, 0.3, 1.0, 3.0, 10.0)
PLAGES = [(1, 4), (1, 5)]
Q = np.round(np.arange(-2, 2.0001, 0.1), 2)
GRAINE = 20261204

RACINE = Path(__file__).resolve().parents[1]
DOSSIER_RES, DOSSIER_FIG = RACINE / "resultats", RACINE / "figures"
I0 = int(np.argmin(np.abs(Q)))


def largeur_extrapolee(h, D):
    """Ajuste D = a + b h + c h^2 aux points (h(q), D(q)) et renvoie l'écart entre les deux racines (D = 0).
    NaN si la parabole n'est pas concave ou n'atteint pas 0."""
    c, b, a = np.polyfit(h, D, 2)
    disc = b * b - 4 * a * c
    if c >= 0 or disc <= 0:
        return np.nan
    return np.sqrt(disc) / abs(c)


def analyser(Y):
    """Y : (n, R). Renvoie des tableaux (len(PLAGES), R)."""
    L = wavelet_analysis(Y, wt_name="db3").get_leaders(p_exp=1)
    # Même calcul que mfa(..., check_regularity=True), fenêtre par fenêtre, sans l'erreur levée quand
    # TOUTES les fenêtres ont eta(1) <= 0 : on estime eta(1), on applique la correction de résolution
    # finie là où eta(1) > 0 (facteur 1 ailleurs, comme la toolbox), puis on lance mfa.
    L.eta_p = estimate_eta_p(L.origin_mrq, 1, PLAGES, None, None)
    L._correct_pleaders()
    res = mfa(L, scaling_ranges=PLAGES, q=Q, n_cumul=2, check_regularity=False)
    hq = res.spectrum.hq.transpose("q", "scaling_range", "channel").values      # (Q, P, R)
    Dq = res.spectrum.Dq.transpose("q", "scaling_range", "channel").values
    eta = L.eta_p.transpose("scaling_range", "channel").values                   # (P, R)
    Hh = hq[I0]
    DHg = hq[0] - hq[-1]
    DHe = np.array([[largeur_extrapolee(hq[:, m, r], Dq[:, m, r]) for r in range(Y.shape[1])]
                    for m in range(len(PLAGES))])
    return Hh, DHg, DHe, eta


def simuler():
    forme = (len(H_VALEURS), len(SIGMAS), len(PLAGES), R)
    sortie = {k: np.empty(forme) for k in ("Hh", "DHg", "DHe", "eta")}
    for a, H in enumerate(H_VALEURS):
        for b, s in enumerate(SIGMAS):
            rng = np.random.default_rng([GRAINE, a, b])
            X = np.stack([n**H * simuler_fbm(n, H, rng) for _ in range(R)], axis=1)
            Y = X + s * rng.standard_normal(X.shape)
            for k, v in zip(("Hh", "DHg", "DHe", "eta"), analyser(Y)):
                sortie[k][a, b] = v
        print(f"H = {H} fait")
    sortie.update(H=np.array(H_VALEURS), sigma=np.array(SIGMAS), plages=np.array(PLAGES), q=Q)
    return sortie


def charger_ou_simuler(refaire):
    f = DOSSIER_RES / "E10.npz"
    if f.exists() and not refaire:
        res = dict(np.load(f))
        if "DHe" in res:
            return res
    res = simuler()
    DOSSIER_RES.mkdir(exist_ok=True)
    np.savez(f, **res)
    return res


def resume(res, m=0):
    j1, j2 = res["plages"][m]
    print(f"\n=== E10 (pymultifracs, 1-leaders, plage {j1}-{j2}, j = 1 le plus fin) : médiane [q10, q90] sur {R} fenêtres ===")
    print("H     sigma | H_hat                  | DH_grille              | DH_extrap              | P(H<0)  P(sans corr.)")
    for a, H in enumerate(res["H"]):
        for b, s in enumerate(res["sigma"]):
            hh, dg, de, et = (res[k][a, b, m] for k in ("Hh", "DHg", "DHe", "eta"))
            f = lambda v: "{:+.2f} [{:+.2f}, {:+.2f}]".format(*np.nanpercentile(v, [50, 10, 90]))
            print(f"{H:<5} {s:<5} | {f(hh):22} | {f(dg):22} | {f(de):22} | {np.mean(hh < 0):5.2f}  {np.mean(et <= 0):5.2f}")


def fig_boites(res, m=0):
    """Ligne 1 : H_hat ; ligne 2 : DH extrapolée (bande de Toledo en orange). Une colonne par H, abscisse sigma."""
    j1, j2 = res["plages"][m]
    fig, axes = plt.subplots(2, len(res["H"]), figsize=(4.2 * len(res["H"]), 7), sharey="row")
    x = np.arange(len(res["sigma"]))
    etiq = [f"{s:g}" for s in res["sigma"]]
    for a, H in enumerate(res["H"]):
        ax = axes[0, a]
        ax.boxplot([res["Hh"][a, b, m] for b in x], positions=x, widths=0.6, showfliers=False)
        for b in x:
            ax.annotate(f"{100 * np.mean(res['eta'][a, b, m] <= 0):.0f}%", (b, 0.02), xycoords=("data", "axes fraction"),
                        ha="center", fontsize=7, color="#d9534f")
        ax.axhline(H, color="#2a78d6", lw=1.2, label="vrai $H$")
        ax.axhline(0, color="k", lw=0.8)
        ax.set_title(rf"$H={H:g}$"); ax.set_xticks(x, etiq); ax.grid(alpha=0.3, axis="y")
        ax = axes[1, a]
        ax.boxplot([res["DHe"][a, b, m][np.isfinite(res["DHe"][a, b, m])] for b in x], positions=x, widths=0.6,
                   showfliers=False)
        ax.axhline(0, color="#2a78d6", lw=1.2, label=r"vrai $\Delta H = 0$")
        ax.axhspan(1, 3, color="#e3a21a", alpha=0.25, label="Toledo et al. : 1 à 3")
        ax.set_xticks(x, etiq); ax.set_xlabel(r"bruit $\sigma$"); ax.grid(alpha=0.3, axis="y")
    axes[0, 0].set_ylabel(r"$\hat H$ (toutes les fenêtres)" + "\n" + r"(rouge : % sans correction, $\hat\eta(1)\leq 0$)")
    axes[1, 0].set_ylabel(r"$\widehat{\Delta H}$ extrapolée ($D=0$)")
    axes[0, 0].legend(fontsize=8); axes[1, 0].legend(fontsize=8)
    fig.suptitle(rf"E10 — fBm + bruit, fenêtres de {n} points, pymultifracs (1-leaders L1, db3), plage {j1}–{j2}, "
                 rf"$R={R}$ fenêtres par case ; boîtes : quartiles, moustaches 1,5 IQR")
    return fig


if __name__ == "__main__":
    refaire = "--refaire" in sys.argv
    DOSSIER_FIG.mkdir(exist_ok=True)
    res = charger_ou_simuler(refaire)
    for m in range(len(PLAGES)):
        resume(res, m)
    for m, suffixe in ((0, ""), (1, "_controle_plage")):
        fig = fig_boites(res, m)
        fig.tight_layout()
        fig.savefig(DOSSIER_FIG / f"E10_boites{suffixe}.png", dpi=120)
        plt.close(fig)
    print(f"\nFigures écrites dans {DOSSIER_FIG}")
