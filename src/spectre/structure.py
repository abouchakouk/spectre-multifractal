"""Fonction de structure, normalisée par le nombre de termes valides :
    S(j, p) = (1 / N_j) * sum_{k : valide, |v_{j,k}| > 0} |v_{j,k}|^p,
    N_j = nombre de termes VALIDES à l'échelle j (termes nuls compris).

Pourquoi 1/N_j et non 2^{-j} : les termes du bord sont exclus (masque `valide`), donc N_j < 2^j.
Avec 2^{-j}, log2 S contient le terme déterministe log2(N_j / 2^j) (≈ -0.68 à j = 4, -0.07 à j = 7),
qui biaise zeta_hat(p) de - pente(log2(N_j/2^j)) pour TOUT p (décalage vertical du spectre).
Les termes nuls (leaders seuillés) restent comptés dans N_j : pour p > 0 ils contribuent 0^p = 0.
Pour p < 0, n'utiliser que des échelles sans terme nul (voir seuillage.plage_donnees).
Calcul en log2 (logsumexp) pour éviter les dépassements quand p < 0 et |v| petit.
"""
import numpy as np
from scipy.special import logsumexp

from .multiechelle.base import Multiechelle


def log2_structure(m: Multiechelle, p: np.ndarray, echelles: list[int] | None = None):
    """Renvoie (js, log2S, nb) : log2S[a, b] = log2 S(js[a], p[b]) ; nb[a] = nombre de termes non nuls."""
    p = np.asarray(p, dtype=float)
    js = m.echelles if echelles is None else list(echelles)
    log2S = np.full((len(js), p.size), np.nan)
    nb = np.zeros(len(js), dtype=int)
    for a, j in enumerate(js):
        v = np.abs(m.valeurs_valides(j))
        n_valides = v.size
        v = v[v > 0]
        nb[a] = v.size
        if v.size == 0:
            continue
        lnv = np.log(v)
        # ln sum_k exp(p ln|v_k|), pour chaque p ; puis division par N_j
        log2S[a] = logsumexp(np.outer(p, lnv), axis=1) / np.log(2) - np.log2(n_valides)
    return np.array(js), log2S, nb
