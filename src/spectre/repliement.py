"""Variance des coefficients d'ondelettes d'un fBm ÉCHANTILLONNÉ : part « vraie » et part repliée.

On observe x_i = B_H(i/n), i = 1..n. Les accroissements G_i = n^H (x_{i+1} - x_i) forment un bruit
gaussien fractionnaire (fGn) de variance 1, de densité spectrale (Sinai) sur [-pi, pi] :
    f_H(w) = C_H * 2 (1 - cos w) * sum_{k in Z} |w + 2 pi k|^{-1-2H},   C_H = Gamma(2H+1) sin(pi H) / (2 pi).
Le terme k = 0 est le contenu aux fréquences résolues (« vrai ») ; les termes k != 0 sont les échelles
plus fines que 1/n, repliées dans les données échantillonnées (« replié »).

Un coefficient de la DWT orthonormale des échantillons s'écrit d = sum_i h_i x_i, avec sum_i h_i = 0
(moments nuls), donc d = - sum_i c_i (x_{i+1} - x_i) avec c = cumsum(h), et
    Var(d) = n^{-2H} * int_{-pi}^{pi} |C(w)|^2 f_H(w) dw,   C(w) = sum_i c_i e^{-i w i}.
En normalisation L2 (d = d_pywt / sqrt(n)), on divise encore par n.
Ce calcul est exact pour la variance (la loi est gaussienne centrée) ; seule l'intégrale est numérique.
"""
from math import gamma, pi, sin

import numpy as np
import pywt
from scipy.special import zeta as hurwitz


def _densites(H: float, omega: np.ndarray):
    """(f_vrai, f_replie) aux fréquences omega in (0, pi] ; la somme sur k != 0 par la fonction zêta de Hurwitz."""
    s = 1 + 2 * H
    C = gamma(2 * H + 1) * sin(pi * H) / (2 * pi)
    o = np.maximum(omega, 1e-12)
    facteur = C * 2 * (1 - np.cos(o))
    vrai = facteur * o ** (-s)
    replie = facteur * (2 * pi) ** (-s) * (hurwitz(s, 1 + o / (2 * pi)) + hurwitz(s, 1 - o / (2 * pi)))
    return vrai, replie


def _ligne_dwt(n: int, j: int, ondelette: str) -> np.ndarray:
    """Ligne de la DWT orthonormale (mode périodique) pour un coefficient de l'échelle j (convention maths,
    j = J - j_oct), au milieu de l'échelle : c'est la synthèse d'un coefficient unité (W orthogonale)."""
    J = int(np.log2(n))
    w = pywt.Wavelet(ondelette)
    niveau = pywt.dwt_max_level(n, w.dec_len)
    coeffs = pywt.wavedec(np.zeros(n), w, mode="periodization", level=niveau)
    idx = niveau - (J - j) + 1                 # 0 = approximation, 1 = octave la plus grossière
    coeffs[idx][len(coeffs[idx]) // 2] = 1.0
    return pywt.waverec(coeffs, w, mode="periodization")


def variances_coefficients(n: int, H: float, echelles, ondelette: str = "db3", m_fft: int = 2**18):
    """Pour chaque échelle j : (variance vraie, variance repliée) des d_{j,k} (normalisation L2) d'un fBm
    échantillonné en n points. Renvoie un tableau (len(echelles), 2)."""
    omega = 2 * np.pi * np.fft.rfftfreq(m_fft)          # [0, pi]
    dw = omega[1] - omega[0]
    f_vrai, f_rep = _densites(H, omega)
    out = np.empty((len(echelles), 2))
    for a, j in enumerate(echelles):
        c = np.cumsum(_ligne_dwt(n, j, ondelette))
        C2 = np.abs(np.fft.rfft(c, m_fft)) ** 2
        norme = 2 * dw * n ** (-2 * H) / n                # 2 x [0, pi], pas 1/n, puis d = d_pywt / sqrt(n)
        out[a] = norme * np.sum(C2 * f_vrai), norme * np.sum(C2 * f_rep)
    return out
