"""La variance prédite (vraie + repliée) des coefficients d'un fBm échantillonné colle à la simulation."""
import numpy as np

from spectre.modeles.fbm import simuler_fbm
from spectre.multiechelle.ondelettes import coefficients_ondelettes
from spectre.repliement import variances_coefficients


def test_variance_predite_contre_simulee():
    n, R = 2**12, 30
    echelles = [5, 7, 9, 11]
    rng = np.random.default_rng(0)
    for H in (0.3, 0.01):
        V = variances_coefficients(n, H, echelles).sum(axis=1)
        emp = np.zeros(len(echelles))
        for _ in range(R):
            d = coefficients_ondelettes(simuler_fbm(n, H, rng))
            emp += np.array([d.valeurs_valides(j).var() for j in echelles])
        emp /= R
        assert np.all(np.abs(np.log2(emp / V)) < 0.15)


def test_repliement_domine_quand_H_petit():
    """À H = 0.001, la part repliée domine déjà aux échelles grossières ; à H = 0.3, seulement à la plus fine."""
    n = 2**15
    r_petit = variances_coefficients(n, 1e-3, [6, 10])
    r_grand = variances_coefficients(n, 0.3, [6, 10])
    assert np.all(r_petit[:, 1] > r_petit[:, 0])
    assert np.all(r_grand[:, 1] < 0.05 * r_grand[:, 0])
