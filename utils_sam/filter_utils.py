from typing import Any, Dict

import numpy as np


def dirichlet_update(props_by_name, lam=1.0, alpha0=1.0):
    """Aggregate confidence scores as Dirichlet-style soft evidence."""
    alphas, post = {}, {}
    for name, data in props_by_name.items():
        confs = np.asarray(data.get("conf", []), dtype=float)
        alpha_tilde = alpha0 + lam * np.sum(confs)
        alphas[name] = alpha_tilde
        post[name] = np.mean(confs) if len(confs) > 0 else 0.0
    return alphas, post


def gaussian_stats_per_class(props_by_name: Dict[str, Any], eps: float = 1e-9):
    """Compute confidence-weighted first and second moments per material."""
    out = {}
    for name, data in props_by_name.items():
        psi = np.asarray(data.get("property", []), dtype=float)
        w = np.asarray(data.get("conf", []), dtype=float)

        n = min(len(psi), len(w))
        psi, w = psi[:n], w[:n]

        W = float(w.sum())
        S = float((w * psi).sum())
        Q = float((w * psi * psi).sum())
        mu = S / max(W, eps)
        var = max(Q / max(W, eps) - mu * mu, eps)

        out[name] = {"W": W, "S": S, "Q": Q, "mu": mu, "sigma2": var}
    return out


def bayes_filter(props_by_name, min_post=0.1):
    """Return posterior mean property estimates for sufficiently confident materials."""
    _, posterior = dirichlet_update(props_by_name)
    stats = gaussian_stats_per_class(props_by_name)

    results = {}
    for name, stat in stats.items():
        if posterior.get(name, 0.0) >= min_post:
            results[name] = stat["mu"]
    return results


def compute_uncertainties(
    pixels,
    *,
    kappa0=0.1,
    alpha0=1.5,
    evidence_scale=10.0,
    sigma_prior=None,
    transform="log",
    dirichlet_scale=None,
):
    """Compute aleatoric, epistemic, and total uncertainty for material hypotheses."""
    n = len(pixels)
    aleatoric = np.zeros(n)
    epistemic = np.zeros(n)
    total = np.zeros(n)

    for j, px in enumerate(pixels):
        mats = px.get("materials", [])
        if not mats:
            continue

        p = np.asarray([m["confidence"] for m in mats], dtype=float)
        mu = np.asarray([m["friction"] for m in mats], dtype=float)
        p = np.ones_like(p) / len(p) if p.sum() == 0 else p / p.sum()

        if transform == "log":
            mu_use = np.log(np.clip(mu, 1e-8, None))
        else:
            mu_use = mu

        if sigma_prior is not None:
            sig2 = np.asarray([sigma_prior.get(m["material"], 0.05) for m in mats], dtype=float)
        else:
            sig2 = 0.05 * (1.0 - p + 0.1)

        W = evidence_scale * p
        kappa = kappa0 + W
        alpha = alpha0 + W / 2.0
        beta = (alpha - 1.0) * sig2

        ale_i = beta / (alpha - 1.0)
        epi_param_i = ale_i / kappa

        mu_bar = np.sum(p * mu_use)
        ale = np.sum(p * ale_i)
        epi_param = np.sum(p * epi_param_i)

        if dirichlet_scale is not None:
            a = dirichlet_scale * p
            A0 = a.sum()
            var_w = a * (A0 - a) / (A0**2 * (A0 + 1.0) + 1e-8)
            epi_class = np.sum(var_w * (mu_use**2))
        else:
            epi_class = np.sum(p * (mu_use - mu_bar) ** 2)

        aleatoric[j] = ale
        epistemic[j] = epi_param + epi_class
        total[j] = aleatoric[j] + epistemic[j]

    return np.vstack([aleatoric, epistemic, total])
