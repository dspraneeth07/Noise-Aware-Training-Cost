"""The declared energy proxy. MODELLED ENERGY PROXY: NOT PHYSICALLY MEASURED.

    E(sigma) = E0 [1 - kappa ln(1 + sigma / sigma0)],   kappa > 0, sigma0 > 0, sigma >= 0

Properties (MATHEMATICAL_AUDIT.md, section 4): dimensionless in sigma (relative noise) and in E/E0; E(0) = E0;
strictly decreasing; convex in sigma; unbounded below, with E = 0 at sigma_max = sigma0 (exp(1/kappa) - 1). It is
used only on its admissible domain [0, sigma_max), and a (kappa, sigma0) pair is admissible for a study only if
sigma_max exceeds the largest noise level the study evaluates. The relative saving is S(sigma) = kappa ln(1 + sigma /
sigma0), independent of E0.

Two reference forms for comparison, also models, not measurements:
    linear-in-bits digital cost  E ~ c * b with b = log2(1 / (sqrt(3) sigma)) bits; relative to a b_ref-bit operation
                                 it is the proxy with kappa = 1 / (b_ref ln 2) and sigma0 = 2^-b_ref / sqrt(3) for
                                 sigma >> sigma0 (the proxy keeps the extra 1 inside the logarithm)
    thermal-noise analog limit   E ~ kT SNR ~ 1 / sigma^2:  E(sigma) = E0 min(1, (sigma_ref / sigma)^2)
"""
from __future__ import annotations

import math

import numpy as np

LABEL = "MODELLED ENERGY PROXY: NOT PHYSICALLY MEASURED"


def proxy(sigma, kappa: float, sigma0: float, e0: float = 1.0):
    """E(sigma). Raises if any sigma lies outside the admissible domain of (kappa, sigma0)."""
    if kappa <= 0 or sigma0 <= 0:
        raise ValueError("kappa and sigma0 must be positive")
    s = np.asarray(sigma, dtype=float)
    if np.any(s < 0):
        raise ValueError("sigma must be non-negative")
    e = e0 * (1.0 - kappa * np.log1p(s / sigma0))
    if np.any(e <= 0):
        raise ValueError(f"sigma beyond the admissible domain (sigma_max = {sigma_max(kappa, sigma0):.4g})")
    return e if e.ndim else float(e)


def saving(sigma, kappa: float, sigma0: float):
    """Relative modelled saving 1 - E(sigma)/E0 (checks the domain)."""
    return 1.0 - proxy(sigma, kappa, sigma0)


def sigma_max(kappa: float, sigma0: float) -> float:
    """The noise level at which the proxy reaches zero: the end of its admissible domain."""
    return sigma0 * math.expm1(1.0 / kappa)


def admissible(kappa: float, sigma0: float, sigma_top: float) -> bool:
    return sigma_max(kappa, sigma0) > sigma_top


def mac_weighted_cost(sigmas, macs, kappa: float, sigma0: float) -> float:
    """Relative cost of a network whose layer l runs at sigmas[l]: sum_l MAC_l E(sigma_l) / (E0 sum_l MAC_l)."""
    m = np.asarray(macs, dtype=float)
    return float((m * proxy(np.asarray(sigmas, float), kappa, sigma0)).sum() / m.sum())


def digital_bits_equivalent(b_ref: int) -> dict:
    """(kappa, sigma0) under which the proxy matches linear-in-bits cost relative to a b_ref-bit operation."""
    return {"kappa": 1.0 / (b_ref * math.log(2.0)), "sigma0": 2.0 ** (-b_ref) / math.sqrt(3.0)}


def thermal(sigma, sigma_ref: float):
    s = np.asarray(sigma, float)
    with np.errstate(divide="ignore"):
        r = np.where(s > 0, (sigma_ref / np.where(s > 0, s, 1.0)) ** 2, np.inf)
    out = np.minimum(1.0, r)
    return out if out.ndim else float(out)


def scenario_grid(pc: dict, sigma_top: float) -> list[dict]:
    """Every (kappa, sigma0) of the declared grid and the named scenarios, with admissibility at sigma_top."""
    rows = []
    for k in pc["kappa_grid"]:
        for s0 in pc["sigma0_grid"]:
            rows.append({"name": "grid", "kappa": float(k), "sigma0": float(s0),
                         "admissible": admissible(k, s0, sigma_top), "sigma_max": sigma_max(k, s0)})
    for name, sc in pc["scenarios"].items():
        if "bits_reference" in sc:
            kv = digital_bits_equivalent(int(sc["bits_reference"]))
        else:
            kv = {"kappa": float(sc["kappa"]), "sigma0": float(sc["sigma0"])}
        rows.append({"name": name, **kv, "class": sc["class"],
                     "admissible": admissible(kv["kappa"], kv["sigma0"], sigma_top),
                     "sigma_max": sigma_max(kv["kappa"], kv["sigma0"])})
    return rows
