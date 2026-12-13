"""
Run a Q-score instance on Ojanvu Planck 2 (Ojanvu Quantum Labs) via Ojanvu Quantum Cloud.

Dispatches QUBO instances remotely through https://cloud.ojanvu.com:
  - N <= 512: Native single-pass 512-variable all-to-all dense QUBO core (/v1/solve/qubo)
  - N >  512: Cloud BQM solver over the 512-variable dense core (/v1/solve/qubo/hybrid)

Requires OJANVU_API_KEY in the environment.
"""

from collections import defaultdict
import json
import os
from typing import Dict, Optional, Tuple
import urllib.request

import numpy as np

DEFAULT_API_URL = "https://api.ojanvu.com"


def _extract_bitstring(resp: dict, size: int) -> np.ndarray:
    res = resp.get("result") or {}
    raw = res.get("best_bitstring")
    if raw is None:
        raw = res.get("optimal_bitstring")
    if raw is None:
        raise RuntimeError(f"Ojanvu Cloud response missing best_bitstring: {resp}")
    if isinstance(raw, list):
        x = np.array([1 if int(b) else 0 for b in raw], dtype=np.int8)
    else:
        x = np.array([1 if c == "1" else 0 for c in str(raw) if c in "01"], dtype=np.int8)
    if len(x) != size:
        raise RuntimeError(f"Bitstring length mismatch: got {len(x)}, expected {size}")
    return x


def _evaluate_qubo_dict(Q: Dict[Tuple[int, int], float], x: np.ndarray) -> float:
    energy = 0.0
    for (i, j), w in Q.items():
        if w != 0:
            if i == j:
                energy += float(w) * float(x[i])
            else:
                energy += float(w) * float(x[i]) * float(x[j])
    return energy


def run_ojanvu_planck2_with_meta(
    Q: defaultdict,
    size: int,
    num_reads: Optional[int] = 60,
    timeout: Optional[int] = 60,
    annealing_steps: int = 120,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
) -> Tuple[float, str, float]:
    """
    Solve a Q-score QUBO instance on Ojanvu Planck 2 via Ojanvu Quantum Cloud.

    Returns:
        (objective_result, job_id, hw_elapsed_s) where objective_result = -energy.
    """
    key = (api_key or os.environ.get("OJANVU_API_KEY", "")).strip()
    if not key:
        raise RuntimeError("Set OJANVU_API_KEY environment variable to run on Ojanvu Quantum Cloud.")

    base_url = (api_url or os.environ.get("OJANVU_API_URL", DEFAULT_API_URL)).rstrip("/")
    shots = int(num_reads) if num_reads else 60
    req_timeout = int(timeout) if timeout else 120

    # Fold Q dict into canonical upper-triangular QUBO representation
    linear = [0.0] * size
    upper_edges: Dict[Tuple[int, int], float] = defaultdict(float)
    for (i, j), w in Q.items():
        if w == 0:
            continue
        if i == j:
            linear[int(i)] += float(w)
        else:
            u, v = (int(i), int(j)) if int(i) < int(j) else (int(j), int(i))
            upper_edges[(u, v)] += float(w)

    if size <= 512:
        mat = np.zeros((size, size), dtype=np.float64)
        for i, val in enumerate(linear):
            mat[i, i] = val
        for (u, v), val in upper_edges.items():
            mat[u, v] = val
        payload = {
            "name": f"TNO-QScore-N{size}",
            "matrix": mat.tolist(),
            "n_vars": size,
            "shots": shots,
            "annealing_steps": annealing_steps,
            "algo_type": "coherent",
        }
        endpoint = f"{base_url}/v1/solve/qubo?sync=true"
    else:
        edges = [[u, v, val] for (u, v), val in upper_edges.items() if val != 0.0]
        payload = {
            "name": f"TNO-QScore-BQM-N{size}",
            "n_vars": size,
            "linear": linear,
            "edges": edges,
            "block_size": 512,
            "sweeps": 3,
            "shots_per_block": min(shots, 40),
            "annealing_steps": min(annealing_steps, 80),
        }
        endpoint = f"{base_url}/v1/solve/qubo/hybrid?sync=true"

    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "X-API-Key": key},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=req_timeout) as resp:
        body = json.loads(resp.read().decode("utf-8"))

    if body.get("status") != "COMPLETED":
        return float(np.nan), str(body.get("job_id", "")), 0.0

    job_id = str(body.get("job_id", ""))
    res = body.get("result") or {}
    hw_ms = float(res.get("elapsed_ms") or body.get("elapsed_ms") or 0.0)
    x = _extract_bitstring(body, size)
    energy = _evaluate_qubo_dict(Q, x)
    return float(-energy), job_id, hw_ms / 1000.0


def run_ojanvu_planck2(
    Q: defaultdict,
    size: int,
    num_reads: Optional[int] = 60,
    timeout: Optional[int] = 60,
) -> float:
    """Standard TNO-Quantum/qscore solver signature returning positive objective (-energy)."""
    obj, _, _ = run_ojanvu_planck2_with_meta(Q, size, num_reads=num_reads, timeout=timeout)
    return obj
