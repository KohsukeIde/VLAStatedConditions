#!/usr/bin/env python3
"""Shared bootstrap machinery for the Phase-0 generators
(`aggregate_o1.py`, `aggregate_baselines.py`, `aggregate_trajectory.py`).

Design:

* Evaluation resampling is a PLAN: one evaluation-seed slot vector plus ONE
  initial-state index vector, drawn once per replicate and then applied
  identically to every cell, every seed slot and every policy that shares the
  plan's scope.  Sharing the draw is what makes an arm-vs-arm or arm-vs-base
  contrast a statement about the same resampled evaluation set, and what keeps
  the covariance a shared control induces across the contrasts of a family.

  The sampling unit is the initial state, not the (cell, slot) pair. An
  earlier version of this plan drew a SEPARATE episode index vector per
  (cell, slot):

      ep_idx[(cell, k)] = rng.integers(0, size, size)   # per cell AND per slot

  Every task in this campaign evaluates the SAME 20 official (or fresh-bank)
  initial states in every cell and at every evaluation seed -- evaluation seeds
  are policy-RNG replicates of those same states and a cell is a shifted
  version of them (see `selection_registry.json:r_test`).
  So 20 states x 3 seeds x N cells is 20 independent states, not 60N, and the
  old draw treated repeated measurements of ONE state as fresh states.  The
  bootstrap was therefore anticonservative: copies of a state cannot add
  independent information, because

      (1 / (N C R)) sum_cells sum_seeds sum_states d_i  =  (1 / N) sum_states d_i

  and only the outer average over states carries sampling variability.  On the
  external deterministic 20-state counterexample (true Delta = 0.10, 11
  states favouring one arm and 9 the other, identical at 3 seeds x 3 cells) the
  old draw returned a one-sided 95% lower bound of +0.0296 (an ORAL-WIN) where
  the state-cluster draw returns -0.100.  The corrected plan draws the state
  index vector ONCE per (scope, replicate) and broadcasts it, which is the
  pigeonhole/crossed-factor structure of Owen (2007) and Owen & Eckles (2011):
  the state cluster and the evaluation-seed slot are crossed factors, each
  resampled once and applied to the whole crossing.  Point estimates are
  untouched -- the plan is only ever consulted inside a replicate.
* `SharedOutcomeResamplingPlan` memoises draws by outcome identity
  (policy, initial state, evaluation seed), so a policy that appears in several
  strata is resampled ONCE per replicate (B5, shared-control covariance).
  Paired resampling of two policies is expressed by giving both the same
  scope key; independent resampling by giving each its own.
* The training-seed cluster is resampled at the top level
  (`resample_clusters`), then evaluation seeds, then episodes.
* `studentized_max_t` computes the studentized max-|T| over a contrast vector
  whose ORDER IS FROZEN by an explicit list (never by dict or row order):
  marginal percentile intervals, simultaneous two-sided intervals
  theta_hat +- c95 * s, and simultaneous one-sided upper (and lower) bounds.
* Structural zeros (an entire contrast whose replicates are identically zero,
  e.g. two selectors that picked the same policy) are omitted from the
  studentization, reported with the degenerate interval [0, 0], and counted.
  A zero bootstrap SE around a NONZERO estimate is a defect and raises.
* Everything is deterministic given the caller's `numpy.random.Generator`.

stdlib + numpy only; Python 3.9.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np


class BootstrapDesignError(ValueError):
    """The bootstrap was asked for something the design forbids."""


# Below this relative spread a replicate vector is constant (floating-point
# noise around one value), i.e. a degenerate bootstrap, not a distribution.
SE_FLOOR = 1e-9

#: The resampling unit, named once so every generator can print it and every
#: test can assert on it (2026-09-06 correction).
SAMPLING_UNIT = "initial_state"
#: What `SharedOutcomeResamplingPlan` memoises the per-scope STATE draw under.
#: Deliberately not a cell id: one draw serves every cell and every slot, so
#: the key must not be able to collide with a per-(cell, slot) key.
STATE_CLUSTER_KEY = "__STATE_CLUSTER__"
#: The slot component of that key.  A real evaluation-seed slot is >= 0.
STATE_CLUSTER_SLOT = -1


# --------------------------------------------------------------------------- #
# Resampling plans
# --------------------------------------------------------------------------- #


class SharedOutcomeResamplingPlan:
    """Memoised episode-index draws keyed by outcome identity.

    `draw(policy_sha256, initial_state_id, evaluation_seed, size)` returns an
    index vector of length `size` (with replacement over 0..size-1).  The first
    call for a key draws from the generator; every later call for the same key
    returns the SAME vector and is counted in `reuse_count`.  Two policies get
    two plans; the same policy asked twice gets one.  Callers that want two
    policies PAIRED pass the same scope string as `policy_sha256`.
    """

    def __init__(self, rng: np.random.Generator):
        self._rng = rng
        self._plans: Dict[Tuple[str, str, int], np.ndarray] = {}
        self._slots: Dict[Tuple[str, int], np.ndarray] = {}
        self.reuse_count = 0

    @property
    def unique_plan_count(self) -> int:
        return len(self._plans)

    def draw(self, *, policy_sha256: str, initial_state_id: str,
             evaluation_seed: int, size: int) -> np.ndarray:
        key = (str(policy_sha256), str(initial_state_id), int(evaluation_seed))
        found = self._plans.get(key)
        if found is not None:
            if found.size != int(size):
                raise BootstrapDesignError(
                    f"outcome {key} was first resampled with size {found.size}, "
                    f"now asked with size {size}")
            self.reuse_count += 1
            return found.copy()
        idx = self._rng.integers(0, int(size), int(size))
        self._plans[key] = idx
        return idx.copy()

    def draw_seed_slots(self, *, scope: str, size: int) -> np.ndarray:
        """Evaluation-seed slot vector for a scope (memoised like `draw`)."""
        key = (str(scope), int(size))
        found = self._slots.get(key)
        if found is not None:
            self.reuse_count += 1
            return found.copy()
        idx = self._rng.integers(0, int(size), int(size))
        self._slots[key] = idx
        return idx.copy()


def cell_key(cell) -> str:
    """Stable string identity for a cell given as a tuple, list, or string."""
    if isinstance(cell, str):
        return cell
    return ",".join(str(c) for c in cell)


def draw_evaluation_plan(rng: Optional[np.random.Generator], n_seeds: int, n_eps,
                         cells: Sequence, planner: Optional[SharedOutcomeResamplingPlan] = None,
                         scope: str = "SHARED") -> dict:
    """One evaluation plan: seed slots + ONE initial-state index vector.

    Compatible with `phase1_stats.stat_mean` (keys "seed_idx" and "ep_idx").
    `n_eps` is an int or a mapping cell -> int.  With a `planner`, the draws are
    memoised under `scope`, so two calls with the same scope (paired policies)
    return identical plans and two calls with different scopes return
    independent plans; without a planner, the plan is drawn directly from `rng`.

    THE SAMPLING UNIT IS THE INITIAL STATE (corrected 2026-09-06; see the module
    docstring for the defect this replaces).  The state index vector is drawn
    ONCE per (scope, replicate) and the SAME vector is stored under every
    (cell, slot) key, so a state that is measured again at another evaluation
    seed or in another cell travels with its own copies instead of entering the
    average as a fresh state.  The evaluation-seed slot stays a crossed factor,
    resampled once per (scope, replicate) exactly as before, and the
    training-seed cluster stays the top of the hierarchy in the callers.

    Because one draw serves every cell, every cell must carry the same number of
    episodes; a ragged `n_eps` is refused rather than silently re-cut, since
    there is then no single state index vector the design can mean.
    """
    cells = tuple(cells)
    if not cells:
        raise BootstrapDesignError("draw_evaluation_plan needs at least one cell")
    sizes = {cell_key(c): int(n_eps[c] if isinstance(n_eps, Mapping) else n_eps) for c in cells}
    distinct = set(sizes.values())
    if len(distinct) != 1:
        raise BootstrapDesignError(
            "the sampling unit is the initial state, shared by every cell, so every cell must carry the same "
            "number of episodes; got %s" % (sorted(sizes.items()),))
    size = distinct.pop()
    if planner is None:
        if rng is None:
            raise BootstrapDesignError("draw_evaluation_plan needs a generator or a planner")
        seed_idx = rng.integers(0, n_seeds, n_seeds)
        state_idx = rng.integers(0, size, size)
    else:
        seed_idx = planner.draw_seed_slots(scope=scope, size=n_seeds)
        state_idx = planner.draw(policy_sha256=scope, initial_state_id=STATE_CLUSTER_KEY,
                                 evaluation_seed=STATE_CLUSTER_SLOT, size=size)
    # One object under every key: the plan is read-only everywhere it is used,
    # and sharing it makes the "same states in every cell and slot" property
    # visible to `is` as well as to `==`.
    ep_idx = {(cell, k): state_idx for cell in cells for k in range(n_seeds)}
    return {"seed_idx": seed_idx, "ep_idx": ep_idx, "state_idx": state_idx,
            "sampling_unit": SAMPLING_UNIT}


#: The rule that lets an episode INDEX stand in for a state IDENTITY.  Legacy
#: harvest CSVs carry no state column; the campaign verified separately that the
#: LIBERO loader consumes official state i on reset i whatever `--seed` is
#: (`results/state_maps/`), so within a task episode i is the same state in
#: every cell and at every evaluation seed.  Where the column IS present the
#: rule is checked rather than assumed.
STATE_IDENTITY_RULE = ("episode i is state-bank draw i within a task, in every cell and at every evaluation seed of the "
                       "candidate role; a field cell resets to its registered shift OF that draw, so the digest of the "
                       "state the policy saw is cell-dependent for bank rows while the draw index and the drawn row's "
                       "own digest are not (verified loader identity rule; checked here wherever rows carry "
                       "initial_state_id, on the full digest within a cell and on the drawn state across cells)")


def state_pool_index(state: Any) -> str:
    """The draw index of an `initial_state_id`, or the whole id when it has none.

    Both families of id in this campaign are written `"<draw index>:<digest>"`
    (`reconstruct_state_map.LoadedStateMap.initial_state_id` for R_val and the
    legacy annotated harvests, `phase2_state_banks` for Phase-2 bank rows), so
    the index alone never identifies a state and is never used alone here: it is
    half of the cross-cell key, whose other half is the drawn state's own digest.
    An id with no `"<digits>:"` prefix is returned whole.
    """
    head, sep, rest = str(state).partition(":")
    return head if sep and rest and head.isdigit() else str(state)


def state_draw_identity(row: Mapping[str, Any], state_key: str = "initial_state_id",
                        source_key: str = "source_state_sha256") -> tuple:
    """The cell-independent identity of the state a row was reset to.

    A bank row records `initial_state_id` as the digest of the state the policy
    actually saw, which a field cell has shifted, and records the digest of the
    UNSHIFTED drawn row separately (`source_state_sha256`, checked against the
    sealed `state_row_sha256s` when the slot ran).  The draw is therefore named
    by (draw index, drawn digest), which is the same in every cell and is still
    a cryptographic statement about which state was drawn - an index alone would
    only restate what the runner stamped.  A row without the source digest (the
    R_val loader identity, legacy harvests) keeps its whole id as the identity,
    which is what the rule required before bank rows existed.
    """
    state = row.get(state_key)
    source = row.get(source_key)
    if source is None or str(source) == "":
        return (str(state),)
    return (state_pool_index(state), str(source))


def assert_state_cluster_identity(rows: Iterable[Mapping[str, Any]], *, task_key: str = "task_id",
                                  episode_key: str = "episode", state_key: str = "initial_state_id",
                                  cell_key: str = "cell_id", source_key: str = "source_state_sha256",
                                  where: str = "rows") -> Dict[str, Any]:
    """Refuse to cluster by episode index unless the index IS the state draw.

    The corrected bootstrap resamples episode indices as if they named initial
    states.  That is only sound when, within a task, (a) one episode index names
    ONE state across every cell, evaluation seed and policy, and (b) distinct
    episode indices name DISTINCT states.  Rows that carry `initial_state_id`
    are checked against both; rows that do not carry it fall back on
    `STATE_IDENTITY_RULE` and are counted, never assumed away silently.

    2026-09-09: the first real R_test data refused this check and the data were
    right.  A field cell resets to its registered shift OF the banked draw, and
    the row records the digest of the state the policy actually saw, so one
    episode index legitimately carries one digest per cell and comparing whole
    digests across cells can never pass on a field campaign - it had only ever
    been exercised on fixtures whose cells shared a digest.  The identity the
    bootstrap needs is the draw, so across cells the key is the drawn state
    (`state_draw_identity`: the draw index together with the digest of the
    UNSHIFTED drawn row) and within a cell it stays the full digest.  Both
    directions of both rules are enforced in both places, and a row that carries
    no source digest keeps the old whole-id rule, so nothing is loosened for
    R_val, for legacy harvests, or for a cell that resets to the wrong state.

    Returns a report; raises `BootstrapDesignError` on any violation.
    """
    by_cell: Dict[Any, Dict[Any, Dict[Any, set]]] = {}
    by_task: Dict[Any, Dict[Any, set]] = {}
    n_with, n_without, n_source = 0, 0, 0
    for row in rows:
        state = row.get(state_key)
        if state is None or str(state) == "":
            n_without += 1
            continue
        n_with += 1
        if row.get(source_key) not in (None, ""):
            n_source += 1
        task, episode = row.get(task_key), row.get(episode_key)
        by_cell.setdefault(task, {}).setdefault(row.get(cell_key), {}).setdefault(episode, set()).add(str(state))
        by_task.setdefault(task, {}).setdefault(episode, set()).add(state_draw_identity(row, state_key, source_key))

    def _one_per_episode(by_episode: Mapping[Any, set], task: Any, cell: Any, unit: str) -> None:
        scope = "" if cell is None else " cell %r" % (cell,)
        for episode, values in sorted(by_episode.items(), key=lambda kv: str(kv[0])):
            if len(values) > 1:
                raise BootstrapDesignError(
                    "%s: task %r%s episode %r carries %d different %s values (%s). The bootstrap "
                    "clusters by initial state and reaches it through the episode index; that index is not a "
                    "state identity here, so the draw is refused rather than assumed."
                    % (where, task, scope, episode, len(values), unit, sorted(map(str, values))[:3]))
        claimed_by: Dict[Any, Any] = {}
        for episode, values in sorted(by_episode.items(), key=lambda kv: str(kv[0])):
            value = next(iter(values))
            if value in claimed_by and claimed_by[value] != episode:
                raise BootstrapDesignError(
                    "%s: task %r%s episodes %r and %r name the SAME initial state %s. Clustering by episode index "
                    "would split one state into two clusters and overstate the number of independent states; "
                    "refused." % (where, task, scope, claimed_by[value], episode, value))
            claimed_by[value] = episode

    for task, cells in sorted(by_cell.items(), key=lambda kv: str(kv[0])):
        for cell, by_episode in sorted(cells.items(), key=lambda kv: str(kv[0])):
            _one_per_episode(by_episode, task, cell, "initial_state_id")
    for task, by_episode in sorted(by_task.items(), key=lambda kv: str(kv[0])):
        _one_per_episode(by_episode, task, None, "drawn-state identity")
    cross_cell = "drawn_state" if n_source == n_with and n_with else ("mixed" if n_source else "whole_id")
    return {"rule": STATE_IDENTITY_RULE, "rows_with_state_id": n_with, "rows_without_state_id": n_without,
            "rows_with_source_state_digest": n_source,
            "tasks_checked": sorted((str(t) for t in by_task), key=str),
            "states_per_task": {str(t): len(set().union(*v.values())) for t, v in by_task.items()},
            "episodes_per_task": {str(t): len(v) for t, v in by_task.items()},
            "cells_per_task": {str(t): len(v) for t, v in by_cell.items()},
            "cross_cell_identity": cross_cell,
            "status": "CHECKED" if n_with else "UNCHECKED_LEGACY_ROWS"}


def resample_clusters(rng: np.random.Generator, labels: Sequence) -> tuple:
    """Top-level cluster resample (training seeds): `len(labels)` draws with
    replacement, returned as the labels themselves.  A single cluster is
    returned unchanged (nothing to resample)."""
    labels = tuple(labels)
    if len(labels) <= 1:
        return labels
    picks = rng.integers(0, len(labels), len(labels))
    return tuple(labels[int(i)] for i in picks)


# --------------------------------------------------------------------------- #
# Intervals and the max-T family
# --------------------------------------------------------------------------- #


def percentile_interval(draws, level: float = 0.95) -> List[float]:
    """Equal-tailed percentile interval (numpy linear interpolation, the
    convention every earlier generator in this repo used)."""
    arr = np.asarray(draws, dtype=float)
    tail = (1.0 - level) / 2.0 * 100.0
    lo, hi = np.percentile(arr, [tail, 100.0 - tail])
    return [float(lo), float(hi)]


def conservative_quantile(values, level: float) -> float:
    """The k-th order statistic with k = ceil((B + 1) * level), clipped to B.

    This is the conservative (never interpolated downward) empirical quantile;
    for B = 20000 and level 0.95 it is the 19001-st of 20000 sorted values.
    """
    arr = np.sort(np.asarray(values, dtype=float))
    b = arr.size
    if b == 0:
        raise BootstrapDesignError("quantile of an empty replicate set")
    k = int(math.ceil((b + 1) * level))
    k = max(1, min(k, b))
    return float(arr[k - 1])


def _as_replicates(name: str, values) -> np.ndarray:
    arr = np.asarray(values, dtype=float).reshape(-1)
    if arr.size < 2:
        raise BootstrapDesignError(f"contrast {name!r}: fewer than two replicates")
    if not np.all(np.isfinite(arr)):
        raise BootstrapDesignError(f"contrast {name!r}: nonfinite replicate")
    return arr


def studentized_max_t(points: Mapping[str, float], draws: Mapping[str, Iterable[float]],
                      contrast_order: Sequence[str], alpha: float = 0.05,
                      marginal_level: float = 0.95) -> dict:
    """Studentized max-|T| over the contrasts named in `contrast_order`.

    points[j]   point estimate theta_hat_j (from the unresampled data)
    draws[j]    the B replicate values theta*_bj, all of the same length B and
                produced by the SAME replicate draws for every j (joint)

    Returns a JSON-serialisable dict (python scalars/lists only).  For each
    studentized contrast j, with s_j the replicate standard deviation:

        T_b        = max_j |theta*_bj - theta_hat_j| / s_j
        c          = conservative (1 - alpha) quantile of T_b
        CI_sim_j   = theta_hat_j -+ c * s_j                (two-sided)
        c_upper    = conservative (1 - alpha) quantile of
                     max_j (theta_hat_j - theta*_bj) / s_j
        U_j        = theta_hat_j + c_upper * s_j           (one-sided upper)
        c_lower    = conservative (1 - alpha) quantile of
                     max_j (theta*_bj - theta_hat_j) / s_j
        L_j        = theta_hat_j - c_lower * s_j           (one-sided lower)

    The one-sided bounds use the reflected (basic-bootstrap) form: the
    distribution of theta_hat - theta is approximated by that of
    theta* - theta_hat, so P(theta_j <= U_j for all j) is controlled by the
    quantile of max_j (theta_hat_j - theta*_bj)/s_j.  The percentile-form
    critical value (max_j (theta*_bj - theta_hat_j)/s_j) is recorded as a
    sensitivity only; the two coincide for symmetric replicate distributions.

    Structural zeros: a contrast whose estimate AND every replicate are exactly
    zero is omitted from the studentization, reported as [0, 0], and counted.
    Degenerate nonzero (registered 2026-09-07): a contrast whose replicates are
    constant (SE at the floor) around a NONZERO estimate is omitted from the
    studentization, reported as the degenerate interval [estimate, estimate]
    (which excludes zero), flagged `degenerate_nonzero`, and counted; it still
    enters the family-wise extremes with its point.  If no contrast remains
    studentizable the critical values are None and nothing raises.  Only a
    nonfinite SE raises.
    """
    order = tuple(str(c) for c in contrast_order)
    if len(set(order)) != len(order):
        raise BootstrapDesignError("contrast_order has duplicates")
    if set(order) != set(points) or set(order) != set(draws):
        raise BootstrapDesignError(
            "contrast_order must name exactly the contrasts in points and draws: "
            f"order={sorted(order)} points={sorted(points)} draws={sorted(draws)}")
    if not 0.0 < alpha < 1.0:
        raise BootstrapDesignError("alpha must be in (0, 1)")

    estimates: Dict[str, float] = {}
    replicates: Dict[str, np.ndarray] = {}
    structural: List[str] = []
    n_rep = None
    for cid in order:
        theta = float(points[cid])
        if not math.isfinite(theta):
            raise BootstrapDesignError(f"contrast {cid!r}: nonfinite estimate")
        arr = _as_replicates(cid, draws[cid])
        if n_rep is None:
            n_rep = arr.size
        elif arr.size != n_rep:
            raise BootstrapDesignError(
                f"contrast {cid!r}: {arr.size} replicates, others have {n_rep}")
        estimates[cid] = theta
        replicates[cid] = arr
        if theta == 0.0 and np.all(arr == 0.0):
            structural.append(cid)

    # Degenerate nonzero: a contrast
    # whose replicate vector is constant (SE at the floor; a constant vector
    # has an SD of a few ulp, not exactly 0) around a NONZERO estimate.  It
    # arises from a permitted data pattern - both policies deterministic on
    # every state and seed in the certified cells, e.g. a collapsed candidate
    # at 0/60 against base at 60/60 - so it must not abort the frozen
    # analysis.  Its studentized T is undefined, so it is omitted from the
    # max-|T| family and reported as the degenerate interval [theta, theta],
    # which excludes zero.  Only a NONFINITE SE still raises.
    degenerate: List[str] = []
    ses: Dict[str, float] = {}
    for cid in order:
        if cid in structural:
            continue
        se = float(np.std(replicates[cid], ddof=1))
        if not math.isfinite(se):
            raise BootstrapDesignError(
                f"contrast {cid!r}: nonfinite bootstrap SE ({se!r}) around estimate {estimates[cid]}")
        if se <= SE_FLOOR * max(1.0, abs(estimates[cid])):
            degenerate.append(cid)
            continue
        ses[cid] = se
    studentized = [cid for cid in order if cid not in structural and cid not in degenerate]

    c_two = c_upper = c_lower = c_upper_pct = None
    if studentized:
        z = np.stack([(replicates[cid] - estimates[cid]) / ses[cid] for cid in studentized], axis=1)
        t_abs = np.max(np.abs(z), axis=1)
        t_upper = np.max(-z, axis=1)   # max_j (theta_hat_j - theta*_bj)/s_j
        t_lower = np.max(z, axis=1)    # max_j (theta*_bj - theta_hat_j)/s_j
        level = 1.0 - alpha
        c_two = conservative_quantile(t_abs, level)
        c_upper = conservative_quantile(t_upper, level)
        c_lower = conservative_quantile(t_lower, level)
        c_upper_pct = c_lower  # percentile-form critical value for an upper bound

    contrasts = []
    for cid in order:
        theta = estimates[cid]
        if cid in structural:
            contrasts.append({
                "contrast_id": cid,
                "estimate": 0.0,
                "bootstrap_se": 0.0,
                "structural_zero": True,
                "marginal_ci95": [0.0, 0.0],
                "simultaneous_ci95": [0.0, 0.0],
                "simultaneous_upper95": 0.0,
                "simultaneous_lower95": 0.0,
            })
            continue
        if cid in degenerate:
            # Degenerate nonzero: constant replicates around a nonzero estimate.
            # Its T is undefined; the interval is the point itself, on every
            # side, and it excludes zero.
            contrasts.append({
                "contrast_id": cid,
                "estimate": theta,
                "bootstrap_se": 0.0,
                "structural_zero": False,
                "degenerate_nonzero": True,
                "marginal_ci95": [theta, theta],
                "simultaneous_ci95": [theta, theta],
                "simultaneous_upper95": theta,
                "simultaneous_lower95": theta,
            })
            continue
        se = ses[cid]
        contrasts.append({
            "contrast_id": cid,
            "estimate": theta,
            "bootstrap_se": se,
            "structural_zero": False,
            "degenerate_nonzero": False,
            "marginal_ci95": percentile_interval(replicates[cid], marginal_level),
            "simultaneous_ci95": [theta - c_two * se, theta + c_two * se],
            "simultaneous_upper95": theta + c_upper * se,
            "simultaneous_lower95": theta - c_lower * se,
        })

    # Degenerate contrasts take part in the family-wise extremes with their
    # point (a deterministic loss across every state and seed is a loss).
    uppers = [c["simultaneous_upper95"] for c in contrasts if not c["structural_zero"]]
    lowers = [c["simultaneous_lower95"] for c in contrasts if not c["structural_zero"]]
    max_upper = max(uppers) if uppers else None
    min_lower = min(lowers) if lowers else None
    return {
        "alpha": float(alpha),
        "marginal_level": float(marginal_level),
        "n_replicates": int(n_rep or 0),
        "n_contrasts": len(order),
        "n_studentized": len(studentized),
        "n_structural_zero": len(structural),
        "structural_zero_contrasts": list(structural),
        "n_degenerate_nonzero": len(degenerate),
        "degenerate_nonzero_contrasts": list(degenerate),
        "degenerate_nonzero_rule": ("constant replicates (SE <= %g * max(1, |estimate|)) around a nonzero estimate: omitted from "
                                    "studentization, reported as the degenerate interval [estimate, estimate], counted as excluding "
                                    "zero" % SE_FLOOR),
        "contrast_order": list(order),
        "quantile_rule": "order statistic k = ceil((B + 1) * (1 - alpha)) of the max statistic (conservative)",
        "critical_value_two_sided": c_two,
        "critical_value_upper": c_upper,
        "critical_value_lower": c_lower,
        "critical_value_upper_percentile_form_sensitivity": c_upper_pct,
        "max_simultaneous_upper95": max_upper,
        "min_simultaneous_lower95": min_lower,
        "familywise_all_below_zero": bool(max_upper is not None and max_upper < 0.0),
        "familywise_all_above_zero": bool(min_lower is not None and min_lower > 0.0),
        "contrasts": contrasts,
    }


__all__ = [
    "BootstrapDesignError",
    "SAMPLING_UNIT",
    "STATE_CLUSTER_KEY",
    "STATE_CLUSTER_SLOT",
    "STATE_IDENTITY_RULE",
    "SharedOutcomeResamplingPlan",
    "assert_state_cluster_identity",
    "state_pool_index",
    "state_draw_identity",
    "cell_key",
    "conservative_quantile",
    "draw_evaluation_plan",
    "percentile_interval",
    "resample_clusters",
    "studentized_max_t",
]
