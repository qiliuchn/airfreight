"""Drone coverage for many address classes: the inverse parcel-count rule.

An address class ``j`` has a share ``pi_j`` of all addresses, ``n_j`` parcels
and ``k_j`` drone-eligible parcels. Drones serve the eligible parcels of class
``j`` within radius ``l_j`` of each hub. A class is *clearable* when
``k_j == n_j``: serving it removes the truck stop.

For a fixed active network, the optimal radii satisfy

    l_j = clip((B_M - D) / K + V_j / (n_j K)),     clearable classes,
    l_0 = clip((B_M - D) / K),                      other classes,

where ``B_M`` is the truck saving per parcel when the visit remains, ``D + K l``
the marginal drone cost, and ``V_j = g_T s_T + b_T psi_j`` the truck time and
driving saved per removed stop. ``psi_j`` is the exact local distance saved per
stop in the Beardwood-Halton-Hammersley approximation, given which other
classes are served farther out. It is at least half the mean local driving per
stop, ``lambda_0 sigma / 2``. When drone-fleet workload binds, its shadow price ``nu``
raises both ``D`` and ``K``.

Costs are USD per original parcel, as in :mod:`airfreight.selective`, whose
two-class model this generalizes. The local-routing term integrates the
square-root law over the nested service disks exactly.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np

from .params import Scenario


@dataclass(frozen=True)
class AddressClass:
    share: float
    parcels: float
    eligible: float

    @property
    def clearable(self) -> bool:
        return self.eligible > 0 and self.eligible == self.parcels


@dataclass(frozen=True)
class RuleRadii:
    radii_km: np.ndarray
    savings_per_parcel: np.ndarray
    stop_values: np.ndarray
    local_km_per_stop: np.ndarray
    base_saving: float
    marginal_fixed: float
    marginal_per_km: float
    theta: float
    iota: float
    nu: float = 0.


class ClearanceModel:
    """Multi-class cost model for one active hub density ``rho``."""

    def __init__(self, sc: Scenario, classes: Sequence[AddressClass], rho: float):
        shares = np.array([c.share for c in classes], float)
        if np.any(shares <= 0) or abs(shares.sum() - 1) > 1e-9:
            raise ValueError("Address-class shares must be positive and sum to one")
        # Classes with no eligible parcel are truck-only addresses: they shape
        # the stop density but never receive drones (e_j = 0).
        if any(not 0 <= c.eligible <= c.parcels or c.parcels <= 0 for c in classes):
            raise ValueError("Each class needs parcels > 0 and 0 <= eligible <= parcels")
        t, d, z, h, pe = sc.truck, sc.drone, sc.zone, sc.hub, sc.economy.p_energy
        self.sc, self.classes, self.rho = sc, list(classes), rho
        self.pi = shares
        self.n = np.array([c.parcels for c in classes], float)
        self.k = np.array([c.eligible for c in classes], float)
        self.clear = np.array([c.clearable for c in classes])
        self.sigma = float(self.pi @ self.n)
        self.e = self.pi * self.k / self.sigma
        self.gT, self.bT = t.gamma(), t.beta(pe)
        self.M = 2 * z.circuity * z.linehaul_km
        self.U = t.shift_hours - self.M / t.v
        if self.U <= 0:
            raise ValueError("Truck shift must exceed the depot round trip")
        self.lam0 = z.k_local * z.circuity / math.sqrt(self.sigma * z.demand_density)
        self.L = (math.pi * rho) ** -0.5
        self.lR = d.range_km / (2 * z.air_circuity)
        self.upper = min(1., (self.lR / self.L) ** 2)
        self.K0 = 2 * z.air_circuity * d.beta(pe)
        self.b = 4 * z.air_circuity * d.beta(pe) / (3 * math.sqrt(math.pi * rho))
        self.t_air = 4 * z.air_circuity / (3 * d.v * math.sqrt(math.pi * rho))
        self.d0 = d.gamma() * d.sortie_fixed_h + pe * d.sortie_fixed_kwh + self.M * self.bT / h.replenish_parcels_per_trip
        self.J = z.circuity * self.bT * math.sqrt(rho) / z.demand_density
        self.l = z.circuity * self.bT / (h.replenish_parcels_per_trip * math.sqrt(rho))
        self.hub = h.cost_per_day * rho / z.demand_density
        self.W = rho * h.target_utilisation * h.max_drones * h.open_hours * d.availability / z.demand_density

    # --- cost components ---------------------------------------------------
    def local_factor(self, a: np.ndarray) -> float:
        """Exact integral of sqrt(remaining stop density) over the cell."""
        idx = [j for j in np.argsort(-a) if self.clear[j] and a[j] > 0]
        removed = 0.
        cuts = [a[j] for j in idx] + [0.]
        p = 1 - (cuts[0] if idx else 0.)
        for m, j in enumerate(idx):
            removed += self.pi[j]
            p += (cuts[m] - cuts[m + 1]) * math.sqrt(max(1 - removed, 0.))
        return p

    def parts(self, a: np.ndarray):
        t = self.sc.truck
        phi = float(self.e @ a)
        q = 1 - float(self.pi[self.clear] @ a[self.clear])
        h = t.stop_time_h * q / self.sigma + t.parcel_time_h * (1 - phi)
        p = self.local_factor(a)
        load, hours = (1 - phi) / t.capacity, (h + self.lam0 * p / t.v) / self.U
        truck = self.gT * h + self.bT * self.lam0 * p + self.M * self.bT * max(load, hours)
        flight = float(self.e @ np.maximum(a, 0) ** 1.5)
        drone = self.d0 * phi + self.b * flight
        repl = max(self.J - self.l * phi, 0.)
        work = (self.sc.drone.sortie_fixed_h * phi + self.t_air * flight) / self.W
        return dict(truck=truck, drone=drone, repl=repl, hub=self.hub, phi=phi,
                    load=load, hours=hours, utilization=work)

    def cost(self, a: np.ndarray) -> float:
        c = self.parts(a)
        return c['truck'] + c['drone'] + c['repl'] + c['hub']

    def truck_only(self) -> float:
        return self.parts(np.zeros(len(self.pi)))['truck']

    # --- the rule ----------------------------------------------------------
    def _rates(self, a: np.ndarray):
        c = self.parts(a)
        theta = 1. if c['load'] > c['hours'] else 0.
        iota = 1. if self.J - self.l * c['phi'] > 0 else 0.
        return self._rates_at(theta, iota)

    def _rates_at(self, theta: float, iota: float, nu: float = 0.):
        """Rule rates for given multipliers; theta and iota may be fractional at a tie."""
        t = self.sc.truck
        g_hat = self.gT + (1 - theta) * self.M * self.bT / self.U
        b_hat = self.bT + (1 - theta) * self.M * self.bT / (self.U * t.v)
        B0 = g_hat * t.parcel_time_h + theta * self.M * self.bT / t.capacity
        D = self.d0 - iota * self.l + nu * self.sc.drone.sortie_fixed_h
        K = self.K0 + 2 * self.sc.zone.air_circuity * nu / self.sc.drone.v
        return theta, iota, g_hat, b_hat, B0, D, K

    def _block_saving(self, block, outside, g_hat, b_hat, B0):
        """Truck saving per parcel when a block of clearable classes is extended.

        ``outside`` is the share of addresses already cleared farther out. The
        block's stops are removed together, so the square-root law is applied
        to the whole block (exactly, not as a derivative).
        """
        t = self.sc.truck
        pi_G = float(self.pi[block].sum())
        e_G = float(self.e[block].sum())
        drive = self.lam0 * (math.sqrt(1 - outside) - math.sqrt(max(1 - outside - pi_G, 0.)))
        stop = g_hat * t.stop_time_h * pi_G / self.sigma + b_hat * drive
        psi = drive * self.sigma / pi_G
        return B0 + stop / e_G, g_hat * t.stop_time_h + b_hat * psi, psi

    def rule(self, a: np.ndarray, theta: float | None = None,
             iota: float | None = None, nu: float = 0.) -> RuleRadii:
        """Radii implied by the rule at coverage ``a``, pooling tied classes.

        The multipliers are read off ``a`` unless given; give them at a tie,
        where ``a`` alone does not determine them.
        """
        rates = self._rates(a) if theta is None else self._rates_at(theta, iota, nu)
        theta, iota, g_hat, b_hat, B0, D, K = rates
        lbar = min(self.L, self.lR)
        B = np.full(len(self.pi), B0)
        V = np.zeros(len(self.pi))
        psi = np.zeros(len(self.pi))
        clear = [j for j in np.argsort(-a, kind='stable') if self.clear[j]]
        outside, i = 0., 0
        while i < len(clear):
            block = [clear[i]]
            while i + len(block) < len(clear) and abs(a[clear[i + len(block)]] - a[clear[i]]) < 1e-9:
                block.append(clear[i + len(block)])
            saving, value, ps = self._block_saving(block, outside, g_hat, b_hat, B0)
            B[block], V[block], psi[block] = saving, value, ps
            outside += float(self.pi[block].sum())
            i += len(block)
        radii = np.clip((B - D) / K, 0., lbar)
        return RuleRadii(radii, B, V, psi, B0, D, K, theta, iota, nu)

    @staticmethod
    def _multiplier(evaluate, tol: float = 1e-13):
        """Multiplier in [0, 1] of a two-branch maximum, with its results.

        ``evaluate(m)`` returns ``(slack, results)``, where ``slack`` falls as
        ``m`` rises. The multiplier is 1 if the first branch still applies at 1,
        0 if the second applies at 0, and otherwise the tie, found by bisection.
        Returns the multiplier and the results at that value.
        """
        slack, results = evaluate(1.)
        if slack >= 0:
            return 1., results
        slack, results = evaluate(0.)
        if slack <= 0:
            return 0., results
        lo, hi = 0., 1.
        while hi - lo > tol:
            mid = (lo + hi) / 2
            if evaluate(mid)[0] > 0:
                lo = mid
            else:
                hi = mid
        m = (lo + hi) / 2
        return m, evaluate(m)[1]

    def _coverage_at(self, theta: float, iota: float, nu: float = 0.) -> np.ndarray:
        """Coverage minimizing the Lagrangian for given multipliers.

        Orders clearable classes by parcel count and pools adjacent classes
        whose radii would violate that order.
        """
        lbar = min(self.L, self.lR)
        order = sorted(np.flatnonzero(self.clear), key=lambda j: (self.n[j], -self.pi[j]))
        _, _, g_hat, b_hat, B0, D, K = self._rates_at(theta, iota, nu)
        blocks = [[j] for j in order]
        while True:
            outside, radii = 0., []
            for blk in blocks:
                saving = self._block_saving(blk, outside, g_hat, b_hat, B0)[0]
                radii.append(min(lbar, max(0., (saving - D) / K)))
                outside += float(self.pi[blk].sum())
            bad = next((m for m in range(1, len(blocks)) if radii[m] > radii[m - 1] + 1e-12), None)
            if bad is None:
                break
            blocks[bad - 1:bad + 1] = [blocks[bad - 1] + blocks[bad]]
        a = np.zeros(len(self.pi))
        for blk, r in zip(blocks, radii):
            a[blk] = (r / self.L) ** 2
        a[~self.clear] = (min(lbar, max(0., (B0 - D) / K)) / self.L) ** 2
        return a

    def radii_before_cap(self, rule: RuleRadii) -> np.ndarray:
        """Each class's rule radius before the cell and range caps.

        ``rule.savings_per_parcel`` cannot be used for this: classes tied at the
        cap share one block there, so their values are averaged. Here classes are
        pooled only where the uncapped radii break the parcel-count order. Classes
        with no eligible parcel get zero.
        """
        order = sorted(np.flatnonzero(self.clear), key=lambda j: (self.n[j], -self.pi[j]))
        _, _, g_hat, b_hat, B0, D, K = self._rates_at(rule.theta, rule.iota, rule.nu)
        blocks = [[j] for j in order]
        while True:
            outside, radii = 0., []
            for blk in blocks:
                saving = self._block_saving(blk, outside, g_hat, b_hat, B0)[0]
                radii.append(max(0., (saving - D) / K))
                outside += float(self.pi[blk].sum())
            bad = next((m for m in range(1, len(blocks)) if radii[m] > radii[m - 1] + 1e-12), None)
            if bad is None:
                break
            blocks[bad - 1:bad + 1] = [blocks[bad - 1] + blocks[bad]]
        out = np.full(len(self.pi), max(0., (B0 - D) / K))
        out[self.k == 0] = 0.
        for blk, r in zip(blocks, radii):
            out[blk] = r
        return out

    def rule_pav(self) -> tuple[RuleRadii, np.ndarray]:
        """Algorithm 1: the rule's radii at the optimal multipliers.

        The Lagrangian's minimum is concave in the multipliers and its slopes
        are the slacks below, so each slack falls as its multiplier rises and
        bisection finds a tie. Nesting the search handles a double tie. The
        workload falls as ``nu`` rises, so bisection also finds the ``nu`` at
        which it equals capacity.
        """
        def search(nu: float):
            def hub_slack(iota: float, theta: float):
                a = self._coverage_at(theta, iota, nu)
                return self.J - self.l * float(self.e @ a), a

            def tour_slack(theta: float):
                iota, a = self._multiplier(lambda iota: hub_slack(iota, theta))
                c = self.parts(a)
                return c['load'] - c['hours'], (iota, a)

            theta, (iota, a) = self._multiplier(tour_slack)
            return theta, iota, a

        def over_capacity(nu: float) -> bool:
            return self.parts(search(nu)[2])['utilization'] > 1

        nu = 0.
        if over_capacity(nu):
            lo, hi = 0., 1.
            while over_capacity(hi):
                lo, hi = hi, 2 * hi
            while hi - lo > 1e-10:
                mid = (lo + hi) / 2
                if over_capacity(mid):
                    lo = mid
                else:
                    hi = mid
            nu = hi
        theta, iota, a = search(nu)
        return self.rule(a, theta, iota, nu), a

    def exact_optimum(self) -> np.ndarray:
        """Global optimum: one convex program per ordering of clearable radii.

        Within an ordering the local-driving factor is linear in coverage, so
        each subproblem is convex; the minimum over orderings is global.
        """
        from itertools import permutations
        from scipy.optimize import minimize
        t = self.sc.truck
        J = len(self.pi)
        clear = list(np.flatnonzero(self.clear))
        best, best_cost = np.zeros(J), self.cost(np.zeros(J))
        for perm in permutations(clear):
            S, coef = 0., np.zeros(J)
            for j in perm:
                coef[j] = math.sqrt(1 - S) - math.sqrt(max(1 - S - self.pi[j], 0.))
                S += self.pi[j]
            # p = 1 - coef @ a inside the cone a[perm0] >= a[perm1] >= ...
            def obj(x):
                a = x[:J]
                return (self.gT * (t.stop_time_h * (1 - self.pi[self.clear] @ a[self.clear]) / self.sigma
                                   + t.parcel_time_h * (1 - self.e @ a))
                        + self.bT * self.lam0 * (1 - coef @ a) + self.M * self.bT * x[J]
                        + self.d0 * (self.e @ a) + self.b * (self.e @ np.maximum(a, 0) ** 1.5) + x[J + 1] + self.hub)
            def hrs(a):
                h = t.stop_time_h * (1 - self.pi[self.clear] @ a[self.clear]) / self.sigma + t.parcel_time_h * (1 - self.e @ a)
                return (h + self.lam0 * (1 - coef @ a) / t.v) / self.U
            cons = [{'type': 'ineq', 'fun': lambda x: x[J] - (1 - self.e @ x[:J]) / t.capacity},
                    {'type': 'ineq', 'fun': lambda x: x[J] - hrs(x[:J])},
                    {'type': 'ineq', 'fun': lambda x: x[J + 1] - (self.J - self.l * (self.e @ x[:J]))},
                    {'type': 'ineq', 'fun': lambda x: 1 - self.parts(np.clip(x[:J], 0, None))['utilization']}]
            for u, v in zip(perm[:-1], perm[1:]):
                cons.append({'type': 'ineq', 'fun': lambda x, u=u, v=v: x[u] - x[v]})
            for start in (0.5 * self.upper, 0.05 * self.upper, self.upper):
                x0 = np.r_[np.full(J, start), 1., 1.]
                res = minimize(obj, x0, method='SLSQP', constraints=cons,
                               bounds=[(0., self.upper)] * J + [(0., None), (0., None)],
                               options={'ftol': 1e-14, 'maxiter': 2000})
                a = np.clip(res.x[:J], 0., self.upper)
                if self.parts(a)['utilization'] <= 1 + 1e-9 and self.cost(a) < best_cost - 1e-15:
                    best, best_cost = a, self.cost(a)
        return best


__all__ = ["AddressClass", "ClearanceModel", "RuleRadii"]
