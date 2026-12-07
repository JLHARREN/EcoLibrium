'''
Thrust allocation as linear programs, for the DP capability envelope.

The force of a tunnel or azimuth thruster is linear in its thrust vector (the
loss factor depends on the environment only), so the force and moment balance
is linear in the thrust components:
    tunnel thruster:   one signed thrust T along its fixed direction,
                       -u_min C_rev <= T <= u_max C   (C = maximum thrust x loss factor)
    azimuth thruster:  thrust vector (Tx, Ty) in a disk of radius u_max C, restricted
                       to the allowed sectors (outside the forbidden zones).
The disk is replaced by an inscribed polygon (N_POLYGON sides, conservative by
1 - cos(180/N_POLYGON) = 0.1 %). An allowed region with forbidden zones is not
convex, but it is the union of convex pieces (sectors of at most 180 deg), so
the allocation is one LP per combination of pieces. This finds the global
answer to "can the thrusters balance the load", unlike a local or evolutionary
search over (u, azimuth), whose residual has many local minima.

Balance: every force/moment component with a non-zero weight must balance within
a box slack of target / sqrt(n_components), so the weighted 2-norm of the
residual is at most target (the same criterion as the other optimisers).
Objective: sum of thrust ratios (keeps the allocation sensible, not optimal power).

The solution is converted back to the state variables (u, azimuth) and evaluated
through the force modules, so the residual reported is that of the real model.

20261207 initial version
'''

import itertools

import numpy as np
from scipy.optimize import linprog

import force_modules.thrusters as thrusters

N_POLYGON = 72


def convex_pieces(sectors):
    '''allowed sectors [(start, end)] in [0, 360) -> convex pieces (width <= 180 deg),
    a sector across 0 deg is joined first'''
    s = sorted(sectors)
    if len(s) > 1 and s[0][0] <= 0.0 and s[-1][1] >= 360.0:
        s = [(s[-1][0], s[0][1] + 360.0)] + s[1:-1]
    if s == [(0.0, 360.0)]:
        return [None]                       # full disk, convex
    pieces = []
    for a, b in s:
        n = int(np.ceil((b - a) / 180.0 - 1e-9))
        edges = np.linspace(a, b, n + 1)
        pieces += list(zip(edges[:-1], edges[1:]))
    return pieces


class LPAllocation():
    '''
    thrust allocation by linear programming; usable() says whether the
    configuration is suitable (only thrusters vary, all their variables free)
    '''

    def __init__(self, config, force_modules, names, bounds, varying):
        self.config, self.fm, self.names = config, force_modules, names
        self.bounds = dict(zip(names, bounds))
        self.varying = varying
        self.reason = self._check()

    def usable(self):
        return self.reason is None

    def _check(self):
        self.thr = []
        for n in self.varying:
            m = self.fm[n]
            if not isinstance(m, (thrusters.TunnelThruster, thrusters.AzimuthThruster)):
                return f'{n} is not a tunnel or azimuth thruster'
            ids = {v: k for k, v in m.state_variables.items()}   # local variable -> state id
            if 'u' not in ids or ids['u'] not in self.bounds:
                return f'thrust ratio of {n} is not optimised'
            umin, umax = self.bounds[ids['u']]
            if isinstance(m, thrusters.AzimuthThruster):
                if 's' not in ids or ids['s'] not in self.bounds:
                    return f'azimuth of {n} is not optimised'
                if self.bounds[ids['s']][0] > 0 or self.bounds[ids['s']][1] < 1:
                    return f'azimuth of {n} must range over [0, 1]'
                if umin > 0:
                    return f'thrust ratio of {n} has a minimum above 0'
                m.angle(self.fm)            # sets m.sectors
                self.thr.append(dict(name=n, m=m, kind='az', u=ids['u'], s=ids['s'], umax=umax,
                                     pieces=convex_pieces(m.sectors)))
            else:
                self.thr.append(dict(name=n, m=m, kind='tunnel', u=ids['u'], umin=umin, umax=umax))
        return None

    @staticmethod
    def _unit_load(m, fx, fy):
        '''force and moment (6) of thruster m for a thrust vector (fx, fy)'''
        m.F = [fx, fy, 0.0]
        m.calcM()
        return np.array([*m.F, *m.M], dtype=float)

    def solve(self, env, F_env, M_env, target):
        '''
        returns the state values {state id: value} of the best allocation, or None if
        no combination of convex pieces balances the load
        '''
        w = np.concatenate([self.config['Weights_F'], self.config['Weights_M']]).astype(float)
        rows = np.nonzero(w)[0]
        load = np.concatenate([F_env, M_env])[rows]
        slack = target / np.sqrt(len(rows)) / w[rows]

        # variables: tunnel -> T;  azimuth -> Tx, Ty, t (t >= |T|, for the objective)
        cols, A_cols, bnds, cost = [], [], [], []
        for t in self.thr:
            m = t['m']
            eta = m.efficiency(env)
            if t['kind'] == 'tunnel':
                d = np.radians(m.direction)
                C, Cr = m.T_max * eta, m.T_rev * eta
                lo = t['umin'] * (Cr if t['umin'] < 0 else C)
                t.update(C=C, Cr=Cr, col=len(cols))
                cols.append(t['name'])
                A_cols.append(self._unit_load(m, np.cos(d), np.sin(d))[rows])
                bnds.append((lo, t['umax'] * C))
                cost.append(1.0 / max(C, Cr, 1.0))
            else:
                C = m.T_max * eta
                t.update(C=C, col=len(cols))
                cols += [t['name'] + '.x', t['name'] + '.y', t['name'] + '.t']
                A_cols += [self._unit_load(m, 1.0, 0.0)[rows], self._unit_load(m, 0.0, 1.0)[rows],
                           np.zeros(len(rows))]
                R = t['umax'] * C
                bnds += [(-R, R), (-R, R), (0.0, R)]
                cost += [0.0, 0.0, 1.0 / max(C, 1.0)]
        nv = len(cols)
        A_bal = np.array(A_cols).T                    # rows x nv
        # thrusters balance the environment: -slack <= A_bal T + load <= slack
        A_ub0 = np.vstack([A_bal, -A_bal])
        b_ub0 = np.concatenate([slack - load, slack + load])

        # disk polygon: cos(k) Tx + sin(k) Ty <= R cos(pi/N);  t >= cos(k) Tx + sin(k) Ty
        ang = 2 * np.pi * np.arange(N_POLYGON) / N_POLYGON
        disk_A, disk_b = [], []
        az = [t for t in self.thr if t['kind'] == 'az']
        for t in az:
            c = t['col']
            R = t['umax'] * t['C'] * np.cos(np.pi / N_POLYGON)
            for a in ang:
                row = np.zeros(nv); row[c], row[c+1] = np.cos(a), np.sin(a)
                disk_A.append(row); disk_b.append(R)
                row = row.copy(); row[c+2] = -1.0
                disk_A.append(row); disk_b.append(0.0)

        best = None
        for combo in itertools.product(*[t['pieces'] for t in az]):
            A, b = list(disk_A), list(disk_b)
            for t, piece in zip(az, combo):
                if piece is None:
                    continue
                c = t['col']
                a1, a2 = np.radians(piece[0]), np.radians(piece[1])
                # inside the cone a1..a2: left of ray a1, right of ray a2
                row = np.zeros(nv); row[c], row[c+1] = np.sin(a1), -np.cos(a1)
                A.append(row); b.append(0.0)
                row = np.zeros(nv); row[c], row[c+1] = -np.sin(a2), np.cos(a2)
                A.append(row); b.append(0.0)
            res = linprog(cost, A_ub=np.vstack([A_ub0, *A]) if A else A_ub0,
                          b_ub=np.concatenate([b_ub0, b]), bounds=bnds, method='highs')
            if res.status == 0 and (best is None or res.fun < best.fun):
                best = res
        if best is None:
            return None
        return self._to_state(best.x)

    def _to_state(self, x):
        state = {}
        for t in self.thr:
            c = t['col']
            if t['kind'] == 'tunnel':
                T = x[c]
                state[t['u']] = T / t['C'] if T >= 0 else (T / t['Cr'] if t['Cr'] > 0 else 0.0)
            else:
                Tx, Ty = x[c], x[c+1]
                T = np.hypot(Tx, Ty)
                state[t['u']] = min(T / t['C'], t['umax']) if t['C'] > 0 else 0.0
                state[t['s']] = self._azimuth_state(t['m'], np.degrees(np.arctan2(Ty, Tx)) % 360.0)
        return state

    @staticmethod
    def _azimuth_state(m, angle):
        '''inverse of AzimuthThruster.angle(): position in [0, 1) along the allowed sectors'''
        # sectors are half-open [a, b) in angle(): a sector end maps to just inside the sector
        eps = 1e-9
        done = 0.0
        best, dist = 0.0, np.inf
        for a, b in m.sectors:
            if a <= angle <= b:
                return (done + min(angle - a, b - a - eps)) / m.allowed
            # numerically just outside a sector (on a forbidden-zone edge): nearest end
            for edge, pos in ((a, done), (b, done + b - a - eps)):
                d = min(abs(angle - edge), 360.0 - abs(angle - edge))
                if d < dist:
                    best, dist = pos / m.allowed, d
            done += b - a
        return best
