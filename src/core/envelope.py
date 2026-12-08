'''
DP capability envelope: for each environment direction, the highest wind speed
at which the thrusters can still balance the environmental loads.

Wind, waves and current come from the same direction (waves optionally with an
offset). The wave height and period follow the wind speed through a sea state
table (e.g. IMCA North Sea), the current is constant. For each wind speed the
thrust allocation is solved by minimising the residual of the force and moment
equilibrium over the optimised state variables (thrust ratios, azimuths); the
wind speed is found by bisection.

The force modules that do not depend on the optimised variables (wind, waves,
current, dynamic allowance) are evaluated once per wind speed, only the
thrusters on every call of the optimiser.

Optimisers (<optimizer> in the envelope section):
  lp     (default) linear programs, see core/allocation_lp.py: global answer, about
         a millisecond per LP. Needs only tunnel/azimuth thrusters to vary;
         otherwise falls back to "local".
  local  L-BFGS-B from several start points (the previous solution first, then
         Sobol points); stops as soon as the residual is within the tolerance, or
         after a few starts if it stays clearly above it. Can miss feasible
         allocations: the residual has many local minima (forbidden zones).
  de     differential evolution, slow, and can also miss feasible allocations.

20261207 initial version
20261207 cached environmental loads, LP allocation (default), multi-start local optimiser
'''

import copy
import os
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution, minimize
from scipy.stats import qmc

import inout.readconfig   # noqa: F401  load before the force modules (they import each other through it)
import force_modules.thrusters as thrusters

KN = 0.514444   # m/s per knot

# local optimiser: after MIN_STARTS start points, a residual above INFEASIBLE_FACTOR
# times the tolerance counts as infeasible without trying the remaining start points
MIN_STARTS = 4
INFEASIBLE_FACTOR = 2.0


def read_sea_state_table(filename):
    '''table "wind_kn Hs_m Tp_s", sorted by wind speed'''
    df = pd.read_csv(filename, sep=r'\s+', comment='#', names=['wind_kn', 'Hs_m', 'Tp_s'])
    return df.sort_values('wind_kn').drop_duplicates('wind_kn').reset_index(drop=True)


def sea_state(table, wind_kn):
    '''Hs, Tp for a wind speed. Below the table, Hs decreases linearly to 0 at 0 kn.'''
    w, hs, tp = table['wind_kn'].values, table['Hs_m'].values, table['Tp_s'].values
    if wind_kn < w[0]:
        return hs[0] * wind_kn / w[0], tp[0]
    return float(np.interp(wind_kn, w, hs)), float(np.interp(wind_kn, w, tp))


def set_environment(env, E, direction, wind_kn):
    env['TWS_ms'] = wind_kn * KN
    env['TWD_deg'] = direction
    if 'current_dir_deg' in env:
        fixed = E.get('current_direction_deg')
        env['current_dir_deg'] = direction if fixed is None else fixed
    if 'mainwavedir_deg' in env:
        fixed = E.get('wave_direction_deg')
        env['mainwavedir_deg'] = ((direction + E['wave_offset_deg']) if fixed is None else fixed) % 360.0
        if E['sea_state'] is not None:
            env['waveHs_m'], env['waveTp_s'] = sea_state(E['sea_state'], wind_kn)


def environment_load(config, force_modules):
    '''weighted norm of the loads of all force modules that are not thrusters (after an evaluation)'''
    F, M = np.zeros(3), np.zeros(3)
    for fm in force_modules.values():
        if not isinstance(fm, thrusters.Thruster):
            F += fm.F
            M += fm.M
    return np.linalg.norm([*np.multiply(F, config['Weights_F']), *np.multiply(M, config['Weights_M'])])


def _varying_modules(force_modules, names):
    '''names of the force modules that depend on the optimised variables, directly or
    through a module they read (dynamic allowance: attribute "modules")'''
    varying = {n for n, fm in force_modules.items() if set(fm.state_variables) & set(names)}
    changed = True
    while changed:
        changed = False
        for n, fm in force_modules.items():
            if n not in varying and set(getattr(fm, 'modules', [])) & varying:
                varying.add(n)
                changed = True
    return varying


class Residual():
    '''
    weighted residual of the force and moment equilibrium as a function of the
    optimised variables. The modules that do not depend on them are evaluated once
    (in the order of the config file), the others on every call. After a call, the
    ship state and all force modules correspond to the given variables.
    '''

    def __init__(self, config, ship, env, ship_state, force_modules, names):
        self.config, self.ship, self.env = config, ship, env
        self.ship_state, self.force_modules, self.names = ship_state, force_modules, names
        varying = _varying_modules(force_modules, names)
        self.varying = [fm for n, fm in force_modules.items() if n in varying]
        self.F0, self.M0 = np.zeros(3), np.zeros(3)
        for n, fm in force_modules.items():
            if n not in varying:
                fm.update_state_variables(ship_state)
                F, M = fm.calc(config, ship, env, force_modules)
                self.F0 += F
                self.M0 += M
        self.wF, self.wM = np.asarray(config['Weights_F']), np.asarray(config['Weights_M'])

    def __call__(self, x):
        for k, v in zip(self.names, x):
            self.ship_state[k] = v
        F, M = self.F0.copy(), self.M0.copy()
        for fm in self.varying:
            fm.update_state_variables(self.ship_state)
            Fi, Mi = fm.calc(self.config, self.ship, self.env, self.force_modules)
            F += Fi
            M += Mi
        return np.linalg.norm(np.concatenate([F * self.wF, M * self.wM]))


class Allocation():
    '''solves the thrust allocation for one environment'''

    def __init__(self, config, ship, env, ship_state, force_modules, opt_var_names, opt_var_bounds, E):
        self.config, self.ship, self.env = config, ship, env
        self.ship_state, self.force_modules = ship_state, force_modules
        self.names, self.bounds, self.E = opt_var_names, opt_var_bounds, E
        self.lp = None
        if E['optimizer'] == 'lp':
            from core.allocation_lp import LPAllocation
            lp = LPAllocation(config, force_modules, opt_var_names, opt_var_bounds,
                              _varying_modules(force_modules, opt_var_names))
            if lp.usable():
                self.lp = lp
            else:
                print(f'  LP allocation not possible ({lp.reason}), using the local optimiser', flush=True)
                E['optimizer'] = 'local'

    def solve(self, direction, wind_kn, x0=None):
        '''returns (feasible, x, residual, load)'''
        set_environment(self.env, self.E, direction, wind_kn)
        lo = np.array([b[0] for b in self.bounds], dtype=float)
        hi = np.array([b[1] for b in self.bounds], dtype=float)
        start = [self.ship_state[k] for k in self.names] if x0 is None else x0
        start = np.clip(start, lo, hi)

        # evaluates the environmental loads once
        r = Residual(self.config, self.ship, self.env, self.ship_state, self.force_modules, self.names)
        load = environment_load(self.config, self.force_modules)
        target = max(self.E['tolerance'] * load, self.config['EquilibriumCriterion'])

        if self.lp is not None:
            # residual target slightly reduced: the LP solution is evaluated through the force modules
            state = self.lp.solve(self.env, r.F0, r.M0, 0.9 * target)
            if state is None:
                residual = np.inf
                x = start
                r(x)
            else:
                x = np.array([state[k] for k in self.names])
                residual = r(x)
            return residual <= target, x, residual, load

        if self.E['optimizer'] == 'de':
            res = differential_evolution(r, bounds=self.bounds, x0=start,
                                         callback=lambda xk, convergence=0: r(xk) <= target,
                                         polish=True, init='sobol',
                                         tol=1e-3, maxiter=self.E['maxiter'], seed=self.E['seed'])
            x = res.x
        else:
            x = self.local_search(r, start, lo, hi, target, max(load, target))
        residual = r(x)   # also leaves all force modules evaluated at x
        return residual <= target, x, residual, load

    def local_search(self, r, start, lo, hi, target, scale):
        '''L-BFGS-B on the squared residual from the start point, then from Sobol points'''
        f = lambda x: (r(x) / scale) ** 2
        n = self.E['starts']
        starts = [start]
        if n > 0:
            starts += list(lo + (hi - lo) * qmc.Sobol(len(lo), seed=self.E['seed']).random(n))
        best_x, best_r = start, np.inf
        for i, s in enumerate(starts):
            res = minimize(f, s, method='L-BFGS-B', bounds=self.bounds)
            ri = r(res.x)
            if ri < best_r:
                best_x, best_r = res.x, ri
            if best_r <= target:
                break
            if i + 1 >= MIN_STARTS and best_r > INFEASIBLE_FACTOR * target:
                break
        return best_x

    def limiting_wind(self, direction):
        E = self.E
        lo, hi = 0.0, E['wind_max_kn']
        ok, x_lo, r, load = self.solve(direction, lo)
        if not ok:
            return self.record(direction, 0.0, x_lo, False)
        ok, x_hi, r, load = self.solve(direction, hi, x_lo)
        if ok:
            return self.record(direction, hi, x_hi, True)
        while hi - lo > E['resolution_kn']:
            mid = 0.5 * (lo + hi)
            ok, x, r, load = self.solve(direction, mid, x_lo)
            if ok:
                lo, x_lo = mid, x
            else:
                hi = mid
        return self.record(direction, lo, x_lo, True)

    def record(self, direction, wind_kn, x, feasible):
        '''evaluate at the limiting condition and collect one result row'''
        ok, x, residual, load = self.solve(direction, wind_kn, x)
        row = {'dir_deg': direction, 'wind_kn': wind_kn,
               'Hs_m': self.env.get('waveHs_m', np.nan), 'Tp_s': self.env.get('waveTp_s', np.nan),
               'wave_dir_deg': self.env.get('mainwavedir_deg', np.nan),
               'current_kn': self.env.get('current_speed_ms', np.nan) / KN,
               'current_dir_deg': self.env.get('current_dir_deg', np.nan),
               'feasible': int(feasible and ok), 'residual': residual, 'env_load': load}
        for name, fm in self.force_modules.items():
            row[f'{name}.Fx_kN'] = fm.F[0] / 1000
            row[f'{name}.Fy_kN'] = fm.F[1] / 1000
            row[f'{name}.Mz_kNm'] = fm.M[2] / 1000
            if isinstance(fm, thrusters.Thruster):
                row[f'{name}.u'] = fm.results['u']
                row[f'{name}.angle_deg'] = fm.results['angle']
                row[f'{name}.PD_kW'] = fm.results['PD']
        return row


def _one_direction(args):
    direction, objects = args
    alloc = Allocation(*objects)
    t = time.time()
    row = alloc.limiting_wind(direction)
    print(f'  direction {direction:5.1f} deg: limiting wind {row["wind_kn"]:5.1f} kn ({time.time()-t:.0f} s)', flush=True)
    return row


def run(config, ship, environment, ship_state, force_modules, opt_var_names, opt_var_bounds, configfile):
    E = config['Envelope']
    print(f'DP capability envelope: {len(E["directions"])} directions, '
          f'wind up to {E["wind_max_kn"]} kn, resolution {E["resolution_kn"]} kn', flush=True)
    objects = (config, ship, environment, ship_state, force_modules, opt_var_names, opt_var_bounds, E)
    jobs = [(d, copy.deepcopy(objects)) for d in E['directions']]

    t = time.time()
    if config['nProcesses'] > 1:
        with Pool(processes=config['nProcesses']) as p:
            rows = p.map(_one_direction, jobs)
    else:
        rows = [_one_direction(j) for j in jobs]
    print(f'Envelope took {time.time()-t:.0f} s')

    df = pd.DataFrame(rows)
    outfolder = f'results_{configfile[:-4]}'
    os.makedirs(outfolder, exist_ok=True)
    df.to_csv(os.path.join(outfolder, 'envelope.csv'), index=False, float_format='%.4g')
    title = case_title(E, configfile)
    plot_envelope(df, os.path.join(outfolder, 'envelope.pdf'), subtitle=describe_directions(E), title=title)
    import core.topview as topview
    topview.plot_topview(df, force_modules, configfile, os.path.join(outfolder, 'topview_all.pdf'), title=title)
    print(df[['dir_deg', 'wind_kn', 'Hs_m', 'Tp_s', 'feasible']].to_string(index=False))
    return df


def case_title(E, configfile):
    '''case name (default: config file name) and the failed thrusters, if given'''
    name = E.get('case_name') or os.path.splitext(os.path.basename(configfile))[0]
    failed = E.get('failed')
    return name + (f'\nFailed: {failed}' if failed else '')


def describe_directions(E):
    '''one line on how waves and current are directed relative to the wind'''
    w, c = E.get('wave_direction_deg'), E.get('current_direction_deg')
    off = E.get('wave_offset_deg', 0.0)
    if w is None and c is None and off == 0:
        return 'wind, waves and current from the same direction'
    waves = (f'waves fixed from {w:g} deg' if w is not None else
             'waves from the wind direction' + (f' {off:+g} deg' if off else ''))
    current = f'current fixed from {c:g} deg' if c is not None else 'current from the wind direction'
    return f'over the wind direction; {waves}, {current}'


def plot_envelope(df, filename, reference=None, reference_label='reference',
                  subtitle='wind, waves and current from the same direction', title=''):
    '''polar plot of the limiting wind speed; directions clockwise from the bow.
    title (case name, failed thrusters) and subtitle are put above the polar axes, clear of
    the direction labels'''
    import textwrap
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(7, 7.8))
    ax = fig.add_axes([0.1, 0.06, 0.8, 0.70], projection='polar')
    ax.set_theta_zero_location('N')
    ax.set_theta_direction(-1)
    d = np.radians(np.append(df['dir_deg'].values, df['dir_deg'].values[0]))
    v = np.append(df['wind_kn'].values, df['wind_kn'].values[0])
    ax.plot(d, v, '-o', ms=3, label='EcoLibrium')
    if reference is not None:
        rd = np.radians(np.append(reference['dir_deg'].values, reference['dir_deg'].values[0]))
        rv = np.append(reference['wind_kn'].values, reference['wind_kn'].values[0])
        ax.plot(rd, rv, '--', label=reference_label)
    i = int(np.argmin(df['wind_kn'].values))
    head = '\n'.join([w for line in title.splitlines() for w in textwrap.wrap(line, 70)]
                     + ['Limiting wind speed [kn]'])
    fig.text(0.04, 0.975, head, fontsize=12, va='top')
    fig.text(0.04, 0.975 - 0.034 * (head.count('\n') + 1) - 0.005,
             '\n'.join(textwrap.wrap(f'{subtitle}; minimum {df["wind_kn"].iloc[i]:.1f} kn '
                                     f'at {df["dir_deg"].iloc[i]:g} deg', 95)),
             fontsize=8.5, color='#6b6b6b', va='top')
    ax.legend(loc='lower left', bbox_to_anchor=(-0.1, -0.1))
    fig.savefig(filename)
    plt.close(fig)
