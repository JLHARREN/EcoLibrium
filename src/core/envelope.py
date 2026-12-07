'''
DP capability envelope: for each environment direction, the highest wind speed
at which the thrusters can still balance the environmental loads.

Wind, waves and current come from the same direction (waves optionally with an
offset). The wave height and period follow the wind speed through a sea state
table (e.g. IMCA North Sea), the current is constant. For each wind speed the
thrust allocation is solved by minimising the residual of the force and moment
equilibrium over the optimised state variables (thrust ratios, azimuths); the
wind speed is found by bisection.

20261207 initial version
'''

import copy
import os
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution

from core.equi import MinPower
import force_modules.thrusters as thrusters

KN = 0.514444   # m/s per knot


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
        env['current_dir_deg'] = direction
    if 'mainwavedir_deg' in env:
        env['mainwavedir_deg'] = (direction + E['wave_offset_deg']) % 360.0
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


class Allocation():
    '''solves the thrust allocation for one environment'''

    def __init__(self, config, ship, env, ship_state, force_modules, opt_var_names, opt_var_bounds, E):
        self.config, self.ship, self.env = config, ship, env
        self.ship_state, self.force_modules = ship_state, force_modules
        self.names, self.bounds, self.E = opt_var_names, opt_var_bounds, E

    def solve(self, direction, wind_kn, x0=None):
        '''returns (feasible, x, residual, load)'''
        set_environment(self.env, self.E, direction, wind_kn)
        mp = MinPower(self.config, self.ship, self.env, self.ship_state, self.force_modules, self.names)

        # size of the environmental load: evaluate once with the thrusters at the start values
        start = [self.ship_state[k] for k in self.names] if x0 is None else x0
        start = np.clip(start, [b[0] for b in self.bounds], [b[1] for b in self.bounds])
        mp.evaluate(start)
        load = environment_load(self.config, self.force_modules)
        target = max(self.E['tolerance'] * load, self.config['EquilibriumCriterion'])

        def stop(xk, convergence=0):
            return mp.constr_f(xk) <= target

        res = differential_evolution(mp.constr_f, bounds=self.bounds, x0=start,
                                     callback=stop, polish=True, init='sobol',
                                     tol=1e-3, maxiter=self.E['maxiter'], seed=self.E['seed'])
        residual = mp.constr_f(res.x)   # also leaves all force modules evaluated at res.x
        return residual <= target, res.x, residual, load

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
               'current_kn': self.env.get('current_speed_ms', np.nan) / KN,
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
    plot_envelope(df, os.path.join(outfolder, 'envelope.pdf'))
    print(df[['dir_deg', 'wind_kn', 'Hs_m', 'Tp_s', 'feasible']].to_string(index=False))
    return df


def plot_envelope(df, filename, reference=None, reference_label='reference'):
    '''polar plot of the limiting wind speed; directions clockwise from the bow'''
    import matplotlib
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(7, 7))
    ax = fig.add_subplot(111, projection='polar')
    ax.set_theta_zero_location('N')
    ax.set_theta_direction(-1)
    d = np.radians(np.append(df['dir_deg'].values, df['dir_deg'].values[0]))
    v = np.append(df['wind_kn'].values, df['wind_kn'].values[0])
    ax.plot(d, v, '-o', ms=3, label='EcoLibrium')
    if reference is not None:
        rd = np.radians(np.append(reference['dir_deg'].values, reference['dir_deg'].values[0]))
        rv = np.append(reference['wind_kn'].values, reference['wind_kn'].values[0])
        ax.plot(rd, rv, '--', label=reference_label)
    ax.set_title('Limiting wind speed [kn]\n(wind, waves and current from the same direction)')
    ax.legend(loc='lower left', bbox_to_anchor=(-0.1, -0.1))
    fig.savefig(filename)
    plt.close(fig)
