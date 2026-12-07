'''
Mean wave drift loads from a table of coefficients per significant wave height
squared, over the wave direction and the peak period. Intended for DP capability
(no speed of the ship of its own), e.g. with coefficients backed out of another
program's printouts.

20261207 initial version
'''

import os

import numpy as np
import pandas as pd

import force_modules.forces as forces
import inout.readconfig as rc
import inout.messages as msg


class WaveDriftFromTable(forces.Force_module):
    '''
    file (whitespace, comma or semicolon separated, '#' comments), columns:
        dir_deg   direction the waves come from, relative to the bow, clockwise
                  (towards starboard) [deg]
        Tp_s      peak period [s]
        X Y N     drift force [N/m^2] and yaw moment about Lpp/2 [Nm/m^2] per Hs^2,
                  EcoLibrium axes (x forward, y to port, z up)
    Any set of directions and, per direction, any set of periods. Interpolation is
    linear in the period (constant outside the tabulated periods of a direction),
    then linear between the two neighbouring directions (periodic over 360 deg).
    environment:
        waveHs_m, waveTp_s, mainwavedir_deg
    '''

    def __init__(self, name, cfgpath, config_dict, req_ship_entries, req_env_entries):
        super().__init__(name, cfgpath, config_dict, req_ship_entries, req_env_entries)
        self.table = {}
        try:
            filename = os.path.join(self.cfgpath, rc.convertXMLDictEntry(name, config_dict, 'filename', 'str'))
            df = pd.read_csv(filename, sep=None, engine='python', comment='#')
            for col in ('dir_deg', 'Tp_s', 'X', 'Y', 'N'):
                if col not in df.columns:
                    raise ValueError('column ' + col + ' missing')
            df['dir_deg'] = df['dir_deg'] % 360.0
            for d, g in df.groupby('dir_deg'):
                g = g.groupby('Tp_s', as_index=False)[['X', 'Y', 'N']].mean().sort_values('Tp_s')
                self.table[float(d)] = (g['Tp_s'].values, g[['X', 'Y', 'N']].values)
            self.dirs = np.array(sorted(self.table))
        except Exception as e:
            msg.error(name, 'Data could not be read from ' + str(config_dict.get('filename', ['?'])[0]) + ' - ' + str(e))
        rc.register_required_parameter('waveHs_m', req_env_entries, 'float')
        rc.register_required_parameter('waveTp_s', req_env_entries, 'float')
        rc.register_required_parameter('mainwavedir_deg', req_env_entries, 'float')
        rc.register_required_parameter('Lpp_m', req_ship_entries, 'float')
        for key, unit in [('Hs', 'm'), ('Tp', 's')]:
            self.results[key] = 0.0
            self.units[key] = unit

    def _at(self, d, Tp):
        tp, c = self.table[d]
        return np.array([np.interp(Tp, tp, c[:, k]) for k in range(3)])

    def coefficients(self, direction, Tp):
        '''X, Y, N per Hs^2 for a wave direction and peak period'''
        d = direction % 360.0
        dirs = self.dirs
        i = np.searchsorted(dirs, d, side='right')
        d0 = dirs[i - 1] if i > 0 else dirs[-1] - 360.0
        d1 = dirs[i] if i < len(dirs) else dirs[0] + 360.0
        c0, c1 = self._at(d0 % 360.0, Tp), self._at(d1 % 360.0, Tp)
        w = 0.0 if d1 == d0 else (d - d0) / (d1 - d0)
        return (1 - w) * c0 + w * c1

    def calc(self, config, ship, env, fm):
        Hs, Tp = env['waveHs_m'], env['waveTp_s']
        X, Y, N = self.coefficients(env['mainwavedir_deg'], Tp) * Hs**2
        self.F = [X, Y, 0.0]
        self.loc = [ship['Lpp_m'] / 2, 0.0, 0.0]
        self.calcM()
        self.M[2] += N
        self.results['Hs'], self.results['Tp'] = Hs, Tp
        self.results['Fx'], self.results['Fy'], self.results['Fz'] = self.F
        self.results['Mx'], self.results['My'], self.results['Mz'] = self.M
        return self.F, self.M
