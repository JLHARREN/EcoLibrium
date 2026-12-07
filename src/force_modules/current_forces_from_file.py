'''
Current loads on the hull from tabulated non-dimensional coefficients,
e.g. from double-body CFD (OpenFOAM) runs at different drift angles.

Intended for station keeping (DP): the ship has no speed through the water of its
own, the current is given in the environment section.

20261207 initial version
'''

import os
import numpy as np
import pandas as pd
from scipy import interpolate

import force_modules.forces as forces
import inout.readconfig as rc
import inout.messages as msg


class CurrentForcesFromFile(forces.Force_module):
    '''
    Current forces and yaw moment from a coefficient file.

    file (comma, semicolon or whitespace separated, further columns are ignored):
        beta   Xp   Yp   Np
    beta: direction the current is coming from, relative to the bow, towards
          starboard [deg], 0 ... 180 (port side is mirrored)
    Xp, Yp: X / (0.5 rho Vc^2 Lpp T),  Np: N / (0.5 rho Vc^2 Lpp^2 T)
    in EcoLibrium axes (x forward, y to port, z up), yaw moment about Lpp/2.

    environment:
        current_speed_ms  current speed [m/s]
        current_dir_deg   direction the current is coming from, relative to the
                          ship heading, clockwise (towards starboard) [deg]
    '''

    def __init__(self, name, cfgpath, config_dict, req_ship_entries, req_env_entries):
        super().__init__(name, cfgpath, config_dict, req_ship_entries, req_env_entries)

        try:
            filename = os.path.join(self.cfgpath, rc.convertXMLDictEntry(name, config_dict, 'filename', 'str'))
            degree = rc.convertXMLAttributesDictEntry(name, config_dict, 'filename', 'degree', 'int', default_value=3)
            df = pd.read_csv(filename, sep=None, engine='python', comment='#')
            df = df.sort_values('beta')
            self.beta_range = (df['beta'].min(), df['beta'].max())
            self.Xp_curve = interpolate.make_interp_spline(df['beta'], df['Xp'], k=degree)
            self.Yp_curve = interpolate.make_interp_spline(df['beta'], df['Yp'], k=degree)
            self.Np_curve = interpolate.make_interp_spline(df['beta'], df['Np'], k=degree)
        except Exception as e:
            msg.error(name, 'Data could not be read from ' + str(config_dict.get('filename', ['?'])[0]) + ' - ' + str(e))

        rc.register_required_parameter('rho_sea_kgm3', req_env_entries, 'float', 1025)
        rc.register_required_parameter('current_speed_ms', req_env_entries, 'float')
        rc.register_required_parameter('current_dir_deg', req_env_entries, 'float')
        rc.register_required_parameter('Lpp_m', req_ship_entries, 'float')
        rc.register_required_parameter('T_m', req_ship_entries, 'float')

        self.results['beta'] = 0.0
        self.units['beta'] = 'deg'

    def calc(self, config, ship, env, fm):
        LPP = ship['Lpp_m']
        T = ship['T_m']
        q = 0.5 * env['rho_sea_kgm3'] * env['current_speed_ms']**2

        # current from starboard: beta = direction, from port: mirror
        d = env['current_dir_deg'] % 360.0
        if d <= 180.0:
            beta, side = d, 1.0
        else:
            beta, side = 360.0 - d, -1.0
        beta = float(np.clip(beta, *self.beta_range))

        X = q * LPP * T * float(self.Xp_curve(beta))
        Y = side * q * LPP * T * float(self.Yp_curve(beta))
        N = side * q * LPP**2 * T * float(self.Np_curve(beta))   # about Lpp/2

        self.F = [X, Y, 0.0]
        self.loc = [LPP/2, 0.0, T/2]
        self.calcM()
        self.M[2] += N

        self.results['beta'] = d
        self.results['Fx'], self.results['Fy'], self.results['Fz'] = self.F
        self.results['Mx'], self.results['My'], self.results['Mz'] = self.M
        return self.F, self.M
