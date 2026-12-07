'''
Dynamic allowance for station keeping (DP): the "spare" thrust needed to
compensate wind gusts and slowly varying wave drift. It is modelled as a
direction-dependent fraction of the mean loads of other force modules
(typically wind and waves), acting in the same direction.

20261207 initial version
'''

import os
import numpy as np
import pandas as pd
from scipy import interpolate

import force_modules.forces as forces
import inout.readconfig as rc
import inout.messages as msg


class DynamicAllowanceFromFile(forces.Force_module):
    '''
    XML entries:
        modules     comma separated names of the force modules whose loads are scaled
                    (they must be listed before this module in the XML file)
        filename    table "dir_deg fX fY fN": factors on surge, sway and yaw over the
                    environment direction; attribute direction= names the environment
                    entry used for the look-up (default TWD_deg)

    The yaw factor is applied to the yaw moment about Lpp/2; the dynamic sway force
    acts at Lpp/2.
    '''

    def __init__(self, name, cfgpath, config_dict, req_ship_entries, req_env_entries):
        super().__init__(name, cfgpath, config_dict, req_ship_entries, req_env_entries)

        self.modules = [m.strip() for m in rc.convertXMLDictEntry(name, config_dict, 'modules', 'str').split(',') if m.strip()]
        try:
            filename = os.path.join(self.cfgpath, rc.convertXMLDictEntry(name, config_dict, 'filename', 'str'))
            self.direction = rc.convertXMLAttributesDictEntry(
                name, config_dict, 'filename', 'direction', 'str', default_value='TWD_deg')
            df = pd.read_csv(filename, sep=r'\s+', comment='#', names=['dir', 'fX', 'fY', 'fN'])
            df['dir'] = df['dir'] % 360.0
            df = df.drop_duplicates('dir').sort_values('dir')
            d = np.concatenate([df['dir'].values, [df['dir'].values[0] + 360.0]])
            self.factors = {k: interpolate.interp1d(d, np.concatenate([df[k].values, [df[k].values[0]]]))
                            for k in ('fX', 'fY', 'fN')}
        except Exception as e:
            msg.error(name, 'Data could not be read from ' + str(config_dict.get('filename', ['?'])[0]) + ' - ' + str(e))

        rc.register_required_parameter(self.direction, req_env_entries, 'float')
        rc.register_required_parameter('Lpp_m', req_ship_entries, 'float')
        self.checked = False

    def factor(self, key, env):
        d = env[self.direction] % 360.0
        x = self.factors[key].x
        if d < x[0]:
            d += 360.0
        return float(self.factors[key](d))

    def calc(self, config, ship, env, fm):
        if not self.checked:
            names = list(fm)
            for m in self.modules:
                if m not in fm:
                    msg.error(self.name, 'force module ' + m + ' not found')
                elif names.index(m) > names.index(self.name):
                    msg.error(self.name, 'force module ' + m + ' must be listed before ' + self.name)
            self.checked = True

        x_ref = ship['Lpp_m'] / 2
        Fx = sum(fm[m].F[0] for m in self.modules)
        Fy = sum(fm[m].F[1] for m in self.modules)
        Mz = sum(fm[m].M[2] for m in self.modules)
        N_ref = Mz - x_ref * Fy          # yaw moment about Lpp/2

        X = self.factor('fX', env) * Fx
        Y = self.factor('fY', env) * Fy
        N = self.factor('fN', env) * N_ref

        self.F = [X, Y, 0.0]
        self.M = [0.0, 0.0, N + x_ref * Y]

        self.results['Fx'], self.results['Fy'], self.results['Fz'] = self.F
        self.results['Mx'], self.results['My'], self.results['Mz'] = self.M
        return self.F, self.M
