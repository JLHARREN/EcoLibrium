'''
Thrusters for station keeping (DP): tunnel thrusters and azimuth thrusters.

Both are controlled by a thrust ratio u (commanded thrust / maximum thrust),
which is usually a state variable optimized by the solver. Azimuth thrusters
also have a direction, given by a second state variable that is mapped onto
the allowed sectors (outside the forbidden zones), so the solver can never
pick a forbidden direction.

Angles are those of the thrust force vector in EcoLibrium axes:
0 deg = forward, 90 deg = to port, -90 deg (270) = to starboard.

20261207 initial version
'''

import os
import numpy as np
import pandas as pd
from scipy import interpolate

import force_modules.forces as forces
import inout.readconfig as rc
import inout.messages as msg


class Thruster(forces.Force_module):
    '''
    common part of all thrusters

    XML entries:
        location_m        x y z of the thruster
        max_thrust_kN     maximum (forward) thrust
        max_reverse_kN    maximum reversed thrust (positive number, default 0)
        max_power_kW      power at maximum thrust; P = Pmax |u|^1.5  (thrust ~ power^(2/3))
        efficiency        constant thrust loss factor (default 1), or
        loss_file         table "dir_deg factor": loss factor over the direction of the
                          environment; attribute direction= names the environment entry
                          used for the look-up (default current_dir_deg)
        thrust_ratio      u, commanded thrust / maximum thrust (usually a state_id)
    '''

    def __init__(self, name, cfgpath, config_dict, req_ship_entries, req_env_entries):
        super().__init__(name, cfgpath, config_dict, req_ship_entries, req_env_entries)

        self.loc = rc.convertXMLDictEntry(name, config_dict, 'location_m', 'float_vec')
        self.T_max = 1000 * rc.convertXMLDictEntry(name, config_dict, 'max_thrust_kN', 'float')
        self.T_rev = 1000 * rc.convertXMLDictEntry(name, config_dict, 'max_reverse_kN', 'float', 0.0)
        self.P_max = rc.convertXMLDictEntry(name, config_dict, 'max_power_kW', 'float')
        self.u = rc.convertXMLDictEntry(name, config_dict, 'thrust_ratio', 'float', 0.0)
        self.couple_state_variable(config_dict, 'thrust_ratio', 'u')

        self.eta_const = rc.convertXMLDictEntry(name, config_dict, 'efficiency', 'float', 1.0)
        self.eta_curve = None
        if 'loss_file' in config_dict:
            try:
                filename = os.path.join(self.cfgpath, rc.convertXMLDictEntry(name, config_dict, 'loss_file', 'str'))
                self.loss_direction = rc.convertXMLAttributesDictEntry(
                    name, config_dict, 'loss_file', 'direction', 'str', default_value='current_dir_deg')
                df = pd.read_csv(filename, sep=r'\s+', comment='#', names=['dir', 'eta'])
                df['dir'] = df['dir'] % 360.0
                df = df.drop_duplicates('dir').sort_values('dir')
                # close the circle for interpolation
                d = np.concatenate([df['dir'].values, [df['dir'].values[0] + 360.0]])
                e = np.concatenate([df['eta'].values, [df['eta'].values[0]]])
                self.eta_curve = interpolate.interp1d(d, e)
                rc.register_required_parameter(self.loss_direction, req_env_entries, 'float')
            except Exception as ex:
                msg.error(name, 'Data could not be read from ' + str(config_dict['loss_file'][0]) + ' - ' + str(ex))

        for key, unit in [('u', '-'), ('T', 'kN'), ('angle', 'deg'), ('eta', '-'), ('PD', 'kW')]:
            self.results[key] = 0.0
            self.units[key] = unit

    def efficiency(self, env):
        if self.eta_curve is None:
            return self.eta_const
        d = env[self.loss_direction] % 360.0
        if d < self.eta_curve.x[0]:
            d += 360.0
        return float(self.eta_curve(d))

    def thrust(self, env):
        '''delivered thrust [N] (signed) and power [kW] for the current thrust ratio'''
        u = float(self.u)
        eta = self.efficiency(env)
        T = u * (self.T_max if u >= 0 else self.T_rev) * eta
        P = self.P_max * abs(u)**1.5
        return T, P, eta

    def finish(self, T, angle_deg, P, eta):
        a = np.radians(angle_deg)
        self.F = [T*np.cos(a), T*np.sin(a), 0.0]
        self.calcM()
        self.results['u'] = float(self.u)
        self.results['T'] = T / 1000
        self.results['angle'] = angle_deg
        self.results['eta'] = eta
        self.results['PD'] = P
        self.results['Fx'], self.results['Fy'], self.results['Fz'] = self.F
        self.results['Mx'], self.results['My'], self.results['Mz'] = self.M
        return self.F, self.M


class TunnelThruster(Thruster):
    '''
    thrust along a fixed direction; u in [-1, 1] (negative: reversed)

    XML entry:
        direction_deg   direction of the thrust force for u > 0 (default -90 = to starboard)
    '''

    def __init__(self, name, cfgpath, config_dict, req_ship_entries, req_env_entries):
        super().__init__(name, cfgpath, config_dict, req_ship_entries, req_env_entries)
        self.direction = rc.convertXMLDictEntry(name, config_dict, 'direction_deg', 'float', -90.0)

    def calc(self, config, ship, env, fm):
        T, P, eta = self.thrust(env)
        return self.finish(T, self.direction, P, eta)


class AzimuthThruster(Thruster):
    '''
    thrust in any direction outside the forbidden zones; u in [0, 1].
    With max_reverse_kN > 0 and a state bound u >= -1, u < 0 gives reversed thrust
    |u| max_reverse along reverse_direction_deg (e.g. a propeller with a rudder: the
    forbidden zone limits the force angle to the rudder range ahead, astern the rudder
    has no effect and the force acts along the ship axis).

    XML entries:
        azimuth         in [0, 1): position along the allowed sectors (usually a state_id).
                        0 is the start of the first allowed sector after 0 deg.
        forbiddenZone*  any number of tags whose name starts with "forbiddenZone", attributes
                        centre_deg, halfwidth_deg and optionally dependsOn="<force module>":
                        the zone only applies if that thruster is part of the configuration.
        reverse_direction_deg  direction of the reversed thrust force (default 180 = aft)
    '''

    def __init__(self, name, cfgpath, config_dict, req_ship_entries, req_env_entries):
        super().__init__(name, cfgpath, config_dict, req_ship_entries, req_env_entries)
        self.s = rc.convertXMLDictEntry(name, config_dict, 'azimuth', 'float', 0.0)
        self.couple_state_variable(config_dict, 'azimuth', 's')

        self.zones = []
        for tag in config_dict:
            if tag.startswith('forbiddenZone'):
                self.zones.append({
                    'centre': rc.convertXMLAttributesDictEntry(name, config_dict, tag, 'centre_deg', 'float'),
                    'half': rc.convertXMLAttributesDictEntry(name, config_dict, tag, 'halfwidth_deg', 'float'),
                    'dependsOn': rc.convertXMLAttributesDictEntry(name, config_dict, tag, 'dependsOn', 'str', default_value=''),
                })
        self.reverse_direction = rc.convertXMLDictEntry(name, config_dict, 'reverse_direction_deg', 'float', 180.0)
        self.sectors = None

    def allowed_sectors(self, fm):
        '''allowed [start, end) sectors in degrees within [0, 360), zones whose thruster is absent are ignored'''
        active = [z for z in self.zones if not z['dependsOn'] or z['dependsOn'] in fm]
        # forbidden intervals on [0, 360)
        forbidden = []
        for z in active:
            a, b = (z['centre'] - z['half']) % 360.0, (z['centre'] + z['half']) % 360.0
            if z['half'] >= 180.0:
                msg.error(self.name, 'forbidden zone covers all directions')
            if a < b:
                forbidden.append((a, b))
            else:
                forbidden += [(a, 360.0), (0.0, b)]
        forbidden.sort()
        sectors, start = [], 0.0
        for a, b in forbidden:
            if a > start:
                sectors.append((start, a))
            start = max(start, b)
        if start < 360.0:
            sectors.append((start, 360.0))
        return sectors

    def angle(self, fm):
        if self.sectors is None:
            self.sectors = self.allowed_sectors(fm)
            self.allowed = sum(b - a for a, b in self.sectors)
        rest = (float(self.s) % 1.0) * self.allowed
        for a, b in self.sectors:
            if rest < b - a:
                return a + rest
            rest -= b - a
        return self.sectors[-1][1]

    def calc(self, config, ship, env, fm):
        T, P, eta = self.thrust(env)
        if T < 0:
            return self.finish(-T, self.reverse_direction, P, eta)
        return self.finish(T, self.angle(fm), P, eta)
