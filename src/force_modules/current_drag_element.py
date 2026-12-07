'''
Drag of a submerged element in the current, e.g. a tidal power turbine or a
moored structure attached to the ship: F = 0.5 rho Cd A Vc^2 in the direction
the current flows to, acting at a given point (centre of effort).
Intended for station keeping (DP): the ship has no speed through the water.

20261207 initial version
'''

import numpy as np

import force_modules.forces as forces
import inout.readconfig as rc


class CurrentDragElement(forces.Force_module):
    '''
    XML entries:
        area_m2            submerged reference area A
        drag_coefficient   Cd
        location_m         x y z of the centre of effort (x from the aft perpendicular,
                           y to port, z up)
    environment:
        rho_sea_kgm3, current_speed_ms,
        current_dir_deg    direction the current comes from, relative to the bow,
                           clockwise (towards starboard) [deg]
    '''

    def __init__(self, name, cfgpath, config_dict, req_ship_entries, req_env_entries):
        super().__init__(name, cfgpath, config_dict, req_ship_entries, req_env_entries)
        self.area = rc.convertXMLDictEntry(name, config_dict, 'area_m2', 'float')
        self.cd = rc.convertXMLDictEntry(name, config_dict, 'drag_coefficient', 'float')
        self.loc = rc.convertXMLDictEntry(name, config_dict, 'location_m', 'float_vec')
        rc.register_required_parameter('rho_sea_kgm3', req_env_entries, 'float', 1025)
        rc.register_required_parameter('current_speed_ms', req_env_entries, 'float')
        rc.register_required_parameter('current_dir_deg', req_env_entries, 'float')
        self.results['D'] = 0.0
        self.units['D'] = 'kN'

    def calc(self, config, ship, env, fm):
        D = 0.5 * env['rho_sea_kgm3'] * self.cd * self.area * env['current_speed_ms']**2
        # coming from d (clockwise from the bow) = flowing towards 180 - d in EcoLibrium
        # angles (counter-clockwise, y to port)
        a = np.radians(180.0 - env['current_dir_deg'])
        self.F = [D * np.cos(a), D * np.sin(a), 0.0]
        self.calcM()
        self.results['D'] = D / 1000
        self.results['Fx'], self.results['Fy'], self.results['Fz'] = self.F
        self.results['Mx'], self.results['My'], self.results['Mz'] = self.M
        return self.F, self.M
