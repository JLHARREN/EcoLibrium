import force_modules.forces as forces
from utils.units import *
from utils.transforms import *
import pandas as pd
import numpy as np
from scipy import interpolate
import inout.readconfig as rc
import inout.messages as msg
import os


class Keel(forces.Force_module):

    total_keelforce = 0

    def __init__(self, name, cfgpath, config_dict, req_ship_entries, req_env_entries):
        super().__init__(name, cfgpath, config_dict, req_ship_entries, req_env_entries)

        rc.register_required_parameter(
            "rho_sea_kgm3", req_env_entries, "float", 1025)

        self.loc = rc.convertXMLDictEntry(
            name, config_dict, 'location_m', 'float_vec')
        self.keel_area = rc.convertXMLDictEntry(
            name, config_dict, 'area_m2', 'float')
        self.stw = rc.convertXMLDictEntry(name, config_dict, 'STW_ms', 'float')
        self.beta = rc.convertXMLDictEntry(
            name, config_dict, 'beta_deg', 'float')

        # couple to the state variable,
        self.couple_state_variable(config_dict, 'STW_ms', 'stw')
        self.couple_state_variable(config_dict, 'beta_deg', 'beta')


class KeelFromFile(Keel):

    def __init__(self, name, cfgpath, config_dict, req_ship_entries, req_env_entries):
        super().__init__(name, cfgpath, config_dict, req_ship_entries, req_env_entries)
        self.filename = os.path.join(self.cfgpath, rc.convertXMLDictEntry(
            name, config_dict, 'filename', 'str'))
        self.keel_degree=rc.convertXMLAttributesDictEntry(name,config_dict,'filename','degree','int',default_value=3)

        # read thrust deduction factor and wake number over advance ratio
        try:
            self.dfpolar = pd.read_csv(
                self.filename, sep=r'\s+', comment='#')
        except Exception as e:
            msg.error(name, 'Data could not be read from ' +
                      self.filename+' - '+str(e))

        
        # prepare result output
        self.results['CL']    = 0.0
        self.results['CD']    = 0.0
        # corresponding units
        self.units['CL']     = '-'
        self.units['CD']     = '-'

        self.CDcurve = interpolate.make_interp_spline(self.dfpolar['ALPHA'], self.dfpolar['CD'])
        self.CLcurve = interpolate.make_interp_spline(self.dfpolar['ALPHA'], self.dfpolar['CL'])


    def calc(self, config, ship, env, fm):
        '''
        input:
            config:     dict from <config> section in XML file 
            ship:       dict from <ship> section in XML file
            env:        dict from <environment> section in XML file
            ship_state: dict with state variables

        returns
            self.F:  force vector [Fx, Fy, Fz] in ship fixed c.s.
            self.M:  moment vector [Mx, My, Mz] in ship fixed c.s.


        ToDo:
         - remove "ship_state"  from function entries. DO NOT USE within the calc function. You must use local variables instead and call the "update_state_variables()".
        '''

        # First make sure to update to the current state of the local variables (e.g. "self.delta"), if defined as entry in the state vector "ship_state".
        # Do not use "ship_state" entries directly.
        # self.update_state_variables(ship_state)

        # input from ship
        rho = env['rho_sea_kgm3']

        # input from keel
        A_keel = self.keel_area
       

        CD = self.CDcurve(self.beta)
        CL = self.CLcurve(self.beta)
        
        self.F = 0.5*rho*A_keel*self.stw**2 * np.array([-CD, -CL, 0])

        # output results:
        self.results['CL']    = CL
        self.results['CD']    = CD
        #output forces and moments
        self.results['Fx'] = self.F[0]
        self.results['Fy'] = self.F[1]
        self.results['Fz'] = self.F[2]
        self.calcM()
        self.results['Mx'] = self.M[0]
        self.results['My'] = self.M[1]
        self.results['Mz'] = self.M[2]

        return self.F, self.M

