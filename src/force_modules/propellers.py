import force_modules.forces as forces
import pandas as pd
import numpy as np
import inout.readconfig as rc
import inout.messages as msg
import utils.units as units
from scipy import interpolate
import os

class Propeller(forces.Force_module):
    '''
    Computes the propeller forces and moments from a given ship state
    subclasses:
    - PropellerFromFile
    '''

    def __init__(self, name, cfgpath, config_dict, req_ship_entries, req_env_entries):
        super().__init__(name, cfgpath, config_dict, req_ship_entries, req_env_entries)

        rc.register_required_parameter(
            "rho_sea_kgm3", req_env_entries, "float", 1025)


class PropellerFromFile(Propeller):
    '''
    Propeller forces are interpolated from tabulated data.
    Necessary files:
        - hull_interaction.dat: tabluated data with ship velocity, advance coefficient,
         thrust deduction factor and wake fraction header:
            V_kts     THDF   WFT
        - pot_XXXX.dat: tabulated data with the fullscale open water curve of the propeller
            J   KT   10KQ

    '''

    def __init__(self, name, cfgpath, config_dict, req_ship_entries, req_env_entries):
        super().__init__(name, cfgpath, config_dict, req_ship_entries, req_env_entries)

        # read in data from config file
        self.loc = rc.convertXMLDictEntry(
            name, config_dict, 'location_m', 'float_vec')
        self.Dp = rc.convertXMLDictEntry(
            name, config_dict, 'diameter_m', 'float')
        self.rpm = rc.convertXMLDictEntry(name, config_dict, 'rpm', 'float')
        self.stw = rc.convertXMLDictEntry(name, config_dict, 'STW_ms', 'float')



        # read thrust deduction factor and wake number over ship speed
        try:
            filename=os.path.join(self.cfgpath,rc.convertXMLDictEntry(name, config_dict, 'interaction_file', 'str'))
            self.interaction_degree=rc.convertXMLAttributesDictEntry(name,config_dict,'interaction_file','degree','int',default_value=3)
            self.dfinter = pd.read_csv(filename, sep=r'\s+', comment='#')
        except Exception as e:
            msg.error(name, 'Data could not be read from ' +
                      config_dict['interaction_file'][0]+' - '+str(e))

        # read POT file
        try:
            filename=os.path.join(self.cfgpath,rc.convertXMLDictEntry(name, config_dict, 'pot_file', 'str'))
            self.pot_degree=rc.convertXMLAttributesDictEntry(name,config_dict,'pot_file','degree','int',default_value=3)
            self.dfpot = pd.read_csv(filename, sep=r'\s+', comment='#')
            self.dfpot['epsilon'] = np.arctan2(self.dfpot['J'], 0.7*np.pi)
            self.dfpot['CT'] = (8 * self.dfpot['KT']) / \
                ((self.dfpot['J']**2 + (0.7 * np.pi)**2)*np.pi)
            self.dfpot['10CQ'] = (8 * self.dfpot['10KQ']) / \
                ((self.dfpot['J']**2 + (0.7 * np.pi)**2)*np.pi)
        except Exception as e:
            msg.error(name, 'Data could not be read from ' +
                      config_dict['pot_file'][0]+' - '+str(e))

        # couple the propeller speed to the state variable,
        # so it can be altered during optimization run
        self.couple_state_variable(config_dict, 'rpm', 'rpm')
        self.couple_state_variable(config_dict, 'STW_ms', 'stw')

        # prepare result output
        # this is used by the output module to determine the number and width of columns
        self.results['PD'] = 0.0
        self.results['N']  = 0.0
        self.results['t']    = 0.0
        self.results['w']    = 0.0
        self.results['eps']  = 0.0
        self.results['CT']   = 0.0
        self.results['CQ']   = 0.0
        self.results['J']    = 0.0
        self.results['KT']   = 0.0
        self.results['10KQ'] = 0.0
        # corresponding units
        self.units['PD']   = 'kW'
        self.units['N']    = 'RPM'
        self.units['t']    = '-'
        self.units['w']    = '-'
        self.units['eps']  = '-'
        self.units['CT']   = '-'
        self.units['CQ']   = '-'
        self.units['J']    = '-'
        self.units['KT']   = '-'
        self.units['10KQ'] = '-'
        
        self.w_curve=interpolate.make_interp_spline(self.dfinter['V_kts'], self.dfinter['WFT'], k=self.interaction_degree)
        self.t_curve=interpolate.make_interp_spline(self.dfinter['V_kts'], self.dfinter['THDF'], k=self.interaction_degree)
        self.ct_curve=interpolate.make_interp_spline(self.dfpot['epsilon'], self.dfpot['CT'], k=self.pot_degree)
        self.cq_curve=interpolate.make_interp_spline(self.dfpot['epsilon'], self.dfpot['10CQ'], k=self.pot_degree)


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

        - w: wake fraction - interpolated from towing tank results
        - t: thrust deduction factor - interpolated from towing tank results
        - J: advance coefficient - calculated from STW, w ,n and dia
        - kT, kQ: thrust and torque coefficient - interpolated from open water curve
        '''
        # self.update_state_variables(ship_state)
        # get propeller speed from state and convert to rps
        n = units.convertSI(self.rpm, 'rpm')

        # interpolate w
        w = self.w_curve(self.stw/0.51444)

        # interpolate t
        t = self.t_curve(self.stw/0.51444)

        # calculate epsilon
        up = self.stw * (1-w)
        cp = 0.7*np.pi*n*self.Dp
        epsilon = np.arctan2(up, cp)

        # interpolate CT and CQ
        CT = self.ct_curve(epsilon)

        CQ = self.cq_curve(epsilon)/10.0

        # make it dimensional
        T = 0.5*env['rho_sea_kgm3']*(up**2 + cp**2)*(np.pi/4)*self.Dp**2*CT
        Q = 0.5*env['rho_sea_kgm3']*(up**2 + cp**2)*(np.pi/4)*self.Dp**3*CQ

        # return corrected force (fwd positive)
        self.F = [(1-t)*T, 0.0, 0.0]

        # output results:
        self.results['PD'] = 2 * np.pi * Q * n / 1000
        self.results['N'] = n*60
        self.results['t'] = t
        self.results['w'] = w
        self.results['eps'] = epsilon
        self.results['CT'] = CT
        self.results['CQ'] = CQ
        self.results['J']    = up/(n*self.Dp)
        self.results['KT']   = T/(env['rho_sea_kgm3'] * n**2 * self.Dp**4)
        self.results['10KQ'] = 10*Q/(env['rho_sea_kgm3'] * n**2 * self.Dp**5)

        #output forces and moments
        self.results['Fx'] = self.F[0]
        self.results['Fy'] = self.F[1]
        self.results['Fz'] = self.F[2]
        self.calcM()
        self.results['Mx'] = self.M[0]
        self.results['My'] = self.M[1]
        self.results['Mz'] = self.M[2]

        return self.F, self.M
