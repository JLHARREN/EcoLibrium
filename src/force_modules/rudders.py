import force_modules.forces as forces
from utils.units import *
from utils.transforms import *
import pandas as pd
import numpy as np
from scipy import interpolate
import inout.readconfig as rc
import inout.messages as msg
import os

class Rudder(forces.Force_module):

    total_rudderforce = 0

    def __init__(self, name, cfgpath, config_dict, req_ship_entries, req_env_entries):
        super().__init__(name, cfgpath, config_dict, req_ship_entries, req_env_entries)

        rc.register_required_parameter(
            "rho_sea_kgm3", req_env_entries, "float", 1025)

        self.loc = rc.convertXMLDictEntry(
            name, config_dict, 'location_m', 'float_vec')
        self.rot_axis = rc.convertXMLDictEntry(
            name, config_dict, 'rotAxis', 'float_vec', [0., 0., 1.])
        self.neutral_axis = rc.convertXMLDictEntry(
            name, config_dict, 'neutralAxis', 'float_vec', [1., 0., 0.])
        self.rudder_area = rc.convertXMLDictEntry(
            name, config_dict, 'area_m2', 'float')
        self.delta = rc.convertXMLDictEntry(
            name, config_dict, 'delta_deg', 'float', 0.0)
        self.stw = rc.convertXMLDictEntry(name, config_dict, 'STW_ms', 'float')
        self.beta = rc.convertXMLDictEntry(
            name, config_dict, 'beta_deg', 'float')
        self.propeller = rc.convertXMLDictEntry(
            name, config_dict, 'propeller', 'str', '')
        self.rudder_height = rc.convertXMLDictEntry(
            name, config_dict, 'rudder_height_m', 'float')
        self.delta_offset = rc.convertXMLDictEntry(
            name, config_dict, 'delta_offset_deg', 'float')

        # couple the rudder angle to the state variable,
        # so it can be altered during optimization run
        self.couple_state_variable(config_dict, 'delta_deg', 'delta')
        self.couple_state_variable(config_dict, 'STW_ms', 'stw')
        self.couple_state_variable(config_dict, 'beta_deg', 'beta')


class RudderFromFile(Rudder):

    def __init__(self, name, cfgpath, config_dict, req_ship_entries, req_env_entries):
        super().__init__(name, cfgpath, config_dict, req_ship_entries, req_env_entries)
        
        self.filename = os.path.join(self.cfgpath,rc.convertXMLDictEntry(name, config_dict, 'filename', 'str'))
        self.rud_degree=rc.convertXMLAttributesDictEntry(name,config_dict,'filename','degree','int',default_value=3)

        # read thrust deduction factor and wake number over advance ratio
        try:
            self.dfpolar = pd.read_csv(
                self.filename, sep=r'\s+', comment='#')
        except Exception as e:
            msg.error(name, 'Data could not be read from ' +
                      self.filename+' - '+str(e))

        
        # prepare result output
        self.results['delta'] = 0.0
        self.results['u']     = 0.0
        self.results['v']     = 0.0
        self.results['CL']    = 0.0
        self.results['CD']    = 0.0
        # corresponding units
        self.units['delta']  = 'deg'
        self.units['u']      = 'm/s'
        self.units['v']      = 'm/s'
        self.units['CL']     = '-'
        self.units['CD']     = '-'


        Kmx = [0, 0.25, 0.50, 0.75, 1.00]
        Kmy = [0.50, 0.79, 0.88, 0.94,  0.96]
        self.km_curve=interpolate.make_interp_spline(Kmx, Kmy, k=self.rud_degree)
        self.cd_curve=interpolate.make_interp_spline(self.dfpolar['ALPHA'], self.dfpolar['CD'], k=self.rud_degree)
        self.cl_curve=interpolate.make_interp_spline(self.dfpolar['ALPHA'], self.dfpolar['CL'], k=self.rud_degree)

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

        # input from propeller
        CT = forces.ReadVariableFromForceModule(
            fm, self.propeller, 'results')['CT']
        wake_prop = forces.ReadVariableFromForceModule(
            fm, self.propeller, 'results')['w']
        Dp = forces.ReadVariableFromForceModule(fm, self.propeller, 'Dp')
        x_prop = forces.ReadVariableFromForceModule(
            fm, self.propeller, 'loc')[0]
        epsilon = forces.ReadVariableFromForceModule(
            fm, self.propeller, 'results')['eps']

        # input from rudder
        height_rudder = self.rudder_height
        n_star = Dp/height_rudder   # n_star = D/HR
        x_rudder = self.loc[0]
        A_rudder = self.rudder_area
        # for now equal to propeller but consider actual value later
        wake_rudder = wake_prop
        # when normal force at the rudder is not zero at zero rudder angle (asymetry of the rudder)
        delta_offset = self.delta_offset
        # khr         = 1                  # to be discussed after changing STW as vector

        Km = self.km_curve(abs(x_rudder-x_prop)/Dp)

        u_P = self.stw*(1-wake_prop)
        u_R0 = self.stw*(1-wake_rudder)

        #[ToDo] CT could be negative and so the root. Quick fix for now. 30.11.2021 JL
        u_RP = u_R0 + Km*u_P*(np.sqrt(1+np.abs(CT)/np.sin(epsilon)**2)-1)

        u_rudder = np.sqrt(n_star*u_RP**2 + (1-n_star)*u_R0**2)
        # khr*(v_ship+r_ship*x_rudder)
        v_rudder = 0
        # total inflow speed:
        V_rudder = np.linalg.norm([u_rudder, v_rudder], 2)

        beta_rudder = np.arctan(-v_rudder/u_rudder)
        alpha_rudder = self.delta + delta_offset + np.degrees(beta_rudder)

        CD = self.cd_curve(alpha_rudder)
        CL = self.cl_curve(alpha_rudder)
        Rot_betaR = np.array([[-np.cos(beta_rudder),  np.sin(beta_rudder)],
                              [np.sin(beta_rudder),  np.cos(beta_rudder)]])
        XY_rudder = 0.5*rho*A_rudder*V_rudder**2 * \
            (np.matmul(Rot_betaR, [CD, CL]))

        # tranform from y pos to staboard to port
        XY_rudder[1] = -XY_rudder[1]

        self.F = [*XY_rudder, 0]

        # output results:
        self.results['delta'] = self.delta
        self.results['u']     = u_rudder
        self.results['v']     = v_rudder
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


class RudderFromEqn(Rudder):
    '''
    creates rudder instance with forces derived from equation
    '''

    def __init__(self, name, cfgpath, config_dict, req_ship_entries, req_env_entries):
        super().__init__(name, cfgpath, config_dict, req_ship_entries, req_env_entries)
        # calc() below is not implemented yet: stop here with a clear message
        # instead of failing later inside the optimizer
        msg.error(name, 'rudderFromEqn is not implemented yet. Use rudderFromFile.')
        self.rudder_area = float(config_dict['area_m2'][0])
        self.aspect_ratio = float(config_dict['aspectRatio'][0])

    def calc(self, config, ship, env, ship_state, fm):
        '''
        returns rudder forces
        '''

        # self.update_state_variables(ship_state)

        # CDR[alpha_R],  CLR[alpha_R]

        # CDL_alpha  = np.array([CDR,  CLR])
        # Rot_alpha  = np.array([[-cos[alpha_R], -sin[alpha_R]], [sin[alpha_R],  cos[alpha_R]]])
        # Rot_rudder = np.array([[ cos[delta]  , -sin[delta]]  , [sin[delta]  ,  cos[delta]  ]])

        # FTN_rudder  = 0.5*rho*AR*VR**2*(np.matmul(Rot_alpha, CDL_alpha))
        # XY_rudder   = np.matmul(Rot_rudder, FTN_rudder)

        pass
