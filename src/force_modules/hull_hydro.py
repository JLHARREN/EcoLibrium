'''
theses classes define the hydrodynamic force of the hull due to the motion in the water.
the forces on the hull can either be file based (tabular data) or from equation.
base module, see: "forces.py"

ToDO:
 - move sub classes to individual files

'''


import force_modules.forces as forces
import pandas as pd
import numpy as np
from scipy import interpolate
from utils.units import *
import inout.readconfig as rc
import inout.messages as msg
import os


class HullHydro(forces.Force_module):
    '''
    Abstract base class for all hydrodynamic forces on the ships hull
    '''

    def __init__(self, name, cfgpath, config_dict, req_ship_entries, req_env_entries):
        super().__init__(name, cfgpath, config_dict, req_ship_entries, req_env_entries)

        self.STW = rc.convertXMLDictEntry(name, config_dict, 'STW_ms', 'float')
        # couple the speed through water "STW" to the state variable,
        # so it can be altered during optimization run
        self.couple_state_variable(config_dict, 'STW_ms', 'STW')


class CalmWaterResistanceFromFile(HullHydro):
    '''
    manages forces and moments due to calm water resistance
    depending on the location of this force (default is [0,0,0]) 
    there will be a pitching moment!
    Forces are given in ship fixed coordinate system, these are
    self.F:  force vector [Fx, Fy, Fz] in ship fixed c.s.
    self.M:  moment vector [Mx, My, Mz] in ship fixed c.s.
    '''

    def __init__(self, name, cfgpath, config_dict, req_ship_entries, req_env_entries):
        super().__init__(name, cfgpath, config_dict, req_ship_entries, req_env_entries)
        
        try:
            filename=os.path.join(self.cfgpath,rc.convertXMLDictEntry(name, config_dict, 'filename', 'str'))
            self.res_degree=rc.convertXMLAttributesDictEntry(name,config_dict,'filename','degree','int',default_value=3)
            self.df = pd.read_csv(filename, sep=r'\s+', comment='#')
        except Exception as e:
            msg.error(name, 'Data could not be read from ' +
                      config_dict['filename'][0]+' - '+str(e))

        # define required parameter
        rc.register_required_parameter("Lpp_m", req_ship_entries, "float")
        rc.register_required_parameter("B_m", req_ship_entries, "float")
        rc.register_required_parameter("T_m", req_ship_entries, "float")

        # add to standard output columns
        self.output_columns['STW'] = 'm/s'
        # prepar result output
        self.results['RT'] = 0.0
        # corresponding units
        self.units['RT'] = 'kN'
        
        self.res_curve=interpolate.make_interp_spline( convertSI(self.df['V_kts'], 'kn'),
                                                       self.df['RT_kN'], k=self.res_degree)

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

        '''

        # First make sure to update to the current state of the speed through water "self.STW", if defined as entry in the state vector "ship_state"
        # self.update_state_variables(ship_state)

        # RT is positive, but force is negative in X fwd direction!
        X = self.res_curve(self.STW) * -1000.0
        Y = 0
        Z = 0
        self.F = [X, Y, Z]

        # assume that the resitance acts at the location [LPP/2, 0, T/2]
        self.loc = [ship['Lpp_m']/2, 0.0, ship['T_m']/2]

        #add output
        self.results['RT'] = -X/1000
        #output forces and moments
        self.results['Fx'] = self.F[0]
        self.results['Fy'] = self.F[1]
        self.results['Fz'] = self.F[2]
        self.calcM()
        self.results['Mx'] = self.M[0]
        self.results['My'] = self.M[1]
        self.results['Mz'] = self.M[2]
        
        
        return self.F, self.M


class DriftForceFromEqn(HullHydro):
    '''
    manages forces and moments due to drift from Eqn.

    Sway force according to Clarke et al. (1983)
    Surge force (added resistance) according to Kramer et al. (2016)

    self.F:  force vector [Fx, Fy, Fz] in ship fixed c.s.
    self.M:  moment vector [Mx, My, Mz] in ship fixed c.s.
    '''

    def __init__(self, name, cfgpath, config_dict, req_ship_entries, req_env_entries):
        super().__init__(name, cfgpath, config_dict, req_ship_entries, req_env_entries)
        self.beta = rc.convertXMLDictEntry(name, config_dict, 'beta_deg', 'float')
        self.couple_state_variable(config_dict, 'beta_deg', 'beta')

        rc.register_required_parameter("rho_sea_kgm3", req_env_entries, "float", 1025)
        rc.register_required_parameter("Lpp_m", req_ship_entries, "float")
        rc.register_required_parameter("B_m", req_ship_entries, "float")
        rc.register_required_parameter("T_m", req_ship_entries, "float")
        rc.register_required_parameter("CB", req_ship_entries, "float")

        self.units['Drift'] = 'TBD'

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
        '''

        # self.update_state_variables(ship_state)

        # define some local variables for readability
        LPP = ship['Lpp_m']
        B = ship['B_m']
        T = ship['T_m']
        CB = ship['CB']
        rho = env['rho_sea_kgm3']

        # ship surge and sway speed through the water
        u = self.STW * np.cos(convertSI(self.beta, 'deg'))
        v = self.STW * np.sin(convertSI(self.beta, 'deg'))

        # sway force according to Clarke et al. (1983)
        if v == 0:
            Y = 0
        else:
            Y_ = u/v * (-np.pi*(T/LPP)**2 * (1+0.4*CB*B/T))
            Y = rho/2 * v**2 * LPP**2 * Y_
            Y = Y*1.5   #correction

        # surge force due to drift accoring to Kramer et al. (2016)
        # beta given in [deg] ! 20211213 JL
        X = Y*(     + 0.0004*self.beta**3 
                    - 0.009* self.beta**2
                    + 0.075* self.beta
                    - 0.0015    ) 

        # build the force vector
        self.F = [X, Y, 0]

        # the drift force accoring to Clarke et al. (1983) is acting at 16.2% from F.P.
        # it is assumed that the force acts at half the draught [ToDo: better assumption?]
        xloc=(1-0.162)*LPP
        self.loc = [xloc, 0, T/2] 

        #output forces and moments
        self.results['Fx'] = self.F[0]
        self.results['Fy'] = self.F[1]
        self.results['Fz'] = self.F[2]
        self.calcM()
        self.results['Mx'] = self.M[0]
        self.results['My'] = self.M[1]
        self.results['Mz'] = self.M[2]

        return self.F, self.M


class DriftForceFromFile(HullHydro):
    '''
    manages forces and moments due to drift from non-dimensional side force coefficients.

    self.F:  force vector [Fx, Fy, Fz] in ship fixed c.s.
    self.M:  moment vector [Mx, My, Mz] in ship fixed c.s.

    example input file:
        # non-dimensional hull drift force
        beta     Y_             Mz_
        #[deg]   [-]           [-]
        0	    -0.000214451    0.000102638
        15	     0.070783185    0.025758922
        30	     0.169804585    0.046583506
        45	     0.302558837    0.054158976
        ...

    '''

    def __init__(self, name, cfgpath, config_dict, req_ship_entries, req_env_entries):
        super().__init__(name, cfgpath, config_dict, req_ship_entries, req_env_entries)
        #beta: drift angle
        self.beta = rc.convertXMLDictEntry(name, config_dict, 'beta_deg', 'float')
        self.couple_state_variable(config_dict, 'beta_deg', 'beta')
        #STW: speed through water
        self.STW = rc.convertXMLDictEntry(name, config_dict, 'STW_ms', 'float')
        self.couple_state_variable(config_dict, 'STW_ms', 'STW')
        
        try:
            filename=os.path.join(self.cfgpath,rc.convertXMLDictEntry(name, config_dict, 'filename', 'str'))
            self.drift_degree=rc.convertXMLAttributesDictEntry(name,config_dict,'filename','degree','int',default_value=3)
            self.df = pd.read_csv(filename, sep=r'\s+', comment='#')
        except Exception as e:
            msg.error(name, 'Data could not be read from ' + config_dict['filename'][0]+' - '+str(e))

        # define required parameter
        rc.register_required_parameter("rho_sea_kgm3", req_env_entries, "float", 1025.9)
        rc.register_required_parameter("Lpp_m", req_ship_entries, "float")
        rc.register_required_parameter("T_m", req_ship_entries, "float")

        # add to standard output columns
        self.output_columns['beta'] = 'deg'
        # prepar result output
        self.results['beta'] = 0.0
        # corresponding units
        self.units['beta'] = 'deg'
        
        self.lat_curve=interpolate.make_interp_spline(self.df['beta'], self.df['Y_'], k=self.drift_degree)
        self.yaw_curve=interpolate.make_interp_spline(self.df['beta'], self.df['Mz_'], k=self.drift_degree)

    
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

        '''

        # define some local variables for readability
        LPP = ship['Lpp_m']
        T   = ship['T_m']
        rho = env['rho_sea_kgm3']
        
        # interpolate dim-less values
        Y_  = -np.sign(self.beta)*self.lat_curve(np.abs(self.beta))
        Mz_ = -np.sign(self.beta)*self.yaw_curve(np.abs(self.beta)) 
        
        # with dimension:
        Y = rho/2* LPP * T * self.STW **2 * Y_
        if Y_!=0:
            xloc = (0.5 + Mz_/Y_)*LPP   #Mz is given relative to Lpp/2
        else:
            xloc = LPP/2


        # estimate parasitic drag due to drift [rad] according to Kramer et al. (2016)
        X = -Y*(    + 0.0004*np.radians(self.beta)**3 
                    - 0.009* np.radians(self.beta)**2
                    + 0.075* np.radians(self.beta)
                    - 0.0015    )
        
        if np.abs(X)>np.abs(Y) and np.abs(X)>0:
            msg.error('DriftForceFromFile', 'Parasitic drag due to drift is larger than hydrodynamic drift force. That cannot be! Better check!')

        self.F = [X, Y, 0]

        # assume that the resitance acts at the location [LPP/2, 0, T/2]
        self.loc = [xloc, 0.0, ship['T_m']/2]

        #output forces and moments
        self.results['beta'] = self.beta
        self.results['Fx'] = self.F[0]
        self.results['Fy'] = self.F[1]
        self.results['Fz'] = self.F[2]
        self.calcM()
        self.results['Mx'] = self.M[0]
        self.results['My'] = self.M[1]
        self.results['Mz'] = self.M[2]
        
        
        return self.F, self.M
    



class rightingMomentFromFile(forces.Force_module):
    '''
    manages righting moment due to hydrostatics.

    self.F:  force vector [Fx, Fy, Fz] in ship fixed c.s.
    self.M:  moment vector [Mx, My, Mz] in ship fixed c.s.

    example input file:
        #GZ curve for hull PA1234-10010	
        phi     GZ	
        #[deg]  [m]	
        0.0     0.00000
        1.0     0.04365
        2.0     0.08740

    '''
    def __init__(self, name, cfgpath, config_dict, req_ship_entries, req_env_entries):
        super().__init__(name, cfgpath, config_dict, req_ship_entries, req_env_entries)
        try:
            filename=os.path.join(self.cfgpath,rc.convertXMLDictEntry(name, config_dict, 'filename', 'str'))
            self.gz_degree=rc.convertXMLAttributesDictEntry(name,config_dict,'filename','degree','int',default_value=3)
            self.df = pd.read_csv(filename, sep=r'\s+', comment='#')
        except Exception as e:
            msg.error(name, 'Data could not be read from ' +
                      config_dict['filename'][0]+' - '+str(e))

        # define required parameter
        rc.register_required_parameter("Displ_t", req_ship_entries, "float")
        rc.register_required_parameter("rho_sea_kgm3", req_env_entries, "float", 1025)
        self.phi = rc.convertXMLDictEntry(name, config_dict, 'phi_deg', 'float', 0.0)

        # couple the rudder angle to the state variable,
        # so it can be altered during optimization run
        self.couple_state_variable(config_dict, 'phi_deg', 'phi')

        # add to standard output columns
        self.output_columns['phi'] = 'deg'
        # prepar result output
        self.results['phi'] = 0.0
        # corresponding units
        self.units['phi'] = 'deg'
        
        self.gz_curve=interpolate.make_interp_spline(self.df['phi'],self.df['GZ'], k=self.gz_degree)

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

        '''
        # define some local varibles
        rho=env['rho_sea_kgm3']
        Vol=ship['Displ_t']*1000/rho


        #interpolate GZcurve and calculate righting moment
        #lever is positive for positive heeling angle
        gz=np.sign(self.phi)*self.gz_curve(np.abs(self.phi))
        Mx=rho*9.81*Vol*gz

        #assume this force acts vertically at B/2 so to calcualte Z-force
        X = 0
        Y = 0
        Z = Mx/(ship['B_m']/2)
        self.F = [X, Y, Z]
        self.loc = [ship['Lpp_m']/2, ship['B_m']/2, ship['T_m']]
        
        self.calcM()

        #add output
        self.results['phi'] = self.phi
        self.results['Mx'] = self.M[0]        

        return self.F, self.M

