import numpy as np
import inout.messages as msg
import inout.readconfig as rc
import utils.transforms as tr

def ReadVariableFromForceModule(force_modules, name, variable):
    return force_modules[name].__dict__[variable]


class Force_module():

    def __init__(self, name, cfgpath, config_dict, req_ship_entries, req_env_entries):
        rc.check_unique_id('Force module', name)
        self.name = name
        self.cfgpath = cfgpath
        self.state_variables = {}
        # default location (rudder axis, centre line, base line)
        self.loc = [0.0, 0.0, 0.0]
        self.F = [0.0, 0.0, 0.0]  # default forces
        self.results = {
            'Fx' : 0.0,
            'Fy' : 0.0,
            'Fz' : 0.0,
            'Mx' : 0.0,
            'My' : 0.0,
            'Mz' : 0.0,
        }
        self.units = {
            'Fx' : 'N',
            'Fy' : 'N',
            'Fz' : 'N',
            'Mx' : 'Nm',
            'My' : 'Nm',
            'Mz' : 'Nm',
        }
        self.input_hash=123456789

        # define standard output and unit
        self.output_columns = {   }

    def couple_state_variable(self, config_dict, name, local_variable):
        '''
        If the state variable is defined in config.xml, then
        couple the state variable to the local class variable via its "id".
        e.g. rudder angle as a state variable and local instance variable

        Coupled state variables are not tied to the optimization implicitly. 

        as of 14.Sep.2020 this is work in progress ...

        '''
        if 'state_id' in config_dict[name][1].keys():
            id = rc.convertXMLAttributesDictEntry(
                name, config_dict, name, 'state_id', 'str')
            self.state_variables[id] = local_variable
        pass

    def update_state_variables(self, ship_state):
        '''
        To be implemented: copy values from state vector to local variables.
        derive necessary values.

        Example:
            Fletter1:  rotor with variable RPM to be optimized by algorithm
            Fletter2:  rotor with static RPM set in XML file

            Flettner2: during initialization of the object the "RPM" property is set from XML file. 

            Fletter1: during initialization the coupling between of the "RPM" property and the state variable "RPM" is established via "self.state_variables" dict.

            During optimization during each call of the "calc" routine this update function ensures that the correct state variable for the "RPM" property is set: either a varying one (Flettner2) or fixed (Flettner1).

        This routine must be called at the beginning of each "calc" routine of
        the various force modules

        '''
        for item in self.state_variables:
            self.__dict__[self.state_variables[item]] = ship_state[item]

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

        print('ERROR: abstract base class should not be called directly.')
        pass

    def calcM(self):
        # automatically derive moments from (Location) x (Forces)
        #self.M=np.cross(self.loc, self.F)
        self.M=[ self.loc[1]*self.F[2]-self.loc[2]*self.F[1],
                 self.loc[2]*self.F[0]-self.loc[0]*self.F[2],
                 self.loc[0]*self.F[1]-self.loc[1]*self.F[0] ]


class Aero(Force_module):

    def __init__(self, name, cfgpath,config_dict, req_ship_entries, req_env_entries):
        super().__init__(name, cfgpath,config_dict, req_ship_entries, req_env_entries)

        # define required entries in "config.xml"
        rc.register_required_parameter(
            "rho_air_kgm3", req_env_entries, "float", 1.2255)
        rc.register_required_parameter("TWS_ms", req_env_entries, "float")
        rc.register_required_parameter("TWD_deg", req_env_entries, "float")
        rc.register_required_parameter("AWS_ms", req_env_entries, "float")
        rc.register_required_parameter("AWA_deg", req_env_entries, "float")

        # register possible state variables
        self.beta = rc.convertXMLDictEntry(
            name, config_dict, 'beta_deg', 'float')
        self.phi = rc.convertXMLDictEntry(
            name, config_dict, 'phi_deg', 'float')
        self.STW = rc.convertXMLDictEntry(name, config_dict, 'STW_ms', 'float')

        # couple state variables
        self.couple_state_variable(config_dict, 'beta_deg', 'beta')
        self.couple_state_variable(config_dict, 'STW_ms', 'STW')

        # default values for apparent wind
        self.AWS_ms  = 0.0
        self.AWA_deg = 0.0

    def derive_apparent_wind_vector(self,env):
        '''
        gets called during calc routine to determine apparent wind angle
        -> sets self.AWA_deg
        -> sets self.AWS_ms
        '''
        TWS = env["TWS_ms"]
        TWA = env["TWD_deg"]
        
        #wind in earth CS
        VW_E = [np.cos(np.radians(-TWA+180))*TWS, np.sin(np.radians(-TWA+180))*TWS, 0]

        # rotate Vwind from Earth to ship b_axis  
        Euler_angles = [self.phi, 0, 0]
        VW_b         = np.array(tr.rotate_eulerzyx(Euler_angles, VW_E, degrees=True))
        
        #correct for ship speed
        VW_b -= self.U_ship

        #set the apparent wind angle
        # arctan2 instead of arctan(y/-x): defined for zero wind (x = y = 0); same range as before
        self.AWA_deg = np.rad2deg(np.arctan2(VW_b[1], -VW_b[0]))
        if VW_b[0] >= 0 and self.AWA_deg < 0:
            self.AWA_deg += 360
        #set the apparent wind speed
        self.AWS_ms = np.linalg.norm(VW_b,2)

        return VW_b

    @property
    def U_ship(self):
        u =  np.cos(np.radians(self.beta)) * self.STW
        v = -np.sin(np.radians(self.beta)) * self.STW
        w = 0
        return np.array([u,v,w])
