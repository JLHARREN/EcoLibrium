'''
theses classes define the ice forces onto the hull due to ice drift.
base module, see: "forces.py"

it is assumed the the speed through the water corresponds
to the ice drift speed and so does the drift angle

20240706 JL  initial version
'''


import force_modules.forces as forces
import pandas as pd
import numpy as np
from utils.units import *
import inout.readconfig as rc
import inout.messages as msg
from scipy.interpolate import LinearNDInterpolator
import os


class IceDriftForceFromFile(forces.Force_module):
    '''
    manages forces and moments due to  ice drift from aboslute side force coefficients.

    ice force acts in the waterplane

    self.F:  force vector [Fx, Fy, Fz] in ship fixed c.s.
    self.M:  moment vector [Mx, My, Mz] in ship fixed c.s.

    example input file:
        angle_deg   thickness_m   X_N   Y_N   Mz_Nm
        30   0.3   -1515682.3   -1268753.4   1530300.0
        30   0.7   -5365780.9   -4454882.8   365827.3
        60   0.3   -2039856.5   -3946834.1   -671748.8
        ...


    '''

    def __init__(self, name, cfgpath, config_dict, req_ship_entries, req_env_entries):
        super().__init__(name, cfgpath, config_dict, req_ship_entries, req_env_entries)
        
        #ice thickness
        self.thick = rc.convertXMLDictEntry(name, config_dict, 'thickness_m', 'float')
        self.couple_state_variable(config_dict, 'thickness_m', 'thick')
        #beta: drift angle
        self.beta = rc.convertXMLDictEntry(name, config_dict, 'beta_deg', 'float')
        self.couple_state_variable(config_dict, 'beta_deg', 'beta')
        #STW: speed through water
        self.STW = rc.convertXMLDictEntry(name, config_dict, 'STW_ms', 'float')
        self.couple_state_variable(config_dict, 'STW_ms', 'STW')

        try:
            self.df = pd.read_csv(os.path.join(self.cfgpath, rc.convertXMLDictEntry(name, config_dict, 'filename', 'str')), sep=r'\s+', comment='#')
        except Exception as e:
            msg.error(name, 'Data could not be read from ' + config_dict['filename'][0]+' - '+str(e))

        # define required parameter
        rc.register_required_parameter("rho_sea_kgm3", req_env_entries, "float", 1025.9)
        rc.register_required_parameter("Lpp_m", req_ship_entries, "float")
        rc.register_required_parameter("B_m", req_ship_entries, "float")
        rc.register_required_parameter("T_m", req_ship_entries, "float")


        #create interpolation function
        #add zero thickness with zero force for all angles
        for a in self.df['angle_deg'].unique():
            self.df.loc[len(self.df)]={
                'angle_deg'   : a,
                'thickness_m' : 0,
                'X_N'         : 0,
                'Y_N'         : 0,
                'Mz_Nm'       : 0,
            }
        # Extract the input parameters and outputs
        pts = self.df[['angle_deg', 'thickness_m']].values   #input
        X   = self.df['X_N'].values     #output1
        Y   = self.df['Y_N'].values    #output2
        Mz  = self.df['Mz_Nm'].values  #output3

        # Create interpolation functions
        self.fX  = LinearNDInterpolator(pts, X)
        self.fY  = LinearNDInterpolator(pts, Y)
        self.fMz = LinearNDInterpolator(pts, Mz)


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
        
        # 2D interpolate absolute values, assume symmetry
        X  = self.fX(np.abs(self.beta), self.thick)
        Y  = np.sign(self.beta)*self.fY(np.abs(self.beta), self.thick)
        Mz = np.sign(self.beta)*self.fMz(np.abs(self.beta), self.thick)

        if Y!=0:
            xloc = (LPP/2 + Mz/Y)   #Mz is given relative to Lpp/2
        else:
            xloc = LPP/2
        
        self.F = [X, Y, 0]

        self.loc = [xloc,0,T]

        #output forces and moments
        self.results['Fx'] = self.F[0]
        self.results['Fy'] = self.F[1]
        self.results['Fz'] = self.F[2]
        self.calcM()
        self.results['Mx'] = self.M[0]
        self.results['My'] = self.M[1]
        self.results['Mz'] = self.M[2]
        
        return self.F, self.M