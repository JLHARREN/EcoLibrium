import pandas as pd
import numpy as np
from scipy import interpolate
from utils.units import *
import inout.readconfig as rc
import inout.messages as msg
import force_modules.hull_aero as hull_aero
import utils.transforms as tr
import scipy.optimize as optimization
import os

class WindForcesHullFromFile(hull_aero.HullAero):
    def __init__(self, name, cfgpath, config_dict, req_ship_entries, req_env_entries):
        super().__init__(name, cfgpath, config_dict,req_ship_entries, req_env_entries)
        try:
            filename=os.path.join(self.cfgpath,rc.convertXMLDictEntry(name, config_dict, "filename", "str"))
            self.wind_degree=rc.convertXMLAttributesDictEntry(name,config_dict,'filename','degree','int',default_value=3)
            self.df = pd.read_csv(filename,
                sep=r'\s+',
                comment="#",
            )
            #try to read refence AL and AF from the file
            #this is used to scale CX so it can be used with the actual frontal area
            with open(filename, 'r') as fp:
                lines=fp.readlines()
                ALref = 0
                AFref = 0
                for l in lines:
                    if 'AL' in l: ALref = float(l.split('=')[-1].strip())
                    if 'AF' in l: AFref = float(l.split('=')[-1].strip())
                if AFref >0:
                    self.AL2AF=ALref/AFref
                else:
                    self.AL2AF=3.0

        except Exception as e:
            msg.error(name, "Data could not be read from " + rc.convertXMLDictEntry(name, config_dict, "filename", "str") + " - " + str(e) )
        
        # define required entries in "config.xml"
        rc.register_required_parameter("AL_m2",req_ship_entries,"float")
        rc.register_required_parameter("AF_m2",req_ship_entries,"float")
        rc.register_required_parameter("Loa_m",req_ship_entries,"float")

        # prepare result output
        # this is used by the output module to determine the number and width of columns
        self.results['CX']    = 0.0
        self.results['CX_AF'] = 0.0
        self.results['CY']    = 0.0
        self.results['CN']    = 0.0
        # corresponding units
        self.units['CX']    = '-'
        self.units['CX_AF'] = '-'
        self.units['CY']    = '-'
        self.units['CN']    = '-'

        self.CXcurve =  interpolate.make_interp_spline(self.df["EPS"], self.df["CX"], k=self.wind_degree)
        self.CYcurve =  interpolate.make_interp_spline(self.df["EPS"], self.df["CY"], k=self.wind_degree)
        self.CKcurve =  interpolate.make_interp_spline(self.df["EPS"], self.df["CK"], k=self.wind_degree)
        self.CNcurve =  interpolate.make_interp_spline(self.df["EPS"], self.df["CN"], k=self.wind_degree)


    def calc(self, config, ship, env, fm):
        """
        Input for this:
            TWA,TWS,beta,SOG

           ToDO
        1. AWA,AWS derive in Aero class

        Coordinate system convetions:
            'here' NWU   &  'blendermann' NED
                  mu     =    +EPS
                  Fx     =    +X
                  Fy     =    -Y
                  Mx     =    +K
                  Mz     =    -N

        """

        #self.update_state_variables(ship_state)

        rho = env["rho_air_kgm3"]
        AL = ship["AL_m2"]
        AF = ship["AF_m2"]
        LOA = ship["Loa_m"]
        TWS = env["TWS_ms"]
        TWA = env["TWD_deg"]

        # derive apparent wind 
        # also sets self.AWA_deg and self. AWS_ms)
        VW_b = self.derive_apparent_wind_vector(env)

        # fix range between -180 and 180 for coef of Blendermann interpolation
        theta_W   = np.degrees(np.arctan2(VW_b[1], VW_b[0])) 

        # angle transformation to angle of attack as in Blendermann 
        if np.sign(theta_W) < 0:
            theta_W     += 180
            sign_change  =  1
        else:
            theta_W      = 180 - theta_W
            sign_change  = -1         

        H_ = AL / LOA

        # interpolate non-dim force and moment coeffs between 0-180 deg 
        CX =  self.CXcurve(np.abs(theta_W))
        CY =  sign_change*self.CYcurve(np.abs(theta_W))
        CK =  sign_change*self.CKcurve(np.abs(theta_W))
        CN =  sign_change*self.CNcurve(np.abs(theta_W))

        # make it dimensional in local coordinate system (fwd in ship C.L.) and correction of sing from Blendermann to current b-frame 
        # !! Blendermanns tabular data for CX is non-dimensional with lateral area, not frontal area !!
        CX_AF = CX*self.AL2AF
        X =  self.AWS_ms**2 * rho / 2 * AF * CX_AF
        Y = -self.AWS_ms**2 * rho / 2 * AL * CY
        K =  self.AWS_ms**2 * rho / 2 * AL * CK * H_
        N = -self.AWS_ms**2 * rho / 2 * AL * CN * LOA
        
        # build the force vector
        self.F = [X, Y, 0]

        # derive centre of effort
        if np.abs(Y) < 1: #ensure stability for small Y values
            self.loc = [LOA/2, 0, H_]
        else:
            self.loc = [LOA/2+N/Y, 0, H_-K/Y]

        # lets monitor some results:
        self.results['CX'] = CX
        self.results['CX_AF'] = CX_AF
        self.results['CY'] = CY
        self.results['CN'] = CN
        #output forces and moments
        self.results['Fx'] = self.F[0]
        self.results['Fy'] = self.F[1]
        self.results['Fz'] = self.F[2]
        self.calcM()
        self.results['Mx'] = self.M[0]
        self.results['My'] = self.M[1]
        self.results['Mz'] = self.M[2]

        return self.F, self.M
