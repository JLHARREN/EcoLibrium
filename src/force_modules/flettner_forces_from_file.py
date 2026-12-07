import force_modules.forces as forces
import pandas as pd
import numpy as np
from utils.units import *
import inout.readconfig as rc
import inout.messages as msg
import force_modules.sail_aero as sail_aero
import utils.transforms as tr
import scipy.optimize as optimization
from scipy import interpolate
import os


def read_efficiency_file(filename):
    '''
    Read the flettner efficiency file. Two layouts are accepted:

    long format (whitespace separated, one row per point):
        eps   k     fD      fL    onoff

    wide format (comma separated matrix, first row holds the k values,
    first column the inflow angle eps). The single factor is used for
    both lift and drag, and the rotor is on everywhere:
        ,0,1,2,3
        -180,0.1,0.1,0.1,0.1
        ...

    returns a DataFrame with columns eps, k, fD, fL, onoff
    '''
    with open(filename, 'r') as fh:
        first = next((l for l in fh if l.strip() and not l.lstrip().startswith('#')), '')

    if ',' in first:
        wide = pd.read_csv(filename, index_col=0, comment='#')
        rows = [(float(eps), float(k), float(f), float(f), 1.0)
                for eps in wide.index for k, f in wide.loc[eps].items()]
        return pd.DataFrame(rows, columns=['eps', 'k', 'fD', 'fL', 'onoff'])

    return pd.read_csv(filename,
                       sep=r'\s+',
                       comment='#',
                       names=['eps', 'k', 'fD', 'fL', 'onoff'])


class FlettnerForcesFromFile(sail_aero.SailAero):
    '''
    Including efficiency module: Uses efficiency determined by RANSE-Euler method of Rotos at the actual 
    place on deck. Also taking superstructure interaction into account.

    Necessary files:
        - filename_pol: tabluated data with velocity ratio, lift, drag and power coefficient
            k    Cl    Cd    Cpow
        - filename_eta: tabulated data for efficiency of flettner rotor (account for obstructions, etc.)
            eps   k     fD      fL
    '''
    def __init__(self, name, cfgpath, config_dict, req_ship_entries, req_env_entries):
        super().__init__(name,cfgpath, config_dict,req_ship_entries, req_env_entries)
        
        # read parameters from config
        self.D = rc.convertXMLDictEntry(name,config_dict,'diameter_m','float') #[m] height of flettner rotor
        self.H = rc.convertXMLDictEntry(name,config_dict,'height_m','float')   #[m] diameter of flettner rotor
        self.k = rc.convertXMLDictEntry(name,config_dict,'k','float')          #[-] ratio of inflow wind speed to speed at circumference
        self.FlettnerRPMmin = rc.convertXMLDictEntry(name,config_dict,'FlettnerRPMmin','float')          #[RPM] minimum rotation speed of flettner 
        self.FlettnerRPMmax = rc.convertXMLDictEntry(name,config_dict,'FlettnerRPMmax','float')          #[RPM] maximum rotation speed of flettner 
        self.PDmax = 1000*rc.convertXMLDictEntry(name,config_dict,'PD_kW','float')          #[kW] installed Power
        self.location = rc.convertXMLDictEntry(name,config_dict,'location_m','float_vec')   #[m,m,m] location vector of flettner base.
        
        # read polar from the file into DataFrame
        try:
            filename=os.path.join(self.cfgpath,rc.convertXMLDictEntry(name,config_dict,'filename_pol','str'))
            self.coeff_degree=rc.convertXMLAttributesDictEntry(name,config_dict,'filename_pol','degree','int',default_value=3)
            self.dfpolar  = pd.read_csv(filename,sep=r'\s+',comment='#')
        except Exception as e:
            msg.error(name, 'Data could not be read from '+config_dict['filename_pol'][0]+' - '+str(e))
        
        # read flettner efficiency with aero interaction (i.e. superstructure and other FRs)
        try:
            filename=os.path.join(self.cfgpath,rc.convertXMLDictEntry(name,config_dict,'filename_eta','str'))
            self.eta_degree=rc.convertXMLAttributesDictEntry(name,config_dict,'filename_eta','degree','int',default_value=3)
            self.dfeff  = read_efficiency_file(filename)
            
            self.dfeff['eps']=tr.angleRange180(self.dfeff['eps'])

            # in case the -180° result is missing, copy from the +180° result
            # this is necessary to ensure smooth interpolation
            if -180.0 not in self.dfeff['eps'].values:
                missingrows={
                    'eps'  : [],
                    'k'    : [],
                    'fD'   : [],
                    'fL'   : [],
                    'onoff': [],
                }
                for k in self.dfeff['k'].unique():
                    missingrows['eps'].append(-180.0)
                    missingrows['k'].append(k)
                    sel=self.dfeff.loc[ (self.dfeff['eps']==180) & (self.dfeff['k']==k)]
                    missingrows['fD'].append(  sel['fD'].values[0]   )
                    missingrows['fL'].append(  sel['fL'].values[0]   )
                    missingrows['onoff'].append(  sel['onoff'].values[0]   )
                #now combine with the full dataframe
                self.dfeff=pd.concat([self.dfeff,pd.DataFrame(missingrows)], ignore_index=True)

            self.kmax=self.dfeff['k'].max()
            self.fDinterp = interpolate.LinearNDInterpolator(self.dfeff[['eps','k']],self.dfeff['fD'])
            self.fLinterp = interpolate.LinearNDInterpolator(self.dfeff[['eps','k']],self.dfeff['fL'])
            self.fONOFFinterp = interpolate.LinearNDInterpolator(self.dfeff[['eps','k']],self.dfeff['onoff'])
        except Exception as e:
            msg.error(name, 'Data could not be read from '+config_dict['filename_eta'][0]+' - '+str(e))
        
        # couple the flettner speed ratio to the state variable, 
        self.couple_state_variable(config_dict,'k','k')
        
        #self.ClSpline=interpolate.CubicSpline(self.dfpolar["k"], self.dfpolar["Cl"])
        self.ClSpline=interpolate.make_interp_spline(self.dfpolar["k"], self.dfpolar["Cl"], k=self.coeff_degree)
        #self.CdSpline=interpolate.CubicSpline(self.dfpolar["k"], self.dfpolar["Cd"])
        self.CdSpline=interpolate.make_interp_spline(self.dfpolar["k"], self.dfpolar["Cd"], k=self.coeff_degree)
        #self.CpowSpline=interpolate.CubicSpline(self.dfpolar["k"], self.dfpolar["Cpow"])
        self.CpowSpline=interpolate.make_interp_spline(self.dfpolar["k"], self.dfpolar["Cpow"], k=self.coeff_degree)

        # prepare result output
        # this is used by the output module to determine the number and width of columns
        self.results['k']       = 0.0
        self.results['RPM']     = 0.0
        self.results['PD']      = 0.0
        self.results['Cl']      = 0.0
        self.results['Cd']      = 0.0
        self.results['AWA_deg'] = 0.0
        self.results['AWS_ms']  = 0.0
        # corresponding units
        self.units['k']       = '-'
        self.units['RPM']     = 'RPM'
        self.units['PD']      = 'kW'
        self.units['Cl']      = '-'
        self.units['Cd']      = '-'
        self.units['AWA_deg'] = 'deg'
        self.units['AWS_ms']  = 'm/s'

    def calc(self, config, ship, env, fm):
        '''
        input:
            config:     dict from <config> section in XML file 
            ship:       dict from <ship> section in XML file
            env:        dict from <environment> section in XML file
            fm:         dict with force modules
            
        returns
            self.F:  force vector [Fx, Fy, Fz] in ship fixed c.s.
            self.M:  moment vector [Mx, My, Mz] in ship fixed c.s.
            
        - VW_b: Wind in ship coordinate system (including wind and speed)
        - alpha_deg: inflow angle in ship coordinate system (positive in clockwise direction looking from top)
        - omega: angle velocity of flettner rotor
        
        '''         
               
        rho = env["rho_air_kgm3"]
        
        # derive apparent wind 
        # also sets self.AWA_deg and self. AWS_ms)
        VW_b = self.derive_apparent_wind_vector(env)
        #ensure AWA is -180 to 180 for correct interpolation 
        self.AWA_deg=tr.angleRange180(self.AWA_deg)
        
        # compute FlettnerRPS from wind velocity ratio
        FlettnerRPS = self.k * self.AWS_ms / (self.D * np.pi )

        #make sure flettner rotation speed is within limits
        if FlettnerRPS*60 > self.FlettnerRPMmax:
            #limit to maximum speed
            self.k = self.D * np.pi * self.FlettnerRPMmax/60 / self.AWS_ms
            FlettnerRPS = self.FlettnerRPMmax/60
            #msg.info(self.name,f'Upper limit of {self.FlettnerRPMmax} reached.')

        if FlettnerRPS*60 < self.FlettnerRPMmin:
            #switch flettner off
            self.k = 0
            FlettnerRPS = 0
            #msg.info(self.name,f'Lower limit of {self.FlettnerRPMmin} reached. Switching off.')

        #which direction should the flettner turn?
        FlettnerRPS = np.sign(VW_b[1])*FlettnerRPS

        #if k is larger then input range, then use largest available k
        if self.k > self.kmax:
            k=self.kmax
        else:
            k=self.k
        # 3D-linear interpolate on/off column
        # however, Rotor can only be on or off,
        # so round to nearest integer (either 0 or 1)
        fONOFF = np.round(float(self.fONOFFinterp(self.AWA_deg,k)))
        if fONOFF == 0:
            #switch flettner off
            self.k = 0
            FlettnerRPS = 0
        
        # 3D-linear interpolate efficiency for lift and drag
        fD = float(self.fDinterp(self.AWA_deg,k))
        fL = float(self.fLinterp(self.AWA_deg,k))
            
        Cl = self.ClSpline(self.k)*fL
        Cd = self.CdSpline(self.k)*fD
        Cpow = self.CpowSpline(self.k)

        # convert to forces
        Lift = fONOFF* Cl * rho/2 * self.AWS_ms**2 * self.H * self.D
        Drag = Cd * rho/2 * self.AWS_ms**2 * self.H * self.D
        #Pd = Cpow * rho/2 * self.AWS_ms**3 * self.H * self.D
        #Norsepower defintion
        Pd = 0.234 * self.H * self.D**4 * np.abs(FlettnerRPS)**3

        #if Pd > self.PDmax:
        #    msg.warning(self.name, f'Power limit exceeded!')


        # build the force vector - rotation positive around z-Axis
        self.F = tr.rotate_vec([Drag,
                                -Lift * np.sign(FlettnerRPS),
                                0],
                               [0, 0, 1],(180-self.AWA_deg))
        
        self.loc = [self.location[0], self.location[1], self.location[2]+self.H/2] 

        # lets monitor some results:
        self.results['k'] = self.k
        self.results['RPM'] = FlettnerRPS*60
        self.results['PD'] = Pd/1000
        self.results['Cl'] = Cl
        self.results['Cd'] = Cd
        self.results['fL'] = fL
        self.results['fD'] = fD
        self.results['AWA_deg'] = self.AWA_deg
        self.results['AWS_ms'] = self.AWS_ms
        #output forces and moments
        self.results['Fx'] = self.F[0]
        self.results['Fy'] = self.F[1]
        self.results['Fz'] = self.F[2]
        self.calcM()
        self.results['Mx'] = self.M[0]
        self.results['My'] = self.M[1]
        self.results['Mz'] = self.M[2]
        
        return self.F, self.M
