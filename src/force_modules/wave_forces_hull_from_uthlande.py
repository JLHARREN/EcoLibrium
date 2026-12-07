import force_modules.forces as forces
import inout.readconfig as rc
import inout.messages as msg
import numpy as np
import pandas as pd
import utils.waves as waves


class WaveForcesHullFromUthlande(forces.Force_module):
    def __init__(self, name, config_dict, req_ship_entries, req_env_entries):
        super().__init__(name,config_dict,req_ship_entries, req_env_entries)

        #filename as define in XML
        filename=rc.convertXMLDictEntry(name, config_dict, "filename", "str")

        #read in the data from file
        try: 
            self.dataX, self.dataY, self.dataN, self.speeds, self.freqs, self.headings = waves.reading_added_resistance(filename)

        except Exception as e:
                msg.error(name, "Data could not be read from "+filename+" - "+str(e) )
                pass

        # define required entries in "config.xml"
        rc.register_required_parameter("wavespectrum",req_env_entries,"str")
        rc.register_required_parameter("wavespreading",req_env_entries,"str")
        rc.register_required_parameter("waveTp_s",req_env_entries,"float")
        rc.register_required_parameter("waveHs_m",req_env_entries,"float")
        rc.register_required_parameter("mainwavedir_deg",req_env_entries,"float")

        # ToDo: check validity of naming

        # register possible state variables
        self.STW=rc.convertXMLDictEntry(name,config_dict,'STW_ms','float')

        # couple state variables
        self.couple_state_variable(config_dict,'STW_ms','STW')


        #derive data

        self.d_heading   = np.radians(self.headings[1]-self.headings[0])
        self.d_freq    = (self.freqs[1]-self.freqs[0])

        # prepare result output
        # this is used by the output module to determine the number and width of columns
        self.results['Tp'] = 0.0
        self.results['Hs'] = 0.0
        # corresponding units
        self.results['Tp'] = 's'
        self.results['Hs'] = 'm'



    # match the frequencies
    def encounterRAO(self):
        '''
        resample the RAO for the momentary ship speed through the water
        '''
        
        #find the two closest speed interval
        lower={     'v'    : self.speeds[0],
                    'dataX': self.dataX[0],
                    'dataY': self.dataY[0],
                    'dataN': self.dataN[0],}
        upper={     'v'    : self.speeds[-1],
                    'dataX': self.dataX[-1],
                    'dataY': self.dataY[-1],
                    'dataN': self.dataN[-1],}
        for i,v in enumerate(self.speeds):
            if self.STW <= v:
                lower={
                    'v'    : self.STW,
                    'dataX': self.dataX[i],
                    'dataY': self.dataY[i],
                    'dataN': self.dataN[i],
                    }
            elif self.STW > v:
                upper={
                    'v'    : self.STW,
                    'dataX': self.dataX[i],
                    'dataY': self.dataY[i],
                    'dataN': self.dataN[i],
                    }
        #find the weight for linear interpolation
        a = 1/(upper['v']-lower['v']) * (self.STW - lower['v'])
        #linear interpolate
        encRAO_X = (1-a)*lower['dataX'] + (a)*upper['dataX']
        encRAO_Y = (1-a)*lower['dataY'] + (a)*upper['dataY']
        encRAO_N = (1-a)*lower['dataN'] + (a)*upper['dataN']

        return encRAO_X, encRAO_Y, encRAO_N

   

    def calc(self, config, ship, env, fm):

        TWA = env["TWD_deg"]

        # get the ship RAOs [kN/m2] for the momentary speed through water
        encRAO_X, encRAO_Y, encRAO_N = self.encounterRAO()

        # get the spectrum [m2]
        spectrum=waves.generating_spectrum(
            spectra_name=env["wavespectrum"],
            Hs_m  = env['waveHs_m'],
            Tp_s  = env['waveTp_s'],  
            freqs = self.freqs, 
            spreading_name=env['wavespreading'],
            theta=self.headings,
            theta_peak=(180+env['mainwavedir_deg'])%360,
            normalize=True,
            )

        #returns forces [N]
        X  = 1000 * 2*self.d_heading*self.d_freq*np.sum(spectrum*encRAO_X)
        Y  = 1000 * 2*self.d_heading*self.d_freq*np.sum(spectrum*encRAO_Y)
        N  = 1000 * 2*self.d_heading*self.d_freq*np.sum(spectrum*encRAO_N)

        # build the force vector
        self.F = [X, Y, 0]
        
        #calc center of effort
        self.loc = [ N/Y + ship['Lpp_m']/2, 0, 0]

        # output results
        self.results['Tp'] = 0.0
        self.results['Hs'] = 0.0
        #output forces and moments
        self.results['Fx'] = self.F[0]
        self.results['Fy'] = self.F[1]
        self.results['Fz'] = self.F[2]
        self.calcM()
        self.results['Mx'] = self.M[0]
        self.results['My'] = self.M[1]
        self.results['Mz'] = self.M[2]
        
        return self.F, self.M