import force_modules.forces as forces
import inout.readconfig as rc
import inout.messages as msg
import numpy as np
import pandas as pd
import os
import utils.waves as waves


class WaveForcesHullFromUthlande(forces.Force_module):
    def __init__(self, name, cfgpath, config_dict, req_ship_entries, req_env_entries):
        super().__init__(name, cfgpath, config_dict, req_ship_entries, req_env_entries)

        #filename as define in XML
        filename=os.path.join(self.cfgpath, rc.convertXMLDictEntry(name, config_dict, "filename", "str"))

        # roll amplitude [deg] of the RAO data set to use, if the file holds several
        # (optional, default: first one in the file)
        self.roll_amplitude = float(config_dict["roll_amplitude_deg"][0]) if "roll_amplitude_deg" in config_dict else None

        #read in the data from file
        try: 
            self.dataX, self.dataY, self.dataN, self.speeds, self.freqs, self.headings = waves.reading_added_resistance(filename, self.roll_amplitude)

        except Exception as e:
                msg.error(name, "Data could not be read from "+filename+" - "+str(e) )
                pass

        # define required entries in "config.xml"
        rc.register_required_parameter("wavespectrum",req_env_entries,"str")
        rc.register_required_parameter("wavespreading",req_env_entries,"str")
        rc.register_required_parameter("waveTp_s",req_env_entries,"float")
        rc.register_required_parameter("waveHs_m",req_env_entries,"float")
        rc.register_required_parameter("mainwavedir_deg",req_env_entries,"float")
        rc.register_required_parameter("Lpp_m",req_ship_entries,"float")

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
        self.units['Tp'] = 's'
        self.units['Hs'] = 'm'



    # match the frequencies
    def encounterRAO(self):
        '''
        resample the RAO for the momentary ship speed through the water:
        linear interpolation between the two neighbouring speeds of the file.
        The speeds in the file are given in knots, self.STW is in m/s.
        Outside the speed range of the file the nearest speed is used.
        '''
        speeds = np.asarray(self.speeds, dtype=float)
        v = np.clip(self.STW/0.514444, speeds[0], speeds[-1])

        # index of the upper neighbour (at least 1, so there is a lower one)
        i = int(np.clip(np.searchsorted(speeds, v), 1, len(speeds)-1))
        a = (v - speeds[i-1]) / (speeds[i] - speeds[i-1])

        encRAO_X = (1-a)*self.dataX[i-1] + a*self.dataX[i]
        encRAO_Y = (1-a)*self.dataY[i-1] + a*self.dataY[i]
        encRAO_N = (1-a)*self.dataN[i-1] + a*self.dataN[i]

        return encRAO_X, encRAO_Y, encRAO_N

    def calc(self, config, ship, env, fm):

        # the wave loads depend only on the sea state and the speed, not on the other
        # state variables: reuse the last result if nothing relevant changed
        key = (env['wavespectrum'], env['wavespreading'], env['waveHs_m'], env['waveTp_s'],
               env['mainwavedir_deg'], float(self.STW), ship['Lpp_m'])
        if key == getattr(self, '_cache_key', None):
            return self.F, self.M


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
        if Y != 0:
            self.loc = [ N/Y + ship['Lpp_m']/2, 0, 0]
        else:
            self.loc = [ ship['Lpp_m']/2, 0, 0]

        # output results
        self.results['Tp'] = env['waveTp_s']
        self.results['Hs'] = env['waveHs_m']
        #output forces and moments
        self.results['Fx'] = self.F[0]
        self.results['Fy'] = self.F[1]
        self.results['Fz'] = self.F[2]
        self.calcM()
        self.results['Mx'] = self.M[0]
        self.results['My'] = self.M[1]
        self.results['Mz'] = self.M[2]

        self._cache_key = key
        return self.F, self.M