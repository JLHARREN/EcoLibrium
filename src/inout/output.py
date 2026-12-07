import pandas as pd
import numpy as np
import inout.readconfig as rc
from os import makedirs
from os.path import exists

# Better manage these by top-level part, so removed here:
#outputs = []      # e.g. files where to save the outputs


class OutputToFile():
    '''
    filename: output file name
    columns: list of "IDs" of force modules or entries in "state"
    force_modules: class instances of currently active force modules
    '''

    def __init__(self, config_dict, force_modules, environment, state_vec, configfilename):
        # read attributes
        self.filename = rc.convertXMLAttributesDictEntry(
            'output', config_dict, 'file', 'filename', 'str')
        self.decimal_places = rc.convertXMLAttributesDictEntry(
            'output', config_dict, 'file', 'decimals', 'int', default_value=6)
        self.sep = rc.convertXMLAttributesDictEntry(
            'output', config_dict, 'file', 'separator', 'str', default_value=';')
        self.append = rc.convertXMLAttributesDictEntry(
            'output', config_dict, 'file', 'append', 'bool', default_value=True )
        
        # get all requested columns
        # A: user may select a force module by name e.g. "Prop", then report all forces, moments and specific results
        # B: user may select specific value, e.g. "Prop.Fx", then only report this value and nothing else
        self.columns = []
        for item in config_dict['file'][0].strip().replace('\n',',').split(','):
            id = item.strip()
            if (id in force_modules.keys()):
                for result_item in force_modules[id].results.keys():
                    self.columns.append(id+"."+result_item)
            elif id != '':
                self.columns.append(id)

        # create a subfolder for this configfile
        self.outfolder=f'results_{configfilename[:-4]}'
        makedirs(self.outfolder, exist_ok=True)

        #if file does not exist yet, make sure to write header
        if exists(self.outfolder+'/'+self.filename):
            writeheader=False
        else:
            writeheader=True
        # lets open the file
        # To make everything work in a parallel (multiprocessing) context, we cannot
        # have filehandles as members of the object (they are not pickable). So we have to keep 
        # filehandles local and close and re-open files:
        if self.append:
            fh = open(self.outfolder+'/'+self.filename, 'a+')
        else:
            writeheader=True
            fh = open(self.outfolder+'/'+self.filename, 'w')

        # list of widths of the columns:  example 6 decimal places and E-notation  1.00000E-05
        # the width is determined by either the size of decimal places, or the name of the force module
        self.columnwidths = [max(self.decimal_places+7, len(c))
                             for c in self.columns]

        # build the header
        # 08.07.2021 for formating multiple header columns
        headerline = ''
        subheader = ''  # below the headerline
        units = ''      # row for the desired units for specific modules
        for c, w in zip(self.columns, self.columnwidths):
            
            # split into components
            cs = c.split('.')

            if c in environment:
                name = 'ENV'
                headerline += name.rjust(w, ' ')+self.sep
                
                # try to guess unit:
                if '_' in cs[0]:
                    subheader += cs[0].split('_')[0].rjust(w, ' ')+self.sep
                    unit       = cs[0].split('_')[1]
                else:
                    subheader += cs[0].rjust(w, ' ')+self.sep
                    unit='[?]'

            if c in state_vec:
                name = 'State'
                headerline += name.rjust(w, ' ')+self.sep
                # try to guess subheader and unit:
                if '_' in c:
                    subheader += cs[0].split('_')[0].rjust(w, ' ')+self.sep
                    unit       = cs[0].split('_')[1]
                else:
                    subheader += cs[0].rjust(w, ' ')+self.sep
                    unit='[?]'

            if cs[0].strip() in force_modules:
                headerline += cs[0].rjust(w, ' ')+self.sep
                if len(cs) > 1:
                    subheader += cs[1].rjust(w, ' ')+self.sep
                    unit = force_modules[cs[0]].units.get(cs[1])

            units += unit.rjust(w, ' ')+self.sep
            
        # Columns for success status and number of iterations:
        headerline += 'Algorithm'.rjust(w, ' ')+self.sep+'Algorithm'.rjust(w, ' ')+self.sep
        subheader  += 'Success'.rjust(w, ' ')+self.sep+'Iterations'.rjust(w, ' ')+self.sep
        units      += '-'.rjust(w,' ')+self.sep+'-'.rjust(w, ' ')+self.sep
            
        #now write that to file
        if writeheader:
            fh.write(headerline + '\n')
            fh.write(subheader + '\n')
            fh.write(units + '\n')
            fh.flush()
        fh.close()

    def float2str(self, flt, width):
        return '{:{w}.{d}E}'.format(
            flt, d=self.decimal_places, w=width)+self.sep
            
    def int2str(self, n, width):
        return '{:{d}d}'.format(
            n, d=width)+self.sep

    #def write_output(self, config, ship, environment, ship_state, force_modules, configfile):
    def write_output(self, config, ship, environment, ship_state, force_modules, success=True, n_iter=0):
        line = ''
        for c, w in zip(self.columns, self.columnwidths):
            cs = c.split('.')  # force module

            # check for environment:
            if c in environment.keys():
                line += self.float2str(environment[c], w)

            # check for ship state:
            if c in ship_state.keys():
                line += self.float2str(ship_state[c], w)

            # check for force module:
            for fm in force_modules:
                if cs[0] == fm:
                    # did the user only wnat part of the force module?
                    if len(cs) > 1:
                        line += self.float2str(
                            force_modules[fm].results[cs[1]], w)
                    else:
                        #give forces and moments
                        
                        #and anything contained in "results"
                        for k in force_modules[fm].results.keys():
                            line += self.float2str(
                                force_modules[fm].results[k], w)
            
        if success:
            line += self.int2str(1,w)
        else:
            line += self.int2str(0,w)
                
        line += self.int2str(n_iter,w)
            
        # write to file
        fh = open(self.outfolder+'/'+self.filename, 'a+')
        fh.write(line+'\n')
        fh.flush()
        fh.close()

def write_all_outputs(outputs, config, ship, environment, ship_state, force_modules, success, n_iter):
    '''
    write current results to specified files
    '''
    for output in outputs:
        output.write_output(config, ship, environment,
                            ship_state, force_modules,success,n_iter)
