import xml.etree.ElementTree as ET
import numpy as np
import force_modules.wind_forces_hull_from_file as wind_forces_hull_from_file
import force_modules.hull_hydro as hull_hydro
import inout.messages as msg
import force_modules.propellers as propellers
import force_modules.rudders as rudders
import force_modules.flettner_forces_from_file as flettner_forces_from_file
import force_modules.wave_forces_hull_from_uthlande as wave_forces_hull_from_uthlande
import force_modules.pods as pods
import force_modules.keels as keels
import force_modules.hull_ice as hull_ice
import force_modules.current_forces_from_file as current_forces_from_file
import force_modules.wave_drift_from_table as wave_drift_from_table
import force_modules.current_drag_element as current_drag_element
import force_modules.thrusters as thrusters
import force_modules.dynamic_allowance as dynamic_allowance
import inout.output as output
import os


# the following classes are not abstract and can be instantiated by the 
# readconfig() routine.
# New force modules must be added here!
valid_class_names={
  'windForcesHullFromFile'      : wind_forces_hull_from_file.WindForcesHullFromFile,
  'calmWaterResistanceFromFile' : hull_hydro.CalmWaterResistanceFromFile,
  'driftForceFromEqn'           : hull_hydro.DriftForceFromEqn,
  'DriftForceFromFile'          : hull_hydro.DriftForceFromFile,
  'rightingMomentFromFile'       : hull_hydro.rightingMomentFromFile,
  'rudderFromFile'              : rudders.RudderFromFile,
  'rudderFromEqn'               : rudders.RudderFromEqn,
  'propellerThrustFromFile'     : propellers.PropellerFromFile,
  'flettnerForcesFromFile'      : flettner_forces_from_file.FlettnerForcesFromFile,
  'meanWaveForceFromUthlande'   : wave_forces_hull_from_uthlande.WaveForcesHullFromUthlande,
  'PodFromFile'                 : pods.PodFromFile,
  'keelFromFile'                : keels.KeelFromFile,
  'IceDriftForceFromFile'       : hull_ice.IceDriftForceFromFile,
  'currentForcesFromFile'       : current_forces_from_file.CurrentForcesFromFile,
  'waveDriftFromTable'          : wave_drift_from_table.WaveDriftFromTable,
  'currentDragElement'          : current_drag_element.CurrentDragElement,
  'tunnelThruster'              : thrusters.TunnelThruster,
  'azimuthThruster'             : thrusters.AzimuthThruster,
  'dynamicAllowanceFromFile'    : dynamic_allowance.DynamicAllowanceFromFile,
}

unique_ids={}

def check_unique_id(context, id):
    if id in unique_ids.keys():
        msg.error(context,' Id '+id+' must be unique but was used before ('+unique_ids[id]+')',True)
    else:
        unique_ids[id]=context

def register_required_parameter(name,req_dict,param_type,default_value=None):
    '''
    Add a required parameter to a requirement dictionary.
    
    This method is a utility function called by instances of the force modules during initialisation.
    '''
    if (name in req_dict.keys()):
        if (default_value != req_dict[name][1]):
            msg.warning(name,"Parameter has already been registered with a different default value.")
    else:
        req_dict[name]=[param_type,default_value]
    return


def convertXMLDictEntry(name,config_dict,tag,type_id,default_value=None):
    '''    
    convert strings from xml file to respective values based on data type.
    This routine handles typical erros and also deals with default values.
    '''
    if tag in config_dict.keys():
        if (type_id=='float'):
            if ('state_id' in config_dict[tag][1].keys()):
                if (config_dict[tag][0]):
                    # A value is given although we have a state_id
                    # Issue an INFO message
                    msg.info(name,'The given value will be overwritten by the state vector entry.')
                else:
                    # We have a state_id and no value -> OK!
                    pass
            else:
                # We have no state_id given, so the value conversion must work out fine, 
                # otherwise we issue an error message.
                try:
                    return float(config_dict[tag][0])
                except:
                    # Value could not be converted.
                    if (config_dict[tag][0]):
                        # Reason: value contains error
                        msg.error(name,'Could not convert \''+str(config_dict[tag][0])+'\' in tag '+tag+' to float.',True)
                    else:
                        # Reason: no value given at all!
                        msg.error(name,'Omitting a value requires a state_id attribute',True)
            return 0.0
        elif (type_id=='float_vec'):
            try:
                return np.array(config_dict[tag][0].split(),dtype=float)
            except:
                if (config_dict[tag][0]):
                    msg.error(name,'Could not convert \''+config_dict[tag][0]+'\' in tag '+tag+' to float vector.',True)
                else:
                    msg.error(name,'Missing value',True)
                return np.array([0.0,0.0,0.0])
        elif (type_id=='unsigned'):
            try:
                result=int(config_dict[tag][0])
                if (result>=0):
                    return result
                else:
                    msg.error(name,'Could not convert \''+config_dict[tag][0]+'\' in tag '+tag+' to unsigned (value is negative).',True)
                    return 0 
            except:
                if (config_dict[tag][0]):
                    msg.error(name,'Could not convert \''+config_dict[tag][0]+'\' in tag '+tag+' to unsigned.',True)
                else:
                    msg.error(name,'Missing value',True)
                return 0
        elif (type_id=='int'):
            try:
                return int(config_dict[tag][0])
            except:
                if (config_dict[tag][0]):
                    msg.error(name,'Could not convert \''+config_dict[tag][0]+'\' in tag '+tag+' to int.',True)
                else:
                    msg.error(name,'Missing value',True)
                return 0
        elif (type_id=='str'):
            return config_dict[tag][0]
        elif (type_id=='unique_id'):
            if config_dict[tag][0] in unique_ids:
                msg.error(name,config_dict[tag][0]+' must be unique but has already been defined by '+unique_ids[config_dict[tag][0]])
            else:
                unique_ids[config_dict[tag][0]]=name
                return config_dict[tag][0]
        elif (type_id=='bool'):
            if config_dict[tag][0] in ['True','true','t','1','Yes','yes','y']:
                return True
            elif config_dict[tag][0] in ['False','false','f','0','No','no','n']:
                return False
            else:
                msg.error(name,'Could not convert \''+config_dict[tag][0]+'\' in tag '+tag+' to boolean.',True)
                return None
        else:
            msg.error(name,'No handler for type id '+type_id)
            return None
    else:
        if default_value==None:
            # Log an error message here
            msg.error(name,'Tag '+tag+' missing in xml file.',True)
            pass
        else:
            # Log an info  message here
            msg.info(name,'Using default value for '+tag+' ('+str(default_value)+')')
            return default_value
        
def convertXMLAttributesDictEntry(name,config_dict,tag,attribute,type_id,default_value=None):
    '''    
    convert strings from xml file to respective values based on data type.
    This routine handles typical erros and also deals with default values.
    '''
    if tag in config_dict.keys():
        if attribute in config_dict[tag][1].keys():
            if (type_id=='float'):
                try:
                    return float(config_dict[tag][1][attribute])
                except:
                    if not('state_id' in config_dict[tag][1].keys()):
                        msg.error(name,'Could not convert \''+config_dict[tag][1][attribute]+'\' in tag '+tag+' to float.',True)
                        return 0.0
            elif (type_id=='float_vec'):
                try:
                    return np.array(config_dict[tag][1][attribute].split(),dtype=float)
                except:
                    msg.error(name,'Could not convert \''+config_dict[tag][1][attribute]+'\' in tag '+tag+' to float vector.',True)
                    return np.array([0.0,0.0,0.0])
            elif (type_id=='int'):
                try:
                    return int(config_dict[tag][1][attribute])
                except:
                    msg.error(name,'Could not convert \''+config_dict[tag][1][attribute]+'\' in tag '+tag+' to int.',True)
                    return 0
            elif (type_id=='bool'):
                if config_dict[tag][1][attribute] in ['True','true','t','1','Yes','yes','y']:
                    return True
                elif config_dict[tag][1][attribute] in ['False','false','f','0','No','no','n']:
                    return False
                else:
                    msg.error(name,'Could not convert \''+config_dict[tag][1][attribute]+'\' in tag '+tag+' to boolean.',True)
                    return False
            elif (type_id=='str'):
                return config_dict[tag][1][attribute]
            elif (type_id=='unique_id'):
                if config_dict[tag][1][attribute] in unique_ids:
                    msg.error(name,config_dict[tag][1][attribute]+' must be unique but has already been defined by '+unique_ids[config_dict[tag][1][attribute]])
                else:
                    unique_ids[config_dict[tag][1][attribute]]=name
                    return config_dict[tag][1][attribute]
        else:
            if default_value==None:
                # Log an error message here
                msg.error(name,'Attribute '+tag+'.'+attribute+' missing in xml file.',True)
            else:
                # Log an info  message here
                msg.info(name,'Using default value for '+tag+'.'+attribute+' ('+str(default_value)+')')
                return default_value
    else:
        if default_value==None:
            # Log an error message here
            msg.error(name,'Tag '+tag+' missing in xml file.')
            pass
        else:
            # Log an info  message here
            msg.info(name,'Using default value for '+tag+' ('+str(default_value)+')')
            return default_value


def read_envelope(envelopeXML, cfgpath):
    '''
    optional <envelope run="yes"> section: DP capability envelope (see core/envelope.py)
        <directions_deg min="0" max="350" step="10"/>
        <wind_max_kn>100</wind_max_kn>            upper limit of the wind speed search
        <resolution_kn>0.1</resolution_kn>         accuracy of the limiting wind speed
        <sea_state_file>imca.dat</sea_state_file>  "wind_kn Hs_m Tp_s", sets Hs and Tp
        <wave_offset_deg>0</wave_offset_deg>       wave direction relative to the wind
        <wave_direction_deg>270</wave_direction_deg>      optional: waves from a fixed direction
                                                          (instead of wind direction + offset)
        <current_direction_deg>0</current_direction_deg>  optional: current from a fixed direction
                                                          (instead of the wind direction)
        <tolerance>0.005</tolerance>               allowed residual relative to the environmental load
        <optimizer>lp</optimizer>                  thrust allocation: "lp" (linear programs, global and
                                                   fast; tunnel/azimuth thrusters only), "local"
                                                   (multi-start L-BFGS-B) or "de" (differential evolution)
        <starts>16</starts>                        local: number of random start points (besides the
                                                   previous solution)
        <maxiter>200</maxiter>                     de: generations of the allocation optimizer
        <case_name>Case 22 (WCF)</case_name>       optional: name in the plot titles (default: config file name)
        <failed>T2, T5, T6</failed>                optional: failed thrusters, stated in the plot titles
    returns None if the section is missing or not switched on
    '''
    if envelopeXML is None or envelopeXML.get('run', 'no').lower() not in ('yes', 'true'):
        return None
    name = 'Envelope'
    d = {item.tag: [item.text, item.attrib] for item in envelopeXML}
    E = {}
    dmin = convertXMLAttributesDictEntry(name, d, 'directions_deg', 'min', 'float', 0.0)
    dmax = convertXMLAttributesDictEntry(name, d, 'directions_deg', 'max', 'float', 350.0)
    step = convertXMLAttributesDictEntry(name, d, 'directions_deg', 'step', 'float', 10.0)
    E['directions'] = [float(x) for x in np.arange(dmin, dmax + step/2, step)]
    E['wind_max_kn'] = convertXMLDictEntry(name, d, 'wind_max_kn', 'float', 100.0)
    E['resolution_kn'] = convertXMLDictEntry(name, d, 'resolution_kn', 'float', 0.1)
    E['wave_offset_deg'] = convertXMLDictEntry(name, d, 'wave_offset_deg', 'float', 0.0)
    E['wave_direction_deg'] = convertXMLDictEntry(name, d, 'wave_direction_deg', 'float') if 'wave_direction_deg' in d else None
    E['current_direction_deg'] = convertXMLDictEntry(name, d, 'current_direction_deg', 'float') if 'current_direction_deg' in d else None
    E['tolerance'] = convertXMLDictEntry(name, d, 'tolerance', 'float', 0.005)
    E['optimizer'] = convertXMLDictEntry(name, d, 'optimizer', 'str', 'lp').strip().lower()
    if E['optimizer'] not in ('lp', 'local', 'de'):
        msg.error(name, 'optimizer must be "lp", "local" or "de", not ' + E['optimizer'])
    E['starts'] = convertXMLDictEntry(name, d, 'starts', 'int', 16)
    E['maxiter'] = convertXMLDictEntry(name, d, 'maxiter', 'int', 200)
    E['seed'] = convertXMLDictEntry(name, d, 'seed', 'int', 1)
    E['case_name'] = (d['case_name'][0] or '').strip() if 'case_name' in d else None
    E['failed'] = (d['failed'][0] or '').strip() if 'failed' in d else None
    E['sea_state'] = None
    if 'sea_state_file' in d:
        import core.envelope as envelope
        filename = os.path.join(cfgpath, convertXMLDictEntry(name, d, 'sea_state_file', 'str'))
        try:
            E['sea_state'] = envelope.read_sea_state_table(filename)
        except Exception as e:
            msg.error(name, 'Data could not be read from ' + filename + ' - ' + str(e))
    return E


def readconfig(filename):
    '''
    Read configuration file. The file has a very dynamic format with respect to mandatory data. 
    An arbitrary set of force modules can be defined. This set also defines certain tags in the ship configuration 
    which need to be present. The state vector of the ship will be composed of all items in any force module attached to 
    a state_id. 
    '''
    msg.info('Infrastrucure','Reading '+filename+' ...')    

    cfgpath=os.path.dirname(filename)
    
    try:
        tree = ET.parse(filename)
    except Exception as e:
        msg.error('While reading '+filename,str(e))
    root = tree.getroot()
    shipXML = root.find('ship')
    # Read and parse force modules first:
    forceModulesXML = root.find('forceModules')
    force_modules={}
    req_ship_entries={} # Required entries in ship section of XML file
    req_env_entries={} # Required entries in environment section of XML file
    state_vec={}
    for fm in forceModulesXML:
        className=fm.tag
        # Check if the classname exists:
        if className in valid_class_names.keys():
            # Check if we have a name:
            if 'name' in fm.attrib.keys():
                instanceName=fm.attrib['name']
            else:
                instanceName='NAME_MISSING'
                msg.error(fm.tag,'Name attribute missing!',True)

            config_dict={}
            for item in fm:
                config_dict[item.tag]=[item.text,item.attrib]
            force_modules[instanceName]=valid_class_names[className](instanceName,cfgpath,config_dict,req_ship_entries,req_env_entries)
            # Add tags with state_id to state_vector:
            for item in force_modules[instanceName].state_variables:
                state_vec[item]=0.0

        else:
            msg.error(className,'No such force module entity.',True)
    # First read state vector values:
    state_vec_attributes={}
    stateVecXML=root.find('stateVector')
    config_dict={}
    for item in stateVecXML:
        config_dict[item.tag]=[item.text,item.attrib]
    for item in state_vec:
        state_vec[item]=convertXMLDictEntry('State Vector', config_dict, item, 'float')
        opt_flag=convertXMLAttributesDictEntry('State Vector', config_dict, item,'optimize','bool')
        if opt_flag:
            opt_min=convertXMLAttributesDictEntry('State Vector', config_dict, item,'min','float')
            opt_max=convertXMLAttributesDictEntry('State Vector', config_dict, item,'max','float')
        else:
            opt_min=convertXMLAttributesDictEntry('State Vector', config_dict, item,'min','float',state_vec[item])
            opt_max=convertXMLAttributesDictEntry('State Vector', config_dict, item,'max','float',state_vec[item])
        state_vec_attributes[item]={'optimize':opt_flag,
                                    'min':opt_min,
                                    'max':opt_max }
    # Now we know which ship properties are needed by the required by the force modules, so we can
    # read the ship section:
    shipXML=root.find('ship')
    ship = {}
    config_dict = {}
    for item in shipXML:
        config_dict[item.tag]=[item.text,item.attrib]
    for item in req_ship_entries:
        ship[item]=convertXMLDictEntry('Ship Properties', config_dict, item, req_ship_entries[item][0],req_ship_entries[item][1])
    # Read the environment section
    envXML=root.find('environment')
    config_dict={}
    environment={}
    for item in envXML:
        config_dict[item.tag]=[item.text,item.attrib]
    for item in req_env_entries:
        environment[item]=convertXMLDictEntry('Environmental Properties', config_dict, item, req_env_entries[item][0],req_env_entries[item][1])
    
    # Read config section:
    configXML=root.find('solver')
    config_dict={}
    config={}
    for item in configXML:
        config_dict[item.tag]=[item.text,item.attrib]
    config['Weights_F']=convertXMLDictEntry('Solver Section', config_dict, 'dimensionWeightsForces', 'float_vec', [1.0,1.0,1.0])
    config['Weights_M']=convertXMLDictEntry('Solver Section', config_dict, 'dimensionWeightsMoments', 'float_vec', [1.0,1.0,1.0])
    config['EquilibriumCriterion']=convertXMLDictEntry('Solver Section', config_dict, 'equilibriumCriterion', 'float',1.0)
    config['PlotLiveConvergence']=convertXMLDictEntry('Solver Section', config_dict, 'plotLiveConvergence', 'bool', False)
    config['nProcesses']=convertXMLDictEntry('Solver Section', config_dict, 'nProcesses', 'int', 1)
    
    # Read the optional DP capability envelope section:
    config['Envelope'] = read_envelope(root.find('envelope'), cfgpath)

    #Read output section:
    outputXML = root.find('output')
    outputs=[]
    for item in outputXML:
        config_dict={}
        config_dict[item.tag]=[item.text,item.attrib]
        #append class instances to the list in outputs
        outputs.append(
            output.OutputToFile(
                config_dict,
                force_modules,
                environment,
                state_vec,
                filename,
            )
        )
        
        
    # Why are the convertXML helper functions not used in the following section?
        
    # Read calc_matrix section:
    calcMatrixXML = root.find('calc_matrix')
    config_dict = {}
    CalcMatrix = {}
    #check if this should be run
    s=calcMatrixXML.get('run').lower()
    if s=='true' or s=='yes':
        for section in calcMatrixXML:
            for item in section:
                if item.text == 'True':
                    config_dict[item.tag]=[item.text,item.attrib]
                    Step = float(item.attrib['steps'])
                    Min = float(item.attrib['min'])
                    Max = float(item.attrib['max'])
                    if Min == Max:
                        msg.warning(item.tag,'Flag is True but Min = Max. Taking value from environment or stateVector.')
                    else:
                        Steps = int((Max-Min)/Step)+1
                        CalcMatrix[item.tag] = np.linspace(Min,Max,Steps,endpoint=True)  
                    # check if item is also optimized:
                    if item.tag in list(state_vec_attributes.keys()):
                        if state_vec_attributes[item.tag]['optimize'] == True:
                            msg.warning(item.tag,'is also optimized.')
    else:
        msg.info('CalcMatrix','Deactivated in XML config.')
    msg.info('Infrastrucure','Reading '+filename+' completed.')




    return force_modules,state_vec,state_vec_attributes,ship,environment,config,CalcMatrix, outputs
