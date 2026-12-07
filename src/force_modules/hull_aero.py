import force_modules.forces as forces
import inout.readconfig as rc

class HullAero(forces.Aero):
    def __init__(self, name,cfgpath,config_dict,req_ship_entries, req_env_entries):
        super().__init__(name,cfgpath,config_dict,req_ship_entries, req_env_entries)
        
        
