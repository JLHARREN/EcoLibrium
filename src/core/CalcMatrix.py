from core.equi import findEquilibrium
#import numpy as np


class ExecCalcMatrix():
    '''
    This class enables a recursive call of the FillTaskList function to fill the Tasklist according to the calculation
    matrix as defined in the dictionary CalcMatrix
    01.12.2020 Tkl
    '''    
    def __init__(self,config,ship,environment,ship_state,force_modules,opt_var_names,opt_var_bounds, CalcMatrix, TaskList):
            
        self.CalcMatrix = CalcMatrix
        
    def FillTaskList(self,config,ship,environment,ship_state,force_modules,opt_var_names,opt_var_bounds, CalcMatrix, TaskList):
        Keys = list(self.CalcMatrix.keys())
        Values = list(self.CalcMatrix.values())
        
        # in case that more than one keys are present in the CalcMatrix dictionary do the recursive loop
        if len(Keys) > 1:    
            # take first key in CalcMatrix dictionary    
            Key = list(self.CalcMatrix.keys())[0]
            CalcMatrix = self.CalcMatrix.copy()
            # drop the key from the CalcMatrix for recursive call of FillTaskList Function
            for key1 in list(self.CalcMatrix.keys()):
                if key1 == Key:
                    KeyDel = key1
            del CalcMatrix[KeyDel]
            
            # Loop over values of the Key and do the recursive call for each value
            for i, Value in enumerate(self.CalcMatrix[Key]):
                # update ship_state and environment
                if Key in environment.keys():
                    environment[Key] = Value
                if Key in ship_state.keys():
                    ship_state[Key] = Value
            
                self.Exec = ExecCalcMatrix(config,ship,environment,ship_state,force_modules,opt_var_names,opt_var_bounds, CalcMatrix, TaskList)                        
                self.Exec.FillTaskList(config,ship,environment,ship_state,force_modules,opt_var_names,opt_var_bounds, CalcMatrix, TaskList)            
        
        # in case that only one key is in CalcMatrix, write Tasklist
        # WARNING: "Evil programming" - should be improved
        elif isinstance(Values,list):            
            for Val in list(self.CalcMatrix.values())[0]:
                # update ship_state and environment with Keys[0] (see line 16)
                if Keys[0] in environment.keys():
                    environment[Keys[0]] = Val
                if Keys[0] in ship_state.keys():
                    ship_state[Keys[0]] = Val
                TaskList.append({'ship_state': ship_state.copy(), 'environment': environment.copy()})
