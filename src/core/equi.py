import numpy as np
from scipy.optimize import differential_evolution, NonlinearConstraint
import inout.logging_table as logging_table
import inout.output as output
import matplotlib.pyplot as plt
from multiprocessing import Lock

class Equilibrium():
    '''
    this class wraps the input variables for the objectiveFunction.
    All necessary data for the objectiveFunction is containerized.
    This class is used to find an equilibrium condition only.
    '''

    def __init__(self,config,ship,env,ship_state,force_modules,opt_var_names):
        self.config = config
        self.ship = ship
        self.env = env
        self.ship_state = ship_state
        self.force_modules = force_modules
        self.opt_var_names = opt_var_names
        #self.logger=logging_table.LoggingTable('iteration.dat',['Iter',*opt_var_names,'Fx','Fy','Fz','Mx','My','Mz','RES'])

    def objectiveFunction(self, opt_var_values):
        '''
        this determines the sum of forces and moments
        and calculate the norm of the vector to return a scalar value

        the generic optimizer expects a 1D vector "opt_var_values". The length determines the number of optimization variables.
        
        opt_var_names:  List optimization variables in certain order (e.g. rudder angle, drift angle)
        '''

        # during the optimization loop and
        # for each optimization variable, save the current value
        # in a local self.ship_state
        # the order matters.
        for i,k in enumerate(self.opt_var_names):
            self.ship_state[k] = opt_var_values[i]
        
        F=[0,0,0]
        M=[0,0,0]
        #PDtotal=0
        for force in self.force_modules:
            
            # Update ship state here
            self.force_modules[force].update_state_variables(self.ship_state)

            #calcuate the forces,moments for each force component
            Fi, Mi = self.force_modules[force].calc(self.config, self.ship, self.env, self.force_modules)

            #now add to the total
            F=np.add(F,Fi)
            M=np.add(M,Mi)

            #for key in self.force_modules[force].results.keys():
            #    if 'PD' in key:
            #        PDtotal+= self.force_modules[force].results[key]

       
        # Depending on the setting in the "config" section of the XML,
        # vector components can be weighted.
        Fw=np.multiply(F,self.config['Weights_F'])
        Mw=np.multiply(M,self.config['Weights_M'])

        #only minimize forces components
        res=np.linalg.norm([*Fw,*Mw], ord=2)

        #add total power
        #res+=PDtotal

        #debug output
        #print(opt_var_values,
        #        '[{:.1f} {:.1f} {:.1f}]'.format(*F),
        #        '[{:.1f} {:.1f} {:.1f}]'.format(*M),
        #        f'res: {res:.1f}'
        #    )

        #return the residual float
        return res


class MinPower():
    '''
    this class wraps the input variables for the obejctiveFunction and constraints.
    All necessary data for the obejctiveFunction is containerized.
    objective function:   minimze power
    constraints:   force + moment equilibrium
    '''

    def __init__(self,config,ship,env,ship_state,force_modules,opt_var_names):
        self.config = config
        self.ship = ship
        self.env = env
        self.ship_state = ship_state
        self.force_modules = force_modules
        self.opt_var_names = opt_var_names
        self.ncalls=0
        # key of the state vector the force modules were last evaluated for,
        # with the results of that evaluation (equilibrium residual, total power)
        self._last_x=None
        self._last_res=None
        self._last_PD=None
        #self.logger=logging_table.LoggingTable('iteration.dat',['Iter',*opt_var_names,'Fx','Fy','Fz','Mx','My','Mz','RES'])

    def evaluate(self, opt_var_values):
        '''
        Evaluate all force modules for the given optimization variables, unless they
        were already evaluated for exactly these values (the objective and the
        constraint are called with the same vector, so this saves half the work).

        Afterwards ship_state and the results of all force modules correspond to
        opt_var_values.

        returns (residual of the force/moment equilibrium, total power PD)
        '''
        x=tuple(float(v) for v in opt_var_values)
        if x==self._last_x:
            return self._last_res, self._last_PD

        # during the optimization loop and for each optimization variable, save the current value
        # in a local self.ship_state, the order matters.
        for i,k in enumerate(self.opt_var_names):
            self.ship_state[k] = opt_var_values[i]

        # forces+moments equilibrium
        F=[0,0,0]
        M=[0,0,0]
        for force in self.force_modules:
            # Update ship state here
            self.force_modules[force].update_state_variables(self.ship_state)
            #calcuate the forces,moments for each force component
            Fi, Mi = self.force_modules[force].calc(self.config, self.ship, self.env, self.force_modules)
            #now add to the total
            F=np.add(F,Fi)
            M=np.add(M,Mi)
        self.ncalls+=1

        # Depending on the setting in the "config" section of the XML,
        # vector components can be weighted.
        Fw=np.multiply(F,self.config['Weights_F'])
        Mw=np.multiply(M,self.config['Weights_M'])

        # all forces and moment component need to be zero, as well as their sum,
        # so we can just return a single scalar
        res=np.linalg.norm([*Fw,*Mw], ord=2)

        # determine overall power consumption
        # from every force module that has results['PD']
        PDtotal=0
        for force in self.force_modules:
            for key in self.force_modules[force].results.keys():
                if 'PD' in key:
                    PDtotal+= self.force_modules[force].results[key]

        self._last_x=x
        self._last_res=res
        self._last_PD=PDtotal
        return res, PDtotal

    def objectiveFunction(self, opt_var_values):
        '''
        the objective is to minimize the total power consumption
        '''
        return self.evaluate(opt_var_values)[1]

    '''
    # Ideas for further constraints:
    1. delta >=0, so that the rudder produces lift in the same direction as the hull due to drift
    2. drift >=0, (wind only from stb)
    3. k1 >= k2, so that the yawing moment is reduced with the "sails"
    4. include the constraints in the config.xml ! how?
    '''

    def constr_f(self, opt_var_values):
        '''
        this function determines the sum of forces and moments
        the result should be zero (or very close to)
        '''
        return self.evaluate(opt_var_values)[0]




def findEquilibrium(config,ship,env,ship_state,force_modules,opt_var_names, opt_var_bounds, outputs, lock, id='', callback_output=False, result_last_call=[]):
    '''
    force_modules: collection of forces acting on the vessel
    
    The generic optimizer expects a 1D numeric vector "opt_var_values". The length determines the number of optimization variables.
    The optimizer does not deal with variable names. We need to ensure providing the optimizer with a numeric vector that contains
    the current values of the optimization variables in a consistent order! 
    "opt_var_values" is defined based on the entries find in "opt_var_names".
    The order of the entries must be the same as in "opt_var_names". Example:
        
        opt_var_names:  [ 'delta', 'rpm' ]    
        opt_var_values: [ 5.01   , 98.0  ]
   
    '''

    print('Starting simulation: '+id)
    MinPow1=MinPower(config,ship,env,ship_state,force_modules,opt_var_names)


    #set the initial values from previous run if available
    if len(result_last_call)>0:
        x0=result_last_call
    else:
        #otherwise use values as set in XML config file
        x0=[]
        for k in opt_var_names:
            x0.append( MinPow1.ship_state[k] )

    # Minimizer using SIMPLEX algorithm (local minima only, very initial guess dependend)
    '''
    res = minimize(Equi1.objectiveFunction, x0=opt_var_values0, 
        method='nelder-mead',
        options={'xatol'   : 1e-8, 
                 'disp'    : False,
                 'maxiter' : n*400,
                 'maxfev'  : n*400, 
                 'adaptive': True},
        bounds=opt_var_bounds)
    '''

    # define a callback funtion to watch the algorithm perform
    def callback(opt_var_values, convergence=0):
        # only provide output when explicitly told so
        # we dont want the output during matrix runs
        if callback_output:
            for n,v in zip(opt_var_names,opt_var_values):
                print(f'{n}:{v:.3f} ', end='')
            PDtotal=MinPow1.objectiveFunction(opt_var_values)
            equi=MinPow1.constr_f(opt_var_values)
            print(f'Equi:{equi:.1f} PDtotal:{PDtotal:.1f} kW')

    def callback_matplotlib(opt_var_values, convergence=0):
        # only provide output when explicitly told so
        # we dont want the output during matrix runs
        if callback_output:
            #for n,v in zip(opt_var_names,opt_var_values):
            #    print(f'{n}:{v:.3f} ', end='')
            PDtotal=MinPow1.objectiveFunction(opt_var_values)
            equi=MinPow1.constr_f(opt_var_values)
            val1=opt_var_values[0]
            if config['PlotLiveConvergence']:
                iteration_index.append(iteration_index[-1]+1)
                y_equi.append(equi)
                crv_equi.set_xdata(iteration_index)
                crv_equi.set_ydata(y_equi)
                ax_equi.set_xlim(0,iteration_index[-1])
                ax_equi.set_ylim(y_equi[-1]/10.0,y_equi[1]*10.0)
                #for name in opt_var_names:
                for n,v in zip(opt_var_names,opt_var_values):
                    y_val[n].append(v)
                    crv_val[n].set_xdata(iteration_index)
                    crv_val[n].set_ydata(y_val[n])
                    ax_val[n].cla()
                    ax_val[n].plot(iteration_index,y_val[n],'b-')
                    ax_val[n].grid()
                    ax_val[n].set_ylabel(n)
                    ax_val[n].set_xlim(0,iteration_index[-1])
                    r=max(y_val[n])-min(y_val[n])
                    ax_val[n].set_ylim(min(y_val[n])-0.1*r,max(y_val[n])+0.1*r)
                    ax_val[n].text( iteration_index[-1],y_val[n][-1],
                                f'{n}={y_val[n][-1]:.3f}',
                                horizontalalignment='right')
                y_power.append(PDtotal)
                crv_power.set_xdata(iteration_index)
                crv_power.set_ydata(y_power)
                ax_power.cla()
                ax_power.set_xlim(0,iteration_index[-1])
                ax_power.set_ylim(min(y_power),max(y_power))
                ax_power.text( iteration_index[-1], y_power[-1],
                           f'PD={y_power[-1]:.3f}',
                           horizontalalignment='right' )
                ax_power.grid()
                ax_power.set_ylabel('Power')
                ax_power.plot(iteration_index,y_power,'b-')
                fig.canvas.draw()
                fig.canvas.flush_events()

    # initialize interactive plot:
    iteration_index=[0]
    y_equi=[1.0]
    y_power=[1.0]
    
    if config['PlotLiveConvergence']:
        plt.ion()
        n_plots=2+len(opt_var_names)
        fig=plt.figure(figsize=(10,10))
        ax_equi=fig.add_subplot(100*n_plots+11)
        ax_equi.set_xlim(0,100)
        ax_equi.set_ylim(1e-2,1e10)
        ax_equi.grid()
        ax_equi.set_ylabel('Equilibrium')
        crv_equi,=ax_equi.semilogy(iteration_index,y_equi,'b-')
        ax_val={}
        crv_val={}
        y_val={}
        for name in opt_var_names:
            y_val[name]=[1.0]
            ax_val[name]=fig.add_subplot(100*n_plots+12+len(ax_val))
            ax_val[name].set_xlim(0,100)
            ax_val[name].set_ylim(0.0,1.0)
            ax_val[name].grid()
            ax_val[name].set_ylabel(name)
            crv_val_item,=ax_val[name].plot(iteration_index,y_val[name],'b-')
            crv_val[name]=crv_val_item
        ax_power=fig.add_subplot(100*n_plots+12+len(ax_val))
        ax_power.set_xlim(0,100)
        ax_power.set_ylim(1e-2,1e10)
        ax_power.grid()
        ax_power.set_ylabel('Power')
        crv_power,=ax_power.plot(iteration_index,y_power,'b-')
    
    res = differential_evolution(MinPow1.objectiveFunction, strategy='randtobest1exp',
            bounds=opt_var_bounds,
            x0=x0,  # initial guess for minimization (use from last run)
            tol=1.0,
            callback=callback_matplotlib,   # comment this out to see results during optimization
            constraints=(NonlinearConstraint(MinPow1.constr_f, -config['EquilibriumCriterion'], config['EquilibriumCriterion'])),
            polish=False,
            init='sobol',
            )
    
    if config['PlotLiveConvergence']: plt.ioff()

    # The optimizer's last function call was for some trial vector, not necessarily
    # the optimum. Evaluate the force modules once more at the optimum res.x, so that
    # ship_state and all force module results written below belong to the solution.
    MinPow1.evaluate(res.x)

    # copy the apparent wind derived by the aero force modules into the environment,
    # so it is available for the output
    for force in force_modules:
        if 'AWS_ms' in force_modules[force].__dict__.keys():
            env['AWA_deg'] = force_modules[force].AWA_deg
            env['AWS_ms'] = force_modules[force].AWS_ms

    if lock: lock.acquire()
    
    # write curent result to output
    output.write_all_outputs(outputs, config, ship, env, ship_state, force_modules,res.success,MinPow1.ncalls)

    print(f'Simulation {id:s} completed. Number of force evaluations was {MinPow1.ncalls:0001d}.',flush=True)
    if lock: lock.release()
    #res holds the optimum
    return res
