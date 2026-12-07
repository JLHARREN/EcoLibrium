'''
This is HSVA's powering predicition program (PPP) to determine the required
propulsion power in equilibrium condition and 6 Degrees of freedom of
a ship in a given environmental condition such as wind, waves and
current. Aimed at wind assisted propulsion concepts.

# contributors
 - Jörg Brunswig [JB]
 - Jörn Kröger [JK]
 - Jan Lassen [JL]
 - Manasés Tello Ruiz [MTR]
 - Thomas Klemme [TKL]

# changelog
09/2020    initial version [JB,JK,JL]
'''

from core.CalcMatrix import ExecCalcMatrix
import inout.output_3d as output_3d
from core.equi import findEquilibrium
import inout.readconfig as rc
import inout.messages as msg
import inout.output as output
import progressbar
import argparse
import os, subprocess
from multiprocessing import Pool, Process, Lock, Manager
import time

def describe_environment(environment):
    '''short list of the environment entries for console output (numbers formatted, text as is)'''
    return [f'{k}={v:.3g}' if isinstance(v,(int,float)) else f'{k}={v}'
            for k,v in environment.items() if 'rho_' not in k and 'AW' not in k]


def proc_error(error_msg):
    print(error_msg,flush=True)


def run(filename: str):
    msg.init_errors()


    # parse xml file and create all configuration objects:
    force_modules, ship_state, state_attributes, ship, environment, config, CalcMatrix, outputs = rc.readconfig(filename)

    # enable stopping on an error (e.g. during reading of the XML)
    msg.stop_on_error()


    # List of variables to be optimized. MUST be subset of ship_state
    # ToDo: will be defined in XML, remove this shit
    opt_var_names = []
    opt_var_bounds = []
    for item in state_attributes:
        if state_attributes[item]['optimize']:
            opt_var_names.append(item)
            opt_var_bounds.append(
                [state_attributes[item]['min'], state_attributes[item]['max']])

    # DP capability envelope instead of a single equilibrium or a matrix
    if config.get('Envelope'):
        import core.envelope as envelope
        envelope.run(config, ship, environment, ship_state, force_modules,
                     opt_var_names, opt_var_bounds, filename)
        return

    # In case of empty Calcmatrix run single findEquilibrium else run Matrix
    if len(CalcMatrix) == 0:
    
        # what are we doing:
        print('Optimising for:',describe_environment(environment))
    
        # run optimizer
        res = findEquilibrium(config, ship, environment,
                              ship_state, force_modules, opt_var_names, opt_var_bounds, outputs, None, 
                              callback_output=True)
        print(res)

    
        PDtotal=0
        for force in force_modules:
            # update the environment with apparent wind angle
            if 'AWS_ms' in force_modules[force].__dict__.keys():
                environment['AWA_deg'] = force_modules[force].AWA_deg
                environment['AWS_ms'] = force_modules[force].AWS_ms
            # calculate total power
            if 'PD' in force_modules[force].results.keys():
                PDtotal+=force_modules[force].results['PD']
        
    
        # was is successful?
        if res.success:
            # print converged solution:
            print('\tsolved: ',[f'{k}={v:.3g}' for k,v in ship_state.items()])
            print('\tPDtotal: ',f'{PDtotal:.1f} kW')

            # write curent result to output
            #output.write_all_outputs(outputs, config, ship, environment,
            #                        ship_state, force_modules,
            #                        filename)

            # show 2D forces plot, only if converged
            output_3d.plot_forces(force_modules, ship, ship_state,
                                  environment, folder=outputs[0].outfolder, show=True)
    
        else:
            print('\t##### ERROR: Optimizer not converged! #####')

    else:
        # Create a TaskList with all iterations for the CalcMatrix
        TaskList = []
        Exec = ExecCalcMatrix(config, ship, environment, ship_state,
                              force_modules, opt_var_names, opt_var_bounds, CalcMatrix, TaskList)
        Exec.FillTaskList(config, ship, environment, ship_state, force_modules,
                          opt_var_names, opt_var_bounds, CalcMatrix, TaskList)

        result_last_call=[]
        # progressbar (see pip "progressbar2")
        if config['nProcesses']==1:
            with progressbar.ProgressBar(max_value=len(TaskList), redirect_stdout=True) as bar:

                # Run all tasks from TaskList sequentially
                # ToDo: Implement parallel execution of Tasks
                for i,Task in enumerate(TaskList):
                    #apply the current state and environment
                    ship_state = Task['ship_state']
                    environment = Task['environment']
                    #update progressbar
                    bar.update(i)
                    # what are we doing:
                    print('Optimising for:',describe_environment(environment))
                    #run
                    res = findEquilibrium(config, ship, environment,
                                          ship_state, force_modules, opt_var_names, opt_var_bounds, outputs, None, result_last_call=result_last_call)

                    # save the last result 
                    result_last_call = res.x

                    # update the environment with apparent wind angle
                    for force in force_modules:
                        if 'AWS_ms' in force_modules[force].__dict__.keys():
                            environment['AWA_deg'] = force_modules[force].AWA_deg
                            environment['AWS_ms'] = force_modules[force].AWS_ms

                    if res.success:
                        # print converged solution:
                        print('\tsolved: ',[f'{k}={v:.3g}' for k,v in ship_state.items()])

                        # write curent result to output
                        #output.write_all_outputs(
                        #    outputs, config, ship, environment, ship_state, force_modules,filename)

                        # show 2D forces plot
                        output_3d.plot_forces(force_modules, ship,
                                              ship_state, environment, folder=outputs[0].outfolder, show=False)

                        # print results from force modules
                        #for fm in force_modules:
                        #    print('\t', fm, force_modules[fm].results.keys())
                    else:
                        print('\t##### ERROR: Optimizer not converged! #####')
        else:
            # If more than one cpu is used:
            m=Manager()
            lock=m.Lock()
            res_collection=[]
            ncpus=config['nProcesses']
            with Pool(processes=ncpus) as p:
                print('Configuring tasks found in matrix...')
                for i,Task in enumerate(TaskList):
                    #apply the current state and environment
                    ship_state = Task['ship_state']
                    environment = Task['environment']
                    id=str(i+1)+' / '+str(len(TaskList))
                    res = p.apply_async(findEquilibrium,[config, ship, environment,
                                          ship_state, force_modules, opt_var_names, opt_var_bounds,outputs,lock,id],
                                           error_callback=proc_error )
                    res_collection.append(res)
                p.close()
                print(f'Distributing {len(TaskList):001d} jobs across {ncpus:001d} cpus.')
                time_start=time.time()
                p.join()
                print(f'Computation took {time.time()-time_start:0.1f}s')
            for i,res in enumerate(res_collection):
                print(f'Result #{i:001d}:')
                print(res.get())


def write_version(result_dir):
    '''
    store the git version of the source code next to the results,
    so every result can be traced back to the code that produced it
    '''
    source_dir=os.path.dirname(os.path.abspath(__file__))
    try:
        version=subprocess.run(['git','-C',source_dir,'describe','--always','--dirty'],
                               capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        version='unknown'
    os.makedirs(result_dir, exist_ok=True)
    with open(os.path.join(result_dir,'version.txt'),'w') as fh:
        fh.write(version+'\n')


def main():
    # ppp is being called directly from console -> parse arguments before starting computation
    parser = argparse.ArgumentParser(
        description='EcoLibrium - HSVA powering prediction for wind assisted propulsion in given environmental conditions.\n Run this from within the data folder, where your config.xml is located.')
    parser.add_argument('configfile', type=str, nargs='?', default='config.xml',
                    help='main XML config file ')
    args = parser.parse_args()

    # same folder name as used by inout.output.OutputToFile
    write_version(f'results_{args.configfile[:-4]}')

    run(args.configfile)


if __name__ == "__main__":
    main()
