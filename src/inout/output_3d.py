"""
Collection of tools to write out 3D reprensentation of
output data, e.g. forces to view in paraview


3.12.21:  output to subfolder with "configfile" name in it

"""

from glob import glob
from os import remove, makedirs
import numpy as np
from matplotlib import pyplot as plt
from inout.draw_ship import *

# write vtu files for each iteration
def write_vtu(force_modules, counter):
    import meshio
    """
    writes vtu file.
    input:
        force_modules: array of force components acting on the ship
        counter:      iteration count
    return:
        None.
    """
    # remove existing files
    for f in glob("forces/forces_*.vtu"):
        remove(f)

    # create outfile name
    makedirs("forces", exist_ok=True)

    outfile = f"forces/forces_{counter:04d}.vtu"

    # split up forces
    vtu_points = []
    vtu_forces = []
    for j, force in enumerate(force_modules.keys()):
        vtu_points.append(force_modules[force].loc)
        vtu_forces.append(force_modules[force].F)
        print(force_modules[force].name, force_modules[force].F)

    cellarray = []
    for i, p in enumerate(vtu_points):
        cellarray.append([i])
    cells = [("vertex", np.array(cellarray))]

    meshio.write_points_cells(
        outfile,
        vtu_points,
        cells,
        point_data={"forces": np.array(vtu_forces)},
        binary=True,
    )


def plot_forces(force_modules, ship, state_vec, environment, folder, show=True):
    '''
    plot all forces in a 2D plot using maptlotlib

    configfile:  use the name of the configfile to store plots in subfolder with that name

    '''

    #gather some variables
    TWD=environment["TWD_deg"]
    TWS=environment["TWS_ms"]
    AWA=environment["AWA_deg"]
    AWS=environment["AWS_ms"]

    if "mainwavedir_deg" in environment.keys():
        mu=environment["mainwavedir_deg"]
        Hs=environment["waveHs_m"]
        Tp=environment["waveTp_s"]

    # colors to be used in order for the force arrows
    colors = [
        "tab:blue",
        "tab:orange",
        "tab:red",
        "tab:green",
        "tab:purple",
        "tab:brown",
        "tab:pink",
        "tab:gray",
        "tab:olive",
        "tab:cyan",
        "darkblue",
        "pink",
        "skyblue",
        "salmon",
    ]

    # split up forces
    points = []
    forces = []
    names = []
    results = []
    for force in force_modules:
        points.append(force_modules[force].loc)
        forces.append(force_modules[force].F)
        names.append(force_modules[force].name)
        results.append(force_modules[force].results)

    fig = plt.figure(figsize=[10, 5])
    
    #prepare the title
    title="Equilibrium Forces (Surge, Sway, Yaw)"+'\n'
    title+= f'Speed V = {(state_vec["STW"]/0.51444):.1f} kts'+', '
    try: title+= r'Helm angle $\delta $'+f' = {state_vec["delta"]:.1f}°'+', '
    except: pass
    try: title+= r'Heel angle $\phi $'+f' = {state_vec["phi"]:.1f}°'+', '
    except: pass
    title+= r'Drift angle $\beta $'+f' = {state_vec["beta"]:.1f}°'+'\n'
    try: title+=f'Ice thickness: {state_vec["thick"]:.2f} m'+'\n'
    except: pass

    if "TWD_deg" in environment.keys():
        title+=f'Wind True : {TWD:.0f}° {TWS:.1f} m/s'+', '
        title+=f'Apparent: {AWA:.1f}° {AWS:.1f} m/s'+'\n'
    if "mainwavedir_deg" in environment.keys():
        title+=f'Waves: {mu}° Hs = {Hs} m  Tp ={Tp} s'+'\n'
    

    # X,Y plot
    ax0 = fig.add_subplot(111)
    ax0.set_title(title, fontsize=10)
    ax0.set_aspect("equal", "datalim")
    #O = [0, 0]

    #plot wind quivers
    xmin,xmax=(-0.1*ship["Lpp_m"], 1.1*ship["Lpp_m"])
    ymin,ymax=(-0.32*ship["Lpp_m"], 0.322*ship["Lpp_m"])
    gridsize=0.032*ship["Lpp_m"]
    X,Y = np.meshgrid(np.arange(xmin, xmax, gridsize), np.arange(ymin, ymax, gridsize))
    U =  np.cos( np.radians(AWA+180))*AWS
    V = -np.sin( np.radians(AWA+180))*AWS
    Q=ax0.quiver(X,Y,U,V,units='width',color='lightblue')
    qk=ax0.quiverkey(Q, 0.83, 0.9, 10, r'App. Wind $10 \frac{m}{s}$', labelpos='E',
                   coordinates='figure')


    #plot wave quivers
    if 'mainwavedir_deg' in environment.keys():
        gridsize=0.1*ship["Lpp_m"]
        X,Y = np.meshgrid(np.arange(xmin, xmax, gridsize), np.arange(ymin, ymax, gridsize))
        U = np.cos( np.radians(-environment['mainwavedir_deg']+180))*environment['waveHs_m']
        V = np.sin( np.radians(-environment['mainwavedir_deg']+180))*environment['waveHs_m']
        Q=ax0.quiver(X,Y,U,V,units='width',color='lightgreen',alpha=0.5)
        #qk=ax0.quiverkey(Q, 0.85, 0.85, 2, r'Hs = 2 m', labelpos='E', coordinates='figure')


    # draw the ship outline
    for patch in drawship(
        [ship["Lpp_m"] / 2], [0], [0], ship["Lpp_m"], ship["B_m"], True, "black", "white"
    ):
        ax0.add_patch(patch)

    #plot forces
    for i, (f, p, n, r) in enumerate(zip(forces, points, names, results)):
        ax0.plot(p[0],p[1],'k+')
        #only plot arrow if the X+Y force is >0
        if np.sqrt(f[0]**2 + f[1]**2) > 0:
            label=f'{n}: {np.linalg.norm(f)/1000:.1f} kN'
            if 'PD' in r.keys():
                label+=f'\n({(r["PD"]):.1f} kW'
                if 'RPM' in r.keys():
                    label+=f' @{r["RPM"]:.0f} rpm)'
                else:
                    label+=')'

            #if p[0] is outside the ship, then plot 0.95 xmax
            if p[0]>xmax:
                xarrow=1.05*xmax
                ax0.text(1.05*xmax,p[1],f'@{p[0]:.0f}m',horizontalalignment='center')
            else:
                xarrow=p[0]
            
            ax0.arrow(
                xarrow,
                p[1],
                f[0] / 10000,   #ensure scaling reasonable to ship length
                f[1] / 10000,
                width=1,  #size of the arrows
                label=label,
                ec=colors[i],
                fc=colors[i],
            )
        else:
            ax0.plot(p[0],p[1],'.',color=colors[i],label=f'{n}: {np.linalg.norm(f)/1000:.1f} kN',)

    #set plot boundaries. DONT 16.12.2024 JL
    #ax0.set_xlim([xmin,xmax])
    #ax0.set_ylim([ymin,ymax])

    fig.tight_layout()

    #place legend outside
    box = ax0.get_position()
    ax0.set_position([box.x0, box.y0, box.width * 0.8, box.height])
    ax0.legend(loc="center left", bbox_to_anchor=(1.0, 0.6))

    # create outfile name
    outfolder=f'{folder}/forces'
    makedirs(outfolder, exist_ok=True)

    # create unique output name
    outfile=f'{outfolder}/equi'
    if 'TWS_ms' in environment.keys():
        outfile+=f'_TWS={environment["TWS_ms"]:.3g}'
    if 'TWD_deg' in environment.keys():
        outfile+=f'_TWD={environment["TWD_deg"]:03.0f}'
    for key in state_vec:
        outfile+=f'_{key}={state_vec[key]:.3g}'
    outfile+='.pdf'

    plt.savefig(outfile)
    if show: 
        plt.show()
    else:
        plt.close()
    
    