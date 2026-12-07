'''
Draws ship outline onto a plot
just submit the full x,y arrays. this function will only place ships at every other ship length

v0.3	07.10.2016	JL	decide whether to plot every point or at every other ship length (default is at every other ship length)
v0.2	13.07.2016	JL	return array of ship pathes
v0.1	13.07.2016	JL	initial version
'''
import matplotlib.lines as mlines
from matplotlib.path import Path
import matplotlib.patches as patches
from math import sin,cos,sqrt

def placepatch(X,Y,Psi,lpp,b):
	#ship coordinates
	#ship outline points from stern to bow
	x1=-0.500*lpp
	y1=0.892*b/2
	x2=-0.470*lpp
	y2=0.974*b/2
	x3=-0.376*lpp
	y3=1.000*b/2
	x4= 0.100*lpp
	y4=1.000*b/2
	x5= 0.200*lpp
	y5=1.000*b/2
	x6= 0.300*lpp
	y6=0.945*b/2
	x7= 0.400*lpp
	y7=0.783*b/2
	x8= 0.448*lpp
	y8=0.589*b/2
	x9= 0.473*lpp
	y9=0.419*b/2
	x10= 0.488*lpp
	y10=0.274*b/2
	x11= 0.500*lpp
	y11=0.000*b/2
	
	#ship outline on plot:
	verts=[
		(X+ cos(Psi)*(x1)  - sin(Psi)*(-y1) ,   Y+ sin(Psi)*(x1)  + cos(Psi)*(-y1) ),
		(X+ cos(Psi)*(x2)  - sin(Psi)*(-y2) ,   Y+ sin(Psi)*(x2)  + cos(Psi)*(-y2) ),
		(X+ cos(Psi)*(x3)  - sin(Psi)*(-y3) ,   Y+ sin(Psi)*(x3)  + cos(Psi)*(-y3) ),
		(X+ cos(Psi)*(x4)  - sin(Psi)*(-y4) ,   Y+ sin(Psi)*(x4)  + cos(Psi)*(-y4) ),
		(X+ cos(Psi)*(x5)  - sin(Psi)*(-y5) ,   Y+ sin(Psi)*(x5)  + cos(Psi)*(-y5) ),
		(X+ cos(Psi)*(x6)  - sin(Psi)*(-y6) ,   Y+ sin(Psi)*(x6)  + cos(Psi)*(-y6) ),
		(X+ cos(Psi)*(x7)  - sin(Psi)*(-y7) ,   Y+ sin(Psi)*(x7)  + cos(Psi)*(-y7) ),
		(X+ cos(Psi)*(x8)  - sin(Psi)*(-y8) ,   Y+ sin(Psi)*(x8)  + cos(Psi)*(-y8) ),
		(X+ cos(Psi)*(x9)  - sin(Psi)*(-y9) ,   Y+ sin(Psi)*(x9)  + cos(Psi)*(-y9) ),
		(X+ cos(Psi)*(x10) - sin(Psi)*(-y10),   Y+ sin(Psi)*(x10) + cos(Psi)*(-y10)),
		(X+ cos(Psi)*(x11) - sin(Psi)*(-y11),   Y+ sin(Psi)*(x11) + cos(Psi)*(-y11)),
		(X+ cos(Psi)*(x10) - sin(Psi)*(y10) ,   Y+ sin(Psi)*(x10) + cos(Psi)*(y10) ),
		(X+ cos(Psi)*(x9)  - sin(Psi)*(y9)  ,   Y+ sin(Psi)*(x9)  + cos(Psi)*(y9)  ),
		(X+ cos(Psi)*(x8)  - sin(Psi)*(y8)  ,   Y+ sin(Psi)*(x8)  + cos(Psi)*(y8)  ),
		(X+ cos(Psi)*(x7)  - sin(Psi)*(y7)  ,   Y+ sin(Psi)*(x7)  + cos(Psi)*(y7)  ),
		(X+ cos(Psi)*(x6)  - sin(Psi)*(y6)  ,   Y+ sin(Psi)*(x6)  + cos(Psi)*(y6)  ),
		(X+ cos(Psi)*(x5)  - sin(Psi)*(y5)  ,   Y+ sin(Psi)*(x5)  + cos(Psi)*(y5)  ),
		(X+ cos(Psi)*(x4)  - sin(Psi)*(y4)  ,   Y+ sin(Psi)*(x4)  + cos(Psi)*(y4)  ),
		(X+ cos(Psi)*(x3)  - sin(Psi)*(y3)  ,   Y+ sin(Psi)*(x3)  + cos(Psi)*(y3)  ),
		(X+ cos(Psi)*(x2)  - sin(Psi)*(y2)  ,   Y+ sin(Psi)*(x2)  + cos(Psi)*(y2)  ),
		(X+ cos(Psi)*(x1)  - sin(Psi)*(y1)  ,   Y+ sin(Psi)*(x1)  + cos(Psi)*(y1)  ),
		(X+ cos(Psi)*(x1)  - sin(Psi)*(-y1) ,   Y+ sin(Psi)*(x1)  + cos(Psi)*(-y1) ),
	]

	codes = [
	Path.MOVETO,
	Path.LINETO,
	Path.LINETO,
	Path.LINETO,
	Path.LINETO,
	Path.LINETO,
	Path.LINETO,
	Path.LINETO,
	Path.LINETO,
	Path.LINETO,
	Path.LINETO,
	Path.LINETO,
	Path.LINETO,
	Path.LINETO,
	Path.LINETO,
	Path.LINETO,
	Path.LINETO,
	Path.LINETO,
	Path.LINETO,
	Path.LINETO,
	Path.LINETO,
	Path.LINETO,
	]
	path = Path(verts, codes)
	return path


def drawship(X,Y,Psi,lpp,b,every=False,ec='black',fc='none'):
#	X,Y,Psi: 	vector for all time steps
#	Lpp,B: 	main particulars
#	
#	draws a ship outline and returns a patch for plotting
#	plot like this:
#	
#		fig = plt.figure(figsize=[15,5])
#		ax = fig.add_subplot(111, aspect='equal')
#		for patch in drawship(x,y,psi/57.296,s.Lpp/s.Lpp,s.B/s.Lpp,False,'black'):
#			ax.add_patch(patch)

	#travelled ship lengths
	S=[0]	# distance travelled
	for i in range(len(X)):
		if i>0:
			S.append(S[i-1]+sqrt((X[i]-X[i-1])**2+(Y[i]-Y[i-1])**2))

	#define a patch for every ship outline
	shippatches=[]
	S1=0
	for i in range(len(S)):
		#draw a ship after each 0.6 ship lengths travelled
		if S[i]-S1>=0.6*lpp and not every:
			S1=S[i]
			path=placepatch(X[i],Y[i],Psi[i],lpp,b)
			#patch = patches.PathPatch(path, facecolor='orange', lw=1)
			shippatches.append(patches.PathPatch(path, facecolor=fc, lw=0.3, edgecolor=ec))
		#draw at every given point, if every==True
		elif every:
			path=placepatch(X[i],Y[i],Psi[i],lpp,b)
			shippatches.append(patches.PathPatch(path, facecolor=fc, lw=0.6, edgecolor=ec))
	return shippatches