'''
collection of useful transformations


'''
import numpy as np
from scipy.spatial.transform import Rotation as R

def rotate_vec(X,axis,angle, degree=True):
    '''
    rotate vector about given axis by angle
    returns rotated vector
    '''
    if degree: angle = np.radians(angle)
    r = R.from_rotvec(angle * np.array(axis))
    return np.dot(r.as_matrix(), X)


def angleRange180(angle, degree=True):
    '''
    ensure the angle range is within -180 to 180, or -pi to pi
    if degrees are used, degrees are returned
    '''
    if degree: 
        angle=np.radians(angle)
    # convert range:
    angle = np.arctan2(np.sin(angle), np.cos(angle))  
    if degree:
        return np.degrees(angle)
    else:
        return angle




def rotate_eulerzyx(Euler_angles, Vector, degrees=True):

    # rotate the vector in the sequence of 321 of Euler transformation
    # e.g.
    # r = R.from_euler('zyx', [90, 0, 0], degrees=True) # ortation about z axes 
    # v = [[1, 0, 0], 
    #     [1, 0, 0],
    #     [0, -1, 0],
    #     [1, 0, 0],
    #     [0, 0, 1],     
    #     [0, 0, 0]]           
    # print ('ventor in x' , v )
    # print('ventor after rotation by z-90 deg\n', r.apply(v))



    #if degrees:
    #    rot_euler      = R.from_euler('zyx', Euler_angles, degrees=True)
    #    rotated_vector = rot_euler.apply(Vector)
    #else:
    #    rot_euler      = R.from_euler('zyx', Euler_angles, degrees=False)
    #    rotated_vector = rot_euler.apply(Vector)

    return R.from_euler('zyx', Euler_angles, degrees=degrees).apply(Vector) 