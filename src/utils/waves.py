import numpy as np
import re

#if you add a funtion, make sure to add name here:
valid_spectra_names   = ['jonswap']
valid_spreading_names = ['cos']

# np.trapz was renamed to np.trapezoid in numpy 2.0 (and np.trapz is deprecated there)
_trapezoid = getattr(np, 'trapezoid', None) or np.trapz


def iterable(arr):
    '''Returns an iterable'''
    
    try:
        iter(arr)
        return arr
    except:
        return (arr,)


def expand_and_repeat(mtx, shape=None, repeat=None,
                      exist_dims=None, expand_dims=None):
    '''Expands matrix and repeats matrix contents along new dimensions

    Provide ``shape`` and ``exist_dims`` or ``expand_dims``, or
    ``repeat`` and ``expand_dims``.

    Parameters
    ----------
    mtx : numpy.ndarray
      Input matrix
    shape : tuple, optional
      Target shape of output matrix
    repeat : tuple or int, optional
      Repititions along new dimensions
    exist_dims : tuple or int, optional
      Indices of dimensions in target shape that are present in input matrix
    expand_dims : tuple or int, optional
      Indices of dimensions in target shape that are not present in input matrix

    Returns
    -------
    numpy.ndarray
      Matrix with target shape

    Examples
    --------
    >>> expand_and_repeat([[1,2,3],[4,5,6]], shape=(2,3,4), exist_dims=(0,1))
    >>> expand_and_repeat([[1,2,3],[4,5,6]], shape=(2,3,4), expand_dims=(2,))
    >>> expand_and_repeat([[1,2,3],[4,5,6]], shape=(2,3,4), expand_dims=2)
    >>> expand_and_repeat([[1,2,3],[4,5,6]], repeat=(4,), expand_dims=(2,))
    >>> expand_and_repeat([[1,2,3],[4,5,6]], repeat=4, expand_dims=2)

    '''
    
    mtx = np.asarray(mtx)
    
    if shape is not None:
        shape = iterable(shape)
        
        if mtx.ndim > len(shape):
            raise ValueError('Nothing to expand. Number of matrix '
                             'dimensions (%d) is larger than the '
                             'dimensionality of the target shape '
                             '(%d).' % (mtx.ndim, len(shape)))
        
        if exist_dims is not None:
            exist_dims = iterable(exist_dims)

            if len(exist_dims) != len(set(exist_dims)):
                raise ValueError('Existing dimensions should be unique.')
            
            if mtx.ndim != len(exist_dims):
                raise ValueError('Number of matrix dimensions (%d) '
                                 'should match the number of existing '
                                 'dimensions (%d).' % (mtx.ndim, len(exist_dims)))

            expand_dims = [i
                           for i in range(len(shape))
                           if i not in exist_dims]
                             
        elif expand_dims is not None:
            expand_dims = iterable(expand_dims)
            
            if len(expand_dims) != len(set(expand_dims)):
                raise ValueError('Expanding dimensions should be unique.')
            
            if len(shape) - mtx.ndim != len(expand_dims):
                raise ValueError('Dimensionality of the target shape '
                                 'minus the number of matrix dimensions '
                                 '(%d) should match the number of expanding '
                                 'dimensions (%d).' % (len(shape) - mtx.ndim, len(expand_dims)))
            
            exist_dims = [i
                          for i in range(len(shape))
                          if i not in expand_dims]
            
        else:
            raise ValueError('Target shape undetermined. Provide '
                             '``exist_dims`` or ``expand_dims``.')

        repeat = [n
                  for i, n in enumerate(shape)
                  if i in expand_dims]

        for i1, i2 in enumerate(exist_dims):
            if shape[i2] != mtx.shape[i1]:
                raise ValueError('Current matrix dimension (%d = %d) '
                                 'should match target shape (%d = %d).' % (i1, mtx.shape[i1], i2, shape[i2]))

    elif repeat is not None and expand_dims is not None:
        repeat = iterable(repeat)
        expand_dims = iterable(expand_dims)

        if len(expand_dims) != len(set(expand_dims)):
            raise ValueError('Expanding dimensions should be unique.')

        if len(repeat) != len(expand_dims):
            raise ValueError('Number of repititions (%d) should '
                             'match the number of expanding '
                             'dimensions (%d).' % (len(repeat), len(expand_dims)))
            
    else:
        raise ValueError('Target shape undetermined. Provide '
                         '``shape`` and ``exist_dims`` or '
                         '``expand_dims``, or ``repeat`` and ``expand_dims``.')

    for i, n in zip(expand_dims, repeat):
        mtx = np.expand_dims(mtx, i).repeat(n, axis=i)

    return mtx



def trapz_and_repeat(mtx, x, axis=-1):

    if axis < 0:
        axis += len(mtx.shape)

    return expand_and_repeat(_trapezoid(mtx, x, axis=axis),
                             shape=mtx.shape, expand_dims=axis)


def jonswap(f, Hm0, Tp, gamma=3.3, sigma_low=.07, sigma_high=.09,
            g=9.81, method='yamaguchi', normalize=True):
    '''Generate JONSWAP spectrum

    Parameters
    ----------
    f : numpy.ndarray
        Array of frequencies
    Hm0 : float, numpy.ndarray
        Required zeroth order moment wave height
    Tp : float, numpy.ndarray
        Required peak wave period
    gamma : float
        JONSWAP peak-enhancement factor (default: 3.3)
    sigma_low : float
        Sigma value for frequencies <= ``1/Tp`` (default: 0.07)
    sigma_high : float
        Sigma value for frequencies > ``1/Tp`` (default: 0.09)
    g : float
        Gravitational constant (default: 9.81)
    method : str
        Method to compute alpha (default: yamaguchi)
    normalize : bool
        Normalize resulting spectrum to match ``Hm0``

    Returns
    -------
    E : numpy.ndarray
        Array of shape ``f, Hm0.shape`` with wave energy densities

    '''

    # C Stringari - 04/06/2018
    # check input data types to avoid the following error:
    # ValueError: Integers to negative integer powers are not allowed.

    # raise an warning if the frequency array starts with zero. if the
    # user gives an array with zeros, the output will be inf at that
    # frequency
    if 0.0 in f:
        logger.warn('Frequency array contains zeros.')

    # get the input dtypes and promote to float, if needed
    f = np.array(f)
    Hm0 = float(Hm0)
    Tp = float(Tp)

    # check shapes of Hm0 and Tp, raise an error if the don't match
    if isinstance(Hm0, np.ndarray):
        if isinstance(Tp, np.ndarray):
            if Hm0.shape != Tp.shape:
                raise ValueError("Dimensions of Hm0 and Tp should match.")

    # This is a very naive implementation to deal with array inputs,
    # but will work if Hm0 and Tp are vectors.
    if isinstance(Hm0, np.ndarray):
        f = f[:, np.newaxis].repeat(len(Hm0), axis=1)
        Hm0 = Hm0[np.newaxis, :].repeat(len(f), axis=0)
        Tp = Tp[np.newaxis, :].repeat(len(f), axis=0)

    # Pierson-Moskowitz
    if method.lower() == 'yamaguchi':
        alpha = 1. / (.06533 * gamma ** .8015 + .13467) / 16.
    elif method.lower() == 'goda':
        alpha = 1. / (.23 + .03 * gamma - .185 / (1.9 + gamma)) / 16.
    else:
        raise ValueError('Unknown method: %s' % method)

    E_pm = alpha * Hm0**2 * Tp**-4 * f**-5 * np.exp(-1.25 * (Tp * f)**-4)

    # JONSWAP
    sigma = np.ones(f.shape) * sigma_low
    sigma[f > 1./Tp] = sigma_high

    E_js = E_pm * gamma**np.exp(-0.5 * (Tp * f - 1)**2. / sigma**2.)

    if normalize:
        # axis=0 seems to work fine with all kinds of inputs
        E_js *= Hm0**2. / (16. * trapz_and_repeat(E_js, f, axis=0))

    return E_js


def spread_cossquared(theta, theta_peak=0., spreading_fun= 'cos', s=20,  units='deg',
                          normalize=True):
    
       
    '''Generate wave spreading

    Parameters
    ----------
    theta : numpy.ndarray
        Array of mean bin directions
    theta_peak : float
        Peak direction (default: 0)
    s : float
        Exponent in cosine law (default: 20)
    units : str
        Directional units (deg or rad, default: deg)
    normalize : bool
        Normalize resulting spectrum to unity

    Returns
    -------
    p_theta : numpy.ndarray
       Array of directional weights
    '''
    from math import gamma

    theta = np.asarray(theta, dtype=float)

    # convert units to radians
    if units.lower().startswith('deg'):
        theta = np.radians(theta)
        theta_peak = np.radians(theta_peak)
    elif units.lower().startswith('rad'):
        pass
    else:
        raise ValueError('Unknown units: %s')

    if spreading_fun == 'cos': 

        theta_rel   = theta-theta_peak
        theta_rel[theta_rel>np.pi]  -= 2*np.pi

        p_theta = np.empty_like(theta_rel)

        for xx in np.arange(0,len(theta_rel)):

            if (theta_rel[xx] >=-np.pi/2) and (theta_rel[xx] <= np.pi/2):
                p_theta[xx] = (2/np.pi)*np.cos(theta_rel[xx])**2
            else:
                p_theta[xx] = 0

    elif spreading_fun == 's': 

        # compute directional spreading
        # A1 = (2.**s) * (gamma(s / 2 + 1))**2. / (np.pi * gamma(s + 1))
        # p_theta = A1 * np.maximum(0., np.cos(theta - theta_peak))
        p_theta = np.maximum(0., np.cos(theta - theta_peak))**s

        # convert to original units
        if units.lower().startswith('deg'):
            theta = np.degrees(theta)
            theta_peak = np.degrees(theta_peak)
            p_theta = np.degrees(p_theta)

        # normalize directional spreading
        if normalize:
            p_theta /= trapz_and_repeat(p_theta, theta - theta_peak, axis=-1)
    else: 
        raise ValueError('Unknown spreading units  %s')

    return p_theta



def reading_added_resistance(filename_raw):
    '''
    read in RAO from Uthlande file

    ToDo
    [ ] set number of speeds and freqs as specified in file
    [ ] enhance file reading
    '''

    rx_dict = {
        'dataset': re.compile(r'# data set no (?P<dataset>.*)\n'),
        'head_fred': re.compile(r'# "wave frequency" (?P<head_fred>.*)\n')        
    }

    def _parse_line(line):
        """
        Do a regex search against all defined regexes and
        return the key and match result of the first matching regex

        """

        for key, rx in rx_dict.items():
            match = rx.search(line)
            if match:
                return key, match
        # if there are no matches
        return None, None


    data_raw = []
    nspeed=3  #ToDo: read from file
    nfreq=31  #ToDo: read from file
    with open(filename_raw, 'r') as fh:
        line = fh.readline()  

        while line:
            # at each line check for a match with a regex
            key, match = _parse_line(line)    
            
            if key == 'dataset':
                line = fh.readline()
                line = fh.readline()
                line = fh.readline()
                line = fh.readline()  
                for xx in np.arange(0,31,1):
                    lst = fh.readline().split()[1:4]
                    line = [float(i) for i in lst]
                    data_raw = np.append(data_raw,line)

            if key == 'head_fred':
                line     = fh.readline()             
                freq     = fh.readline().split()[1:]
                freq     = [float(i) for i in freq]
                line     = fh.readline()
                headings = fh.readline().split()[1:]
                headings = [float(i) for i in headings]
                line     = fh.readline()
                speeds   = fh.readline().split()[1:]
                speeds   = [float(i) for i in speeds]
                

            line = fh.readline()
            

    dataX = np.transpose(np.reshape(data_raw[0::3], (nspeed,-1,nfreq)) , (0, 2, 1))
    dataY = np.transpose(np.reshape(data_raw[1::3], (nspeed,-1,nfreq)) , (0, 2, 1))
    dataN = np.transpose(np.reshape(data_raw[2::3], (nspeed,-1,nfreq)) , (0, 2, 1))

    return dataX, dataY, dataN, speeds, freq, headings



def generating_spectrum(spectra_name,Hs_m,Tp_s,
                freqs, 
                spreading_name='',
                theta=np.arange(0,360,10),  #[deg]
                theta_peak=0.,
                normalize=True): #Note: Uthlande has no normalization!
    '''
    Generates a wave spectrum 

    name  : [-] spectrum type name
    Hs_m  : [m] significant wave height
    Tp_s  : [s] modal peak period
    freqs : [rad/s] frequencies for which the amplitude of the spectrum is generated
    spreading_name : [-]  name for spreading function, default: '' (no spreading is applied)
    theta : [array] array of angles, default 0-360 in steps of 10
    theta_peak

    Output is in Herz!
    '''

    #convert frequencies from rad/s to Hz
    freqs = np.array(freqs)/(2*np.pi)
        
    if spectra_name == 'jonswap':
        spectra_1Dir = jonswap(freqs, Hs_m, Tp_s, 
            gamma=1.0, 
            sigma_low=.07,
            sigma_high=.09,
            g=9.81,
            method='yamaguchi',
            normalize=normalize)


    if spreading_name == 'cos':
        spreading  = spread_cossquared(
            theta,
            theta_peak,
            spreading_fun=spreading_name,
            normalize=True)
        
        # reshape
        spreading     = np.reshape(spreading,   (1, len(spreading) )  )
        spectra_1Dir  = np.reshape(spectra_1Dir,(len(spectra_1Dir), 1))
        spreading_mtx = np.multiply(np.ones((len(freqs), 1)), spreading)
        spec_mtx      = np.multiply(spectra_1Dir, np.ones((1, len(theta))))
        #multiply entry by entry
        spectrum      = spec_mtx*spreading_mtx

    else: 
        spectrum = spectra_1Dir
   

    return spectrum/(2*np.pi)