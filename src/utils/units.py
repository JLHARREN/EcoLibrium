import numpy as np


factors_from_unit_to_SI={
  'kn':0.514444,
  'm/s':1.0,
  'deg':np.pi/180,
  'rad':1.0,
  'kN':1000.0,
  'N':1.0,
  'm':1.0,
  'cm':0.01,
  'mm':0.001,
  'rpm':1/60,
}

def convertSI(value,unit):
    return value*factors_from_unit_to_SI[unit]

def convertUnit(value,from_unit,to_unit):
    return value*factors_from_unit_to_SI[from_unit]/factors_from_unit_to_SI[to_unit]
