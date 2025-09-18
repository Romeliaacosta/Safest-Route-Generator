import numpy as np

def accident_points(lat_points:np.ndarray, lon_points:np.ndarray) -> np.ndarray:
    '''
        Function that returns the given two 1D arrays as a column stack
        This will help in generating the accident points.
    '''
    return np.column_stack((lat_points, lon_points))

