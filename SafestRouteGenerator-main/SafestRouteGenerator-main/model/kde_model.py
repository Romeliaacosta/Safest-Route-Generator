# these are to run our Kernel Density model, which will give us the probability densities that we will use to
# complement our dataset
from sklearn.neighbors import KernelDensity
import os
import numpy as np
import pickle

dirname = os.path.abspath(os.path.join(os.path.dirname( __file__ ), '..', 'data'))
D_SCORES_PATH = os.path.join(dirname, 'density_scores.npy')
KDE_MODEL_PATH = os.path.join(dirname, 'kde_model.pkl')

# since our model is trained, and also we have the output that we will be using,
# this method will be destined to be used for easy retrieval of that output
def get_density_scores() -> np.ndarray:
    with open(D_SCORES_PATH, 'rb') as f:
        return np.exp(np.load(f))
    
# this other method is to retrieve the KDE model itself
def get_kde_model() -> KernelDensity:
    with open(KDE_MODEL_PATH, 'rb') as f:
        return pickle.load(f)