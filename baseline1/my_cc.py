import numpy as np
def my_cc(a,b):
    a_mean=a.mean()
    b_mean=b.mean() 
    a_error=a-a_mean
    b_error=b-b_mean
    cc=(a_error*b_error).sum()/(np.sqrt((a_error**2).sum())*np.sqrt((b_error**2).sum()))
    return cc

