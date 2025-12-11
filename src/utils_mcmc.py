import numpy as np
import pandas as pd

def gaussian_ll(
    y,
    mean,
    variance
    ):
    ll = -0.5*((y-mean)**2)/variance - 0.5*np.log(variance) - 0.5*np.log(2.*np.pi)
    return ll

def gaussian_ll_4(y,
                  mean,
                  variance,
                  thresh=3.0,
                  flag=True):
    term1 = 0.5*((y-mean)**2)/variance
    term2 = - 0.5*np.log(variance) - 0.5*np.log(2.*np.pi)
    ll = - term1 + term2
    ll[term1 * 2.0 > thresh**2] = -np.inf
    if flag: ll[np.isfinite(ll)] = 0.0
    return ll

def ensemble_log_likelihood_obs_error(
    candidateInput, 
    emulators, 
    exp_mean, 
    exp_vars
    )->np.ndarray:
    nMod = len(emulators)
    nP = candidateInput.shape[0]
    likelihood_eval = np.zeros((nMod,nP))
    inputNorm = candidateInput.reshape((1,-1))
    
    for i in range(nMod):
        exp_var = exp_vars[i]
        
        m, k = emulators[i].predict(inputNorm)
        k = k**2
           
        #########
        emulator_mean     = m
        total_variance = k + exp_var
        #########
        
        likelihood_manual=gaussian_ll(exp_mean[i],emulator_mean,total_variance)        
        likelihood_eval[i,:] = likelihood_manual
        
    return likelihood_eval

def log_likelihood(
    theta, 
    emulators,
    exp_mean,
    exp_vars
    )-> float:

	ll = np.sum((ensemble_log_likelihood_obs_error(theta, emulators, exp_mean,exp_vars)))
	return ll

def log_prior(
    theta, 
    boundsMaxMin
    )-> float:
    
    if (np.array(boundsMaxMin)[:,0]<theta).all() and (theta<np.array(boundsMaxMin)[:,1]).all():
        return 0.0
    return -np.inf

def log_prob(
    theta, 
    emulators, 
    exp_mean, 
    exp_vars, 
    boundsMaxMin
    )-> float:
    
    lp = log_prior(theta, boundsMaxMin)
    if not np.isfinite(lp):
        return -np.inf
    return lp + log_likelihood(theta, emulators, exp_mean, exp_vars)


def log_prob_2(theta, 
    emulators, 
    exp_mean, 
    exp_vars, 
    boundsMaxMin)-> float:
    
    lp = log_prior_2(theta, boundsMaxMin)
    out = np.full((theta.shape[0]), -np.inf)
    if len(theta.shape) > 1:
        out[np.isfinite(lp)] = ensemble_log_likelihood_obs_error_2(theta, emulators, exp_mean, exp_vars).sum(axis=1)[np.isfinite(lp)] # * boundsMaxMin.shape[0]
    else:
        if not np.isfinite(lp): return -np.inf
        return ensemble_log_likelihood_obs_error_2(theta, emulators, exp_mean, exp_vars).sum()    
    return out


def ensemble_log_likelihood_obs_error_2(
    theta, 
    emulators, 
    exp_mean, 
    exp_vars, 
    )->np.ndarray:
    
    nE = len(emulators)
    nP   = theta.shape[0]
    loglikelihood = np.zeros((nP,nE))   
    
    in_ = theta if len(theta.shape) > 1 else theta.reshape((1,-1))

    for i in range(nE):
        exp_var = exp_vars[i]
        
        m, k = emulators[i].predict(in_)
        
        emulator_mean  = m
        total_variance = k**2 + exp_var
        
        loglikelihood[:,i] =gaussian_ll(exp_mean[i],emulator_mean,total_variance)        
    return loglikelihood

def log_prior_2(
    theta, 
    boundsMaxMin
    )-> float:
    
    out = np.full((theta.shape[0],), fill_value=-np.inf, dtype=np.float64)
    out[(np.array(boundsMaxMin)[:,0].T<theta).all(axis=1) & ((theta<np.array(boundsMaxMin)[:,1].T).all(axis=1))] = 0.0
    return out


def log_prob_3(theta, 
    emulators, 
    exp_mean, 
    exp_vars, 
    boundsMaxMin,
    PVmax)-> float:
    
    lp = log_prior_2(theta, boundsMaxMin)
    out = np.full((theta.shape[0]), -np.inf)
    if len(theta.shape) > 1:
        out[np.isfinite(lp)] = ensemble_log_likelihood_obs_error_3(theta, emulators, exp_mean, exp_vars, PVmax).sum(axis=1)[np.isfinite(lp)] # * boundsMaxMin.shape[0]
    else:
        if not np.isfinite(lp): return -np.inf
        return ensemble_log_likelihood_obs_error_3(theta, emulators, exp_mean, exp_vars, PVmax).sum()    
    return out


def ensemble_log_likelihood_obs_error_3(
    theta, 
    emulators, 
    exp_mean, 
    exp_vars, 
    PVmax,
    )->np.ndarray:
    
    nE = len(emulators)
    nP   = theta.shape[0]
    loglikelihood = np.zeros((nP,nE))   
    PVi           = np.zeros((nP,nE))   
    
    in_ = theta if len(theta.shape) > 1 else theta.reshape((1,-1))

    for i in range(nE):
        exp_var = exp_vars[i]
        
        # raise Exception(theta.shape)
        m, k = emulators[i].predict(in_)
        
        emulator_mean  = m
        total_variance = k**2 + exp_var
        
        loglikelihood[:,i] =gaussian_ll(exp_mean[i],emulator_mean,total_variance)       
        PVi[:,i] = k**2 / exp_var
    PV = PVi.max(axis=1)
    loglikelihood[PV  > PVmax,:] = -np.inf
    return loglikelihood

def log_prob_4(theta, 
    emulators, 
    exp_mean, 
    exp_vars, 
    boundsMaxMin,
    flags,
    mat_=None,
    off_=None,
    )-> float:
    in_ = theta.copy() if len(theta.shape) > 1 else theta.copy().reshape((1,-1))
    if mat_ is not None and off_ is not None: in_ = in_ @ mat_ + off_
    lp = log_prior_2(in_, boundsMaxMin)
    out = np.full((in_.shape[0]), -np.inf)
    if len(in_.shape) > 1:
        out[np.isfinite(lp)] = ensemble_log_likelihood_obs_error_4(in_, emulators, exp_mean, exp_vars, flags).sum(axis=1)[np.isfinite(lp)]
    else:
        if not np.isfinite(lp): return -np.inf
        return ensemble_log_likelihood_obs_error_4(in_, emulators, exp_mean, exp_vars, flags).sum()    
    return out

def ensemble_log_likelihood_obs_error_4(
    theta, 
    emulators, 
    exp_mean, 
    exp_vars, 
    flags,
    )->np.ndarray:
    
    nE = len(emulators)
    nP   = theta.shape[0]
    loglikelihood = np.zeros((nP,nE))   
    
    in_ = theta if len(theta.shape) > 1 else theta.reshape((1,-1))

    for i in range(nE):
        exp_var = exp_vars[i]
        
        m, k = emulators[i].predict(in_)
        
        emulator_mean  = m
        total_variance = k**2 + exp_var
        
        loglikelihood[:,i] =gaussian_ll_4(exp_mean[i],emulator_mean,total_variance,flag=flags[i])       
    return loglikelihood