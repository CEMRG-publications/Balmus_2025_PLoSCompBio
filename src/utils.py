import gpytorch.constraints
import pandas as pd
import pickle as pkl
import numpy  as np
import os
import torch 
import joblib

from sklearn.pipeline import Pipeline

from ModularCirc.Models.KorakianitisMixedModelPP import KorakianitisMixedModelPP
from ModularCirc.Models.KorakianitisMixedModel_parameters import KorakianitisMixedModel_parameters
from ModularCirc.Solver import Solver
from ModularCirc.Analysis.BaseAnalysis import BaseAnalysis

from sklearn.model_selection import train_test_split

from GPErks.utils.sampling import Sampler
from GPErks.constants import DEFAULT_RANDOM_SEED

from GPErks.gp.data.dataset import Dataset
from GPErks.gp.experiment import GPExperiment
from GPErks.gp.mean import LinearMean
from GPErks.train.emulator import GPEmulator
from GPErks.perks.history_matching import Wave
from GPErks.utils.array import get_minmax
from GPErks.perks.inference import Inference

from gpytorch.kernels import MaternKernel, ScaleKernel, RQKernel, PiecewisePolynomialKernel
from gpytorch.means import ConstantMean, ZeroMean
from gpytorch.likelihoods import GaussianLikelihood, StudentTLikelihood
from torchmetrics import MeanSquaredError, R2Score

from GPErks.utils.metrics import IndependentStandardError

from GPErks.perks.cross_validation import KFoldCrossValidation
from GPErks.train.early_stop import GLEarlyStoppingCriterion, NoEarlyStoppingCriterion
from GPErks.train.snapshot import EveryEpochSnapshottingCriterion, EveryNEpochsSnapshottingCriterion, NeverSaveSnapshottingCriterion
from GPErks.gp.experiment import load_experiment_from_config_file
from GPErks.log.logger import get_logger

import logging

import scipy.signal as signal
from scipy.ndimage import gaussian_filter

from giessen_data_analysis import analyseGiessen 

import gpytorch

WATCH_METRICS = [IndependentStandardError(), R2Score()]
CO_VAR = 0.68

def set_specific_delay_times(df):
    df_2 = df.copy(())
    df_2['ra.delay'] = df['delay'] * df['T']
    df_2['la.delay'] = df['delay'] * df['T']
    
    df_2.drop('delay', inplace= True, axis=1)

    df_2['ra.tpww'] = df['tpww'] * df['T']
    df_2['la.tpww'] = df['tpww'] * df['T']
    
    df_2.drop('tpww', inplace= True, axis=1)
    
    df_2['lv.tr'] = df['tr'] * df['T']
    df_2['rv.tr'] = df['tr'] * df['T']
    
    df_2['lv.td'] = (df['td0'] + df['tr']) * df['T']
    df_2['rv.td'] = (df['td0'] + df['tr']) * df['T']
    
    df_2.drop('tr', inplace= True, axis=1)
    df_2.drop('td0', inplace= True, axis=1)
    
    ctot = df['sas.c'] + df['sat.c'] + df['svn.c'] + df['pas.c'] + df['pat.c'] + df['pvn.c'] 
    vtot = df['sas.v'].copy()
    orig = vtot / ctot.copy()
    
    df_2['sas.v'] = orig * df['sas.c']
    df_2['sat.v'] = orig * df['sat.c']
    df_2['svn.v'] = orig * df['svn.c']
    
    df_2['pas.v'] = orig * df['pas.c']
    df_2['pat.v'] = orig * df['pat.c']
    df_2['pvn.v'] = orig * df['pvn.c']
        
    return df_2

def add_fixed_parameters(samples_df, dict_parameters_condensed_single, map_=None):
    samples_df_copy = samples_df.copy()
    for key, val in dict_parameters_condensed_single.items():
        samples_df_copy[key] = val
    if map_ is not None:
        for key in map_:
            samples_df_copy[map_[key]['target']] = samples_df_copy.apply(lambda row: map_[key]['func'](row[key]), axis=1)
            samples_df_copy.drop(key, axis=1, inplace=True)
    return samples_df_copy

import matplotlib.pyplot as plt


def signal_get_rv_pulse(signal, dt, num=100, raw_n=1):
    '''
    Function for resampling the pulse...
    '''
    
    new_signal = np.interp(
            np.linspace(0, raw_n, num+1),
            np.arange(raw_n),
            signal[-raw_n:]
            )
    new_signal_2 = new_signal.copy()
    T = raw_n * dt
    return T, new_signal_2

def filter_signal(sig):
    normal_ranges = pd.DataFrame(
        {
            'CO'   : [2., 12.],
            'dPAP' : [4., 67.],
            'mPAP' : [9., 87.],
            'sPAP' : [15., 140.],
            'dt'   : [0.004*100./99., 0.01*100./99.]
        },
        index=['min', 'max']
    )
    pulse = sig.values[:100]
    values = pd.Series()
    values['CO'] = sig['CO']
    values['dt'] = sig['dt']
    values['dPAP'] = pulse.min()
    values['mPAP'] = pulse.mean()
    values['sPAP'] = pulse.max()
        
    for col in normal_ranges.columns:
        flags = (values[col] >= normal_ranges[col].loc['min']) & (values[col] <= normal_ranges[col].loc['max'])
        if not flags:
            print(f'{col} - {normal_ranges[col].loc["min"]:.2f} - {normal_ranges[col].loc["max"]:.2f} - {values[col]:.2f} ')
            return False
    
    pulse_filt = gaussian_filter(
            pulse,
            sigma=1.,
            mode='wrap',)  
    peaks, _ = signal.find_peaks(pulse_filt)
    if len(peaks) > 1 :
        print('multiple peaks')
        return False
    return True

def run_case_pure(row, N_cycles_hm, dt, method='LSODA', rtol=1e-8, atol=1e-8, nresamp=100):
    '''
    Function a simulation...
    '''
    TEMPLATE_TIME_SETUP_DICT = {
        'name'       :  'TimeTest',
        'ncycles'    :  N_cycles_hm, # 20
        'tcycle'     :  1.0,
        'dt'         :  dt, 
        'export_min' :  1
    }
    
    # print(row.name)
    TEMPLATE_TIME_SETUP_DICT['tcycle'] = row['T']
    TEMPLATE_TIME_SETUP_DICT['dt'] *= row['T']
    parobj = KorakianitisMixedModel_parameters()
    for key, val in row.items():
        if key == 'T': continue
        obj, param = key.split('.')
        parobj.set(obj, **{param: val})
          
    model  = KorakianitisMixedModelPP(parobj=parobj, time_setup_dict=TEMPLATE_TIME_SETUP_DICT, suppress_printing=True)
    solver = Solver(model=model)
    solver.setup(
        suppress_output=True, 
        optimize_secondary_sv=False, 
        conv_cols=['p_pat', 'q_pat', 'p_rv', 'v_rv'], 
        step_tol=1e-2,
        method=method,
        atol=atol,
        rtol=rtol,
        )
    solver.solve()
    return TEMPLATE_TIME_SETUP_DICT, model, solver

def run_case(row, N_cycles_hm, dt, out_path=None, filter_on=True, filter_2_on=True, method='LSODA', rtol=1e-8, atol=1e-8, nresamp=100):
    # actually running the simulation
    TEMPLATE_TIME_SETUP_DICT, model, solver = run_case_pure(row=row, N_cycles_hm=N_cycles_hm, dt=dt, method=method, rtol=rtol, atol=atol, nresamp=nresamp)
    
    # first filter on
    if filter_2_on and not solver.converged:
        print(f'{row.name} not converged, {solver._Nconv}')
        return False
    
    # Start analysis proceess
    analysis = BaseAnalysis(model)
    analysis.compute_cardiac_output('lv')
    analysis.compute_ejection_fraction('rv')
    ind = (model.time_object.n_c - 1) * TEMPLATE_TIME_SETUP_DICT['export_min'] + 1
    ##################################################
    raw_signal_pat = model.components['pat'].P[-ind:]
    pat_T, resampled_pat_signal = signal_get_rv_pulse(raw_signal_pat, model.time_object.dt, raw_n=model.time_object.n_c, num=nresamp)
    ##################################################
    raw_signal_rv = model.components['rv'].P[-ind:]
    rv_T, resampled_rv_signal = signal_get_rv_pulse(raw_signal_rv, model.time_object.dt, raw_n=model.time_object.n_c, num=nresamp)
    ##################################################
    raw_signal_rv_volume = model.components['rv'].V[-ind:]
    EDV = raw_signal_rv_volume.max()
    ESV = raw_signal_rv_volume.min()
    ##################################################
    series_rs = pd.Series(resampled_pat_signal, index=[str(i) for i in range(nresamp+1)]) 
    series_rs['CO'] = analysis.CO / 1000.
    series_rs['dt'] = pat_T / 100
    series_rs.index.name = 'Index'
    ##################################################
    series_rv_rs = pd.Series(resampled_rv_signal, index=[str(i) for i in range(nresamp+1)]) 
    series_rv_rs['EF']   = analysis.EF
    series_rv_rs['T']    = rv_T
    series_rv_rs['CO']   = analysis.CO / 1000.
    series_rv_rs['PCWP'] = model.components['pvn'].P[-ind:].mean()
    series_rv_rs['EDV']  = EDV
    series_rv_rs['ESV']  = ESV
    ##################################################
    ind, _ = signal.find_peaks(-resampled_pat_signal)
    try:
        series_rv_rs['dPAP_rvP'] = resampled_rv_signal[ind[0]]
    except:
        series_rv_rs['dPAP_rvP'] = resampled_rv_signal[0]
    ##################################################
    series_rv_rs.index.name = 'Index'
    ##################################################
    
    if filter_on:
        if not filter_signal(series_rs): return False
    
    if out_path is not None: 
        if not os.path.isdir(os.path.join(out_path, 'pat')): os.system(f"mkdir -p {os.path.join(out_path, 'pat')}")
        series_rs.to_csv(os.path.join(out_path, 'pat', 'pat_' + str(row.name) + '.csv'))
        
        if not os.path.isdir(os.path.join(out_path, 'rv')): os.system(f"mkdir -p {os.path.join(out_path, 'rv')}")
        series_rv_rs.to_csv(os.path.join(out_path, 'rv', 'rv_' + str(row.name) + '.csv'))
        return True
    
    return series_rv_rs

def get_pap_stat(df):
    df_signal = df[[str(i) for i in range(100)]]
    df_mPAP = df_signal.mean(axis=1)
    df_sPAP = df_signal.max( axis=1)
    # df_dPAP = df_signal.min( axis=1)
    df_dPAP = df_signal['0']
    
    df_mPAP = iqr_filter(df_mPAP)
    df_sPAP = iqr_filter(df_sPAP)
    df_dPAP = iqr_filter(df_dPAP)
    
    mPAP = df_mPAP.mean()
    sPAP = df_sPAP.mean()
    dPAP = df_dPAP.mean()
    
    mPAP_var = df_mPAP.var()
    sPAP_var = df_sPAP.var()
    dPAP_var = df_dPAP.var()
    
    co = df['CO'].mean()
    T  = df['dt'].mean() * 100.
    
    return {
        'mPAP': mPAP, 'sPAP': sPAP, 'dPAP': dPAP, 
        'mPAP_var':mPAP_var, 'sPAP_var':sPAP_var, 'dPAP_var':dPAP_var,
        'CO': co, 'T': T
        } 

def iqr_filter(df):
    q1 = df.quantile(0.25)
    q3 = df.quantile(0.75)
    iqr = q3 - q1
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr
    if isinstance(df, pd.DataFrame):
        flag = ((df >= lower_bound) & (df <= upper_bound)).all(axis=1)
    else:
        flag = ((df >= lower_bound) & (df <= upper_bound))
    filtered_data = df.loc[flag]
    return filtered_data
    
def kernel_template(dataset):
    return ScaleKernel(MaternKernel(ard_num_dims=dataset.input_size, nu=2.5)) # nu=0.5 1.5 2.5
    
def mean_template(dataset):
    # return ZeroMean() # ZeroMean() LinearMean(degree=1, input_size=len(Xdf.columns))
    return LinearMean(degree=2, input_size=len(dataset.x_labels))

def get_emulator(Xdf, ydf, feature, emulator_dir, device):
    print(f'\n\n - training emulator for feature {feature}')
    
    Xdf2 = Xdf.copy()
    ydf2 = ydf.copy()
    ydf2 = ydf2[feature]
    
    for _ in range(5):
        log = get_logger()
        log.setLevel(logging.INFO)
    
        X_train, X_val, y_train, y_val = train_test_split(
            Xdf2,
            ydf2,
            test_size=0.5,
        )
        # print('X_train', X_train.shape)
        # print('X_val  ', X_val.shape)
        # print('y_train', y_train.shape)
        # print('y_val  ', y_val.shape)
    
        dataset = Dataset(X_train=X_train.values, y_train=y_train.values, X_test=X_val.values, y_test=y_val.values, x_labels=Xdf.columns.to_list(), y_label=feature,)
        likelihood = GaussianLikelihood()  # GaussianLikelihood StudentTLikelihood
        mean       = mean_template(dataset)
        covar      = kernel_template(dataset=dataset)
        metrics    = [MeanSquaredError(), R2Score(), IndependentStandardError()]
    

        experiment = GPExperiment(dataset, likelihood,mean, covar, n_restarts=6, metrics=metrics, seed=np.random.randint(0, 1000), learn_noise=True)
        
        device = "cuda" if torch.cuda.is_available() else "cpu"
        
        emulator = GPEmulator(experiment, device)
        try:
            emulator.train_auto(os.path.join(emulator_dir, f'snaps_{feature}'))
            inference = Inference(emulator)
            inference.summary() 
            inference_scores_dct = pd.Series(inference.scores_dct)
            inference_scores_dct.name='inference_scores_dct'
            inference_scores_dct.index.name='Index'
            
            data_path = os.path.join(emulator_dir, 'data')
            os.system(f'mkdir -p {data_path}')
            X_train.index.name= 'Index'
            X_train.to_csv(os.path.join(data_path, f'X_train_{feature}.csv'))
            y_train.index.name= 'Index'
            y_train.to_csv(os.path.join(data_path, f'y_train_{feature}.csv'))
            X_val.index.name= 'Index'
            X_val.to_csv(os.path.join(data_path, f'X_test_{feature}.csv'))
            y_val.index.name= 'Index'
            y_val.to_csv(os.path.join(data_path, f'y_test_{feature}.csv'))
            
            emulator.experiment.metrics = WATCH_METRICS
            
            experiment.save_to_config_file(
                os.path.join(emulator_dir, f'snaps_{feature}', 'experiment.ini')
            )
            inference_scores_dct.to_csv(
                os.path.join(emulator_dir, f'snaps_{feature}', 'inference_score.csv')
            )
            return emulator
        except Exception as E:
            print(E)
            continue
        
    print('Automatic failed')
    log = get_logger()
    log.setLevel(logging.INFO)
    dataset = Dataset(
        X_train=X_train.values,
        y_train=y_train.values,
        X_val=X_val.values,
        y_val=y_val.values,
        x_labels=Xdf.columns.to_list(),
        y_label=feature,
        )
    
    print(dataset.summary())
    print('Pass dataset creation.\n')
        
    likelihood = GaussianLikelihood()  # GaussianLikelihood StudentTLikelihood
    mean       = mean_template(dataset)
    covar      = kernel_template(dataset=dataset)
    metrics    = [
        MeanSquaredError(), 
        R2Score(),
        IndependentStandardError()
        ]
    
    experiment = GPExperiment(
        dataset,
        likelihood,
        mean,
        covar,
        n_restarts=3,
        metrics=metrics,
        seed=DEFAULT_RANDOM_SEED,
        learn_noise=True
    )
    
    optimizer = torch.optim.Adam(experiment.model.parameters(), lr=0.1)
    esc = GLEarlyStoppingCriterion(
        max_epochs=1000, alpha=0.001, patience=8
        )
    
    devices = [device,]
    kfcv = KFoldCrossValidation(experiment, devices, n_splits=5, max_workers=5)
    
    _, best_train_stats_dct = kfcv.train(
        optimizer,
        esc,
    )
    print('Finished KFold optimization!')
        
    print(best_train_stats_dct)
    print(' ')
    print(kfcv.best_test_scores_structured_dct)
    
    df_best_test_scores = pd.DataFrame(kfcv.best_test_scores_structured_dct)
    df_best_test_scores.index.name = 'Index'
    print(df_best_test_scores)
    
    os.system(f'mkdir -p {emulator_dir}')
    kfold_dir = os.path.join(emulator_dir, 'kfold_stats')
    for kfold, stats_train_obj in best_train_stats_dct.items():
        stats_train_obj.save_to_file(
            os.path.join(kfold_dir, f'kfold_train_stats_feature_{feature}_fold_{kfold}.json')
            )
    df_best_test_scores.to_csv(
        os.path.join(kfold_dir, f'best_test_scores_feature_{feature}.csv')
        )
    
    # check training stats at each split
    best_epochs = []
    for _, bts in best_train_stats_dct.items():
        best_epochs.append( bts.best_epoch )
    print(f'\nBest epochs: {best_epochs}')
        
    likelihood = GaussianLikelihood() # GaussianLikelihood StudentTLikelihood(deosn't work with ExactGP)
    mean       = mean_template(dataset) 
    covar      = kernel_template(dataset=dataset)
    metrics    = [
        MeanSquaredError(), 
        R2Score(),
        IndependentStandardError()
        ]
    
    del dataset
    X_train, X_test, y_train, y_test = train_test_split(
        Xdf2,
        ydf2,
        test_size=0.2,
    )
    dataset = Dataset(
        X_train.values,
        y_train.values,
        X_test=X_test.values,
        y_test=y_test.values,
        x_labels=Xdf.columns.to_list(),
        y_label=feature,
    )
    
    del experiment
    experiment = GPExperiment(
        dataset,
        likelihood,
        mean,
        covar,
        n_restarts=3,
        metrics=metrics,
    )
    
    snpc = EveryNEpochsSnapshottingCriterion(
            os.path.join(emulator_dir, f'snaps_{feature}', 'restart_{restart}'),
            "epoch_{epoch}.pth",
            n=10,
        )
    
    data_path = os.path.join(emulator_dir, 'data')
    os.system(f'mkdir -p {data_path}')
    X_train.index.name= 'Index'
    X_train.to_csv(os.path.join(data_path, f'X_train_{feature}.csv'))
    y_train.index.name= 'Index'
    y_train.to_csv(os.path.join(data_path, f'y_train_{feature}.csv'))
    X_test.index.name= 'Index'
    X_test.to_csv(os.path.join(data_path, f'X_test_{feature}.csv'))
    y_test.index.name= 'Index'
    y_test.to_csv(os.path.join(data_path, f'y_test_{feature}.csv'))
    
    device    = "cpu"
    emulator  = GPEmulator(experiment, device)
    del optimizer
    optimizer = torch.optim.Adam(experiment.model.parameters(), lr=0.1)
    
    max_epochs = int( np.mean(best_epochs) )  
    max_epochs = max_epochs if max_epochs > 20 else int(20)
    esc = NoEarlyStoppingCriterion(max_epochs)

    emulator.train(
        optimizer,
        early_stopping_criterion=esc,
        snapshotting_criterion=snpc
    )
    
    emulator.experiment.metrics = WATCH_METRICS
    
    experiment.save_to_config_file(
        os.path.join(emulator_dir, f'snaps_{feature}', 'experiment.ini')
    )
    
    return emulator

def get_emulator_predefined(X_train, X_val, y_train, y_val, feature, emulator_dir, device, hyperparameters):
    print(f'\n\n - training emulator for feature {feature}')
    
    log = get_logger()
    log.setLevel(logging.INFO)

    dataset = Dataset(X_train=X_train.values, y_train=y_train.values, X_test=X_val.values, y_test=y_val.values, x_labels=X_train.columns.to_list(), y_label=feature,)
    likelihood = GaussianLikelihood() 
    mean       = mean_template(dataset)
    covar      = kernel_template(dataset=dataset)
    metrics    = [MeanSquaredError(), R2Score(), IndependentStandardError()]

    experiment = GPExperiment(dataset, likelihood, mean, covar, n_restarts=6, metrics=metrics, seed=np.random.randint(0, 1000), learn_noise=True)
    device     = "cpu"
    
    emulator = GPEmulator(experiment, device)
    emulator.model.covar_module.base_kernel.initialize(lengthscale=torch.DoubleTensor(hyperparameters["lengthscale"]))
    emulator.model.covar_module.initialize(outputscale=hyperparameters["outputscale"])
    emulator.model.likelihood.initialize(noise=hyperparameters['noise'])
    
    data_path = os.path.join(emulator_dir, 'data')
    os.system(f'mkdir -p {data_path}')
    X_train.index.name= 'Index'
    X_train.to_csv(os.path.join(data_path, f'X_train_{feature}.csv'))
    y_train.index.name= 'Index'
    y_train.to_csv(os.path.join(data_path, f'y_train_{feature}.csv'))
    X_val.index.name  = 'Index'
    X_val.to_csv(os.path.join(data_path, f'X_test_{feature}.csv'))
    y_val.index.name  = 'Index'
    y_val.to_csv(os.path.join(data_path, f'y_test_{feature}.csv'))
    
    snap_path = os.path.join(emulator_dir, f'snaps_{feature}')
    os.system(f'mkdir -p {snap_path}')
    experiment.save_to_config_file(os.path.join(snap_path, 'experiment.ini'))
    
    emulator.experiment.metrics = WATCH_METRICS       
    inference = Inference(emulator)
    inference.summary()
    
    inference_scores_dct = pd.Series(inference.scores_dct)
    inference_scores_dct.name='inference_scores_dct'
    inference_scores_dct.index.name='Index'
    inference_scores_dct.to_csv(os.path.join(emulator_dir, f'snaps_{feature}', 'inference_score.csv'))
        
    return emulator

def wave_train_test_split(Xdf_array, ydf_array, test_size):
    for i, Xdf, ydf in zip(list(range(len(Xdf_array))), Xdf_array, ydf_array):
        Xdfi = Xdf.copy()
        ydfi = ydf.copy()
        if i == 0: 
            X_train, X_val, y_train, y_val = train_test_split(Xdfi, ydfi, test_size=test_size)
        else:
            X_train_i, X_val_i, y_train_i, y_val_i = train_test_split(Xdfi, ydfi, test_size=test_size)
            X_train = pd.concat([X_train, X_train_i], axis=0, ignore_index=True)
            y_train = pd.concat([y_train, y_train_i], axis=0, ignore_index=True)
            X_val   = pd.concat([X_val,   X_val_i],   axis=0, ignore_index=True)
            y_val   = pd.concat([y_val,   y_val_i],   axis=0, ignore_index=True)
    return X_train, X_val, y_train, y_val

def get_emulator_2(Xdf_array, ydf_array, feature, emulator_dir, device, test_size=0.5, retrain_all=False):
    print(f'\n\n - training emulator for feature {feature}')
    
    llim = 1e-6
    for iter in range(10):
        log = get_logger()
        log.setLevel(logging.INFO)
    
        X_train, X_val, y_train, y_val = wave_train_test_split(Xdf_array, ydf_array, test_size)
        y_train, y_val = y_train[feature], y_val[feature]
        # print('X_train', X_train.shape, 'X_val', X_val.shape, 'y_train', y_train.shape, 'y_val', y_val.shape)
        # print(f'Train\n{X_train.head()}')
        # print(f'Test \n{X_val.head()}')
        
        # print(f'Train\n{y_train.head()}')
        # print(f'Test \n{y_val.head()}')
        
        dataset = Dataset(X_train=X_train.values, y_train=y_train.values, X_test=X_val.values, y_test=y_val.values, x_labels=Xdf_array[0].columns.to_list(), y_label=feature,)
        if iter >= 5: llim = llim * 10.
        likelihood = GaussianLikelihood(
            noise_constraint=gpytorch.constraints.GreaterThan(llim)
            )  # GaussianLikelihood StudentTLikelihood
        mean       = mean_template(dataset)
        covar      = kernel_template(dataset=dataset)
        metrics    = [MeanSquaredError(), R2Score(), IndependentStandardError()]
    

        experiment = GPExperiment(dataset, likelihood,mean, covar, n_restarts=6, metrics=metrics, seed=np.random.randint(0, 1000), learn_noise=True)
        
        device = "cuda" if torch.cuda.is_available() else "cpu"
        
        emulator = GPEmulator(experiment, device)
        try:
            emulator.train_auto(os.path.join(emulator_dir, f'snaps_{feature}'))
            inference = Inference(emulator)
            inference.summary() 
            inference_scores_dct = pd.Series(inference.scores_dct)
            inference_scores_dct.name='inference_scores_dct'
            inference_scores_dct.index.name='Index'
            
            data_path = os.path.join(emulator_dir, 'data')
            os.system(f'mkdir -p {data_path}')
            X_train.index.name= 'Index'
            X_train.to_csv(os.path.join(data_path, f'X_train_{feature}.csv'))
            y_train.index.name= 'Index'
            y_train.to_csv(os.path.join(data_path, f'y_train_{feature}.csv'))
            X_val.index.name= 'Index'
            X_val.to_csv(os.path.join(data_path, f'X_test_{feature}.csv'))
            y_val.index.name= 'Index'
            y_val.to_csv(os.path.join(data_path, f'y_test_{feature}.csv'))
            
            emulator.experiment.metrics = WATCH_METRICS
            
            experiment.save_to_config_file(
                os.path.join(emulator_dir, f'snaps_{feature}', 'experiment.ini')
            )
            inference_scores_dct.to_csv(
                os.path.join(emulator_dir, f'snaps_{feature}', 'inference_score.csv')
            )
            if not retrain_all : return emulator, inference
            X_train = pd.concat(Xdf_array, axis=0, ignore_index=True)
            y_train = pd.concat(ydf_array, axis=0, ignore_index=True)
            dataset_all = Dataset(X_train=X_train.values, y_train=y_train[feature].values, x_labels=X_train.columns.to_list(), y_label=feature)
            experiment_all = load_experiment_from_config_file(experiment_file_path=os.path.join(emulator_dir, f'snaps_{feature}', 'experiment.ini'), dataset=dataset_all)
            best_model_file = os.path.join(emulator_dir, f'snaps_{feature}', 'best_model.pth')
            emulator_all = GPEmulator(experiment=experiment_all, device=device) 
            emulator_all.load_state(best_model_file)
            
            return emulator_all, inference
        except Exception as E:
            print(f'Failed for feature {feature}')
            print(E)
            print(' ')
            continue
    raise Exception(f"An emulator couldn't be fitted for feature {feature}.")

def get_emulator_plain(Xdf_array, ydf_array, feature, emulator_dir, device, test_size=0.5):
    log = get_logger()
    log.setLevel(logging.INFO)

    X_train, X_val, y_train, y_val = wave_train_test_split(Xdf_array, ydf_array, test_size)
    y_train, y_val = y_train[feature], y_val[feature]
    
    y_train = pd.Series(np.random.normal(0.0, 1e-4, y_train.size), index = y_train.index)
    y_val   = pd.Series(np.random.normal(0.0, 1e-4, y_val.size),   index = y_val.index)
    # print('X_train', X_train.shape, 'X_val', X_val.shape, 'y_train', y_train.shape, 'y_val', y_val.shape)
    # print(f'Train\n{X_train.head()}')
    # print(f'Test \n{X_val.head()}')
    
    # print(f'Train\n{y_train.head()}')
    # print(f'Test \n{y_val.head()}')
        
    dataset = Dataset(X_train=X_train.values, y_train=y_train.values, X_test=X_val.values, y_test=y_val.values, x_labels=Xdf_array[0].columns.to_list(), y_label=feature,)

    likelihood = GaussianLikelihood()  # GaussianLikelihood StudentTLikelihood
    mean       = mean_template(dataset)
    covar      = kernel_template(dataset=dataset)
    metrics    = [MeanSquaredError(), R2Score(), IndependentStandardError()]

    experiment = GPExperiment(dataset, likelihood,mean, covar, n_restarts=6, metrics=metrics, seed=np.random.randint(0, 1000), learn_noise=True)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    emulator = GPEmulator(experiment, device)
    
    max_epochs = int(10)  
    esc = NoEarlyStoppingCriterion(max_epochs)

    emulator.train_auto(os.path.join(emulator_dir, f'snaps_{feature}'))
    # emulator.train(optimizer, early_stopping_criterion=esc)
    # emulator.experiment.metrics = WATCH_METRICS
    inference = Inference(emulator)
    inference.summary() 
    inference_scores_dct = pd.Series(inference.scores_dct)
    inference_scores_dct.name='inference_scores_dct'
    inference_scores_dct.index.name='Index'
    
    data_path = os.path.join(emulator_dir, 'data')
    os.system(f'mkdir -p {data_path}')
    X_train.index.name= 'Index'
    X_train.to_csv(os.path.join(data_path, f'X_train_{feature}.csv'))
    y_train.index.name= 'Index'
    y_train.to_csv(os.path.join(data_path, f'y_train_{feature}.csv'))
    X_val.index.name= 'Index'
    X_val.to_csv(os.path.join(data_path, f'X_test_{feature}.csv'))
    y_val.index.name= 'Index'
    y_val.to_csv(os.path.join(data_path, f'y_test_{feature}.csv'))
    
    emulator.experiment.metrics = WATCH_METRICS
    
    experiment.save_to_config_file(
        os.path.join(emulator_dir, f'snaps_{feature}', 'experiment.ini')
    )
    inference_scores_dct.to_csv(
        os.path.join(emulator_dir, f'snaps_{feature}', 'inference_score.csv')
    )
    return emulator
        
def get_emulator_3(Xdf_array, ydf_array, feature, emulator_dir, device, test_size=0.5):
    # log = get_logger()
    # log.setLevel(logging.INFO)
    
    X_train, X_val, y_train, y_val = wave_train_test_split(Xdf_array, ydf_array, test_size)
    y_train, y_val = y_train[feature], y_val[feature]
    dataset = Dataset(X_train=X_train.values, y_train=y_train.values, X_val=X_val.values, y_val=y_val.values, x_labels=Xdf_array[0].columns.to_list(), y_label=feature)
    
    print(dataset.summary())
    print('Pass dataset creation.\n')
        
    likelihood = GaussianLikelihood()  # GaussianLikelihood StudentTLikelihood
    mean       = mean_template(dataset)
    covar      = kernel_template(dataset=dataset)
    metrics    = [MeanSquaredError(), R2Score(), IndependentStandardError()]
    
    experiment = GPExperiment(dataset, likelihood, mean, covar, n_restarts=3, metrics=metrics, seed=DEFAULT_RANDOM_SEED, learn_noise=True)
    
    optimizer = torch.optim.Adam(experiment.model.parameters(), lr=0.1)
    esc       = GLEarlyStoppingCriterion(max_epochs=100, alpha=0.001, patience=8)
    devices   = [device,]
    kfcv      = KFoldCrossValidation(experiment, devices, n_splits=5, max_workers=5)
    
    print('Start KFold optimization')
    _, best_train_stats_dct = kfcv.train(optimizer, esc,)
    print('Finished KFold optimization!')
        
    print(best_train_stats_dct)
    print(' ')
    print(kfcv.best_test_scores_structured_dct)
    
    df_best_test_scores = pd.DataFrame(kfcv.best_test_scores_structured_dct)
    df_best_test_scores.index.name = 'Index'
    print(df_best_test_scores)
    
    os.system(f'mkdir -p {emulator_dir}')
    kfold_dir = os.path.join(emulator_dir, 'kfold_stats')
    for kfold, stats_train_obj in best_train_stats_dct.items():
        stats_train_obj.save_to_file(os.path.join(kfold_dir, f'kfold_train_stats_feature_{feature}_fold_{kfold}.json'))
    df_best_test_scores.to_csv(os.path.join(kfold_dir, f'best_test_scores_feature_{feature}.csv'))
    
    # check training stats at each split
    best_epochs = []
    for _, bts in best_train_stats_dct.items():
        best_epochs.append( bts.best_epoch )
    print(f'\nBest epochs: {best_epochs}')
        
    likelihood = GaussianLikelihood() # GaussianLikelihood StudentTLikelihood(deosn't work with ExactGP)
    mean       = mean_template(dataset) 
    covar      = kernel_template(dataset=dataset)
    metrics    = [MeanSquaredError(), R2Score(), IndependentStandardError()]
    
    del dataset
    X_train, X_test, y_train, y_test = wave_train_test_split(Xdf_array, ydf_array, test_size)
    y_train, y_test = y_train[feature], y_test[feature]
    dataset = Dataset(X_train.values, y_train.values, X_test=X_test.values, y_test=y_test.values, x_labels=Xdf_array[0].columns.to_list(), y_label=feature)
    
    del experiment
    experiment = GPExperiment(dataset, likelihood, mean, covar, n_restarts=3, metrics=metrics)
    snpc       = EveryNEpochsSnapshottingCriterion(os.path.join(emulator_dir, f'snaps_{feature}', 'restart_{restart}'), "epoch_{epoch}.pth", n=10,)
    
    data_path = os.path.join(emulator_dir, 'data')
    os.system(f'mkdir -p {data_path}')
    X_train.index.name= 'Index'
    X_train.to_csv(os.path.join(data_path, f'X_train_{feature}.csv'))
    y_train.index.name= 'Index'
    y_train.to_csv(os.path.join(data_path, f'y_train_{feature}.csv'))
    X_test.index.name= 'Index'
    X_test.to_csv(os.path.join(data_path, f'X_test_{feature}.csv'))
    y_test.index.name= 'Index'
    y_test.to_csv(os.path.join(data_path, f'y_test_{feature}.csv'))
    
    device    = "cpu"
    emulator  = GPEmulator(experiment, device)
    del optimizer
    optimizer = torch.optim.Adam(experiment.model.parameters(), lr=0.1)
    
    max_epochs = int( np.mean(best_epochs) )  
    max_epochs = max_epochs if max_epochs > 20 else int(20)
    esc = NoEarlyStoppingCriterion(max_epochs)

    emulator.train(optimizer, early_stopping_criterion=esc, snapshotting_criterion=snpc)
    emulator.experiment.metrics = WATCH_METRICS
    experiment.save_to_config_file(os.path.join(emulator_dir, f'snaps_{feature}', 'experiment.ini'))
    
    return emulator
    
    
def load_emulator(Xdf, ydf, feature, emulator_dir, device):
    data_path = os.path.join(emulator_dir, 'data')
    X_train = pd.read_csv(os.path.join(data_path, f'X_train_{feature}.csv'), index_col='Index')
    y_train = pd.read_csv(os.path.join(data_path, f'y_train_{feature}.csv'), index_col='Index')
    X_test = pd.read_csv(os.path.join(data_path, f'X_test_{feature}.csv'), index_col='Index')
    y_test = pd.read_csv(os.path.join(data_path, f'y_test_{feature}.csv'), index_col='Index')

    dataset = Dataset(X_train=X_train.values, y_train =y_train[feature].values, X_test=X_test.values, y_test=y_test[feature].values, x_labels= Xdf.columns.to_list(),y_label = feature,)
    
    experiment_file = os.path.join(emulator_dir, f'snaps_{feature}', 'experiment.ini')
    experiment = load_experiment_from_config_file(experiment_file_path=experiment_file, dataset=dataset)
    
    # load best model...
    best_model_file = os.path.join(emulator_dir, f'snaps_{feature}', 'best_model.pth')
    device   = "cpu"
    emulator = GPEmulator(experiment=experiment, device=device) 
    emulator.load_state(best_model_file)
    return emulator
    
def get_target_data(data_path, target_cols = ['dia', 'sys', 'esp', 'm_rvp'], file_name='stats_desc_filt.csv'):
    df_stats = pd.read_csv(os.path.join(data_path, file_name), index_col='Index')
    
    stat_cols = target_cols
    df = pd.DataFrame()
    df[stat_cols] = df_stats[stat_cols]
    df['iT']      = df_stats['iT'] 
    
    df_out = pd.DataFrame(columns=df.columns)
    df_out.loc['mean'] = df.loc['mean']
    df_out.loc['std']  = df.loc['std']
    return df_out


def load_dataset_hm(args, main_path, data_out0, wave_no):
    case_sufix = (f"{args.N_samples_hm}_{args.N_cycles_hm}_{args.dt}_{args.memory}_{args.N_components}" if hasattr(args, 'N_components') else
                  f"{args.N_samples_hm}_{args.N_cycles_hm}_{args.dt}_{args.memory}")
    orig_training_dir = f'Orig_training_{args.N_samples}_{args.N_cycles}'
    data_dir = os.path.join(main_path, 
                            data_out0,
                            orig_training_dir,
                            f'Wave_{wave_no}', 
                            'Simulations',
                            f'case_{case_sufix}',)
    
    Xdf = pd.read_parquet(os.path.join(data_dir, 'X.parquet'), engine='pyarrow')
    ydf = pd.read_parquet(os.path.join(data_dir, 'y.parquet'), engine='pyarrow')
    return (Xdf, ydf)


def export_dataset_hm(args, main_path, data_out0, Xdf, ydf, waveno):
    case_sufix = (f"{args.N_samples_hm}_{args.N_cycles_hm}_{args.dt}_{args.memory}_{args.N_components}" if hasattr(args, 'N_components') else
                  f"{args.N_samples_hm}_{args.N_cycles_hm}_{args.dt}_{args.memory}")
    orig_training_dir = f'Orig_training_{args.N_samples}_{args.N_cycles}'
    local_path = os.path.join(main_path, 
                              data_out0,
                              orig_training_dir,
                              f'Wave_{waveno}', 
                              'Simulations', 
                              f'case_{case_sufix}')
    if not os.path.isdir(local_path): os.makedirs(local_path)
    
    Xdf.index.name = 'Index'
    Xdf.to_parquet(os.path.join(local_path, 'X.parquet'), engine='pyarrow')
    
    ydf_pre, ydf_post = ydf
    
    ydf_pre.index.name = 'Index'
    ydf_pre.to_parquet(os.path.join(local_path, 'y_pre.parquet'), engine='pyarrow')
    
    ydf_post.index.name = 'Index'
    ydf_post.to_parquet(os.path.join(local_path, 'y.parquet'), engine='pyarrow')
    return

    