import pandas as pd
import numpy as np
import argparse
import os

path = '/home/user'
previous_path = f'{path}/Git/ModularCircEmulate/Study_04_GiessenData_KorakianitisMixedModel_08' 
main_path = f'{path}/Git/ModularCircEmulate/Study_04_GiessenData_KorakianitisMixedModel_08' 

from GPErks.perks.history_matching import Wave
from GPErks.utils.array import get_minmax
from GPErks.gp.data.dataset import Dataset
from GPErks.gp.experiment import load_experiment_from_config_file
from GPErks.train.emulator import GPEmulator
from GPErks.perks.inference import Inference

import torch
import emcee
import corner
import utils_mcmc
import matplotlib.pyplot as plt


def get_files_path(args, obj='Wave', ind=-1):
    
    step_path = os.path.join(previous_path, 'Step_HM_act_no_volume', args.patient_case, args.day, f'Orig_training_{args.N_samples}_{args.N_cycles_hm}', )
    wave_files_dir = f'{obj}/case_{args.N_samples_hm}_{args.N_cycles_hm}_{args.dt}_{args.memory}'
    
    waves = [file for file in os.listdir(step_path) if 'Wave_' in file and os.path.isdir(os.path.join(step_path, file))]
    if len(waves) == 0: raise Exception([file for file in os.listdir(step_path)])
        
    waves_df = pd.DataFrame({'files': waves})
    waves_df['no']= waves_df.apply(lambda row : int(row['files'].split('_')[1]), axis=1)
    waves_df.sort_values('no', inplace=True)
    wave_file = waves_df['files'].iloc[ind]
    wave_path = os.path.join(step_path, wave_file)
        
    wave_setup_path = os.path.join(wave_path, wave_files_dir)
    
    print(waves_df)
    print(waves_df['no'].iloc[-1], type(waves_df['no'].iloc[-1]))
    return wave_setup_path, waves_df['no'].iloc[-1]

def get_wave(args):
    wave_path, wave_ind = get_files_path(args, obj='Wave')
    
    wave = Wave()
    wave.load(os.path.join(wave_path, 'wave.json'))
    
    return wave, wave_ind

def get_emulators(args) -> tuple[dict[str,GPEmulator], dict[str,Dataset]]:
    em_path, _ = get_files_path(args, obj='Emulators')
    print(em_path)
    
    emulators_dir = [dir for dir in os.listdir(em_path) if 'snaps_' in dir]
    
    emulators_df = pd.DataFrame({'dirs': emulators_dir})
    emulators_df['id'] = emulators_df.apply(lambda row: "_".join(row['dirs'].split('_')[1:]), axis=1)
    
    ############################################
    ## new
    data_path = os.path.join(em_path, 'data')
    ############################################
    
    datasets  = dict()
    emulators = dict()
    for target in emulators_df['id'].values:
        print(target)
        #########################################
        X_train = pd.read_csv(os.path.join(data_path, f'X_train_{target}.csv'), index_col='Index')
        y_train = pd.read_csv(os.path.join(data_path, f'y_train_{target}.csv'), index_col='Index')
        X_test  = pd.read_csv(os.path.join(data_path, f'X_test_{target}.csv' ), index_col='Index')
        y_test  = pd.read_csv(os.path.join(data_path, f'y_test_{target}.csv' ), index_col='Index')
        dataset = Dataset(
            X_train = X_train.values,
            y_train = y_train[target].values,
            X_test  = X_test.values,
            y_test  = y_test[target].values,
            x_labels= X_train.columns.to_list(),
            y_label = target,
        )
        #########################################
        
        # load experiment...
        experiment_file = os.path.join(em_path, f'snaps_{target}', 'experiment.ini')
        experiment = load_experiment_from_config_file(experiment_file_path=experiment_file, dataset=dataset)
        
        # load best model...
        best_model_file = os.path.join(em_path, f'snaps_{target}', 'best_model.pth')
        device = "cpu"
        emul   = GPEmulator(experiment=experiment, device=device) 
        emul.load_state(best_model_file)
        
        emulators[target] = emul
        datasets[target]  = dataset
        
        inference = Inference(emul)
        inference.summary()
    
    print(emulators, '\n')
    return (emulators, datasets)

def run_mcmc_experiment(args, wave: Wave, datasets:Dataset, emulators:list[GPEmulator], wave_ind:int):
    boundsMaxMin = get_minmax(wave.NIMP)
    
    boundsCentre = boundsMaxMin.mean(axis=1)
    boundsRange  = boundsMaxMin.max(axis=1) - boundsMaxMin.min(axis=1)
    
    print(wave)
        
    ndim = len(boundsMaxMin)
    nwalkers = 2 * ndim 
    
    main_out_path = f'{main_path}/Step_MCMC_act_no_volume/{args.patient_case}/{args.day}/Orig_training_{args.N_samples}_{args.N_cycles_hm}/'
    os.system(f'mkdir -p {main_out_path}')
    
    
    samples_dir_path = os.path.join(main_out_path, f'Samples_wave_{wave_ind}')
    os.system(f'mkdir -p {samples_dir_path}')
    sec_out_path = os.path.join(main_out_path, f'data_{args.N_samples_hm}_{args.N_cycles_hm}_{args.memory}_mcmc_{args.N_samples_mcmc}.parquet.gzip')
    samples_path = f'{samples_dir_path}/samples_{args.N_samples_hm}_{args.N_cycles_hm}_{args.memory}_mcmc_{args.N_samples_mcmc}.h5'
    if (os.path.exists(samples_path) or os.path.exists(sec_out_path)) and (not args.skip_mcmc): raise Exception(f' File:\n {samples_path}\n already exists')
    if args.skip_mcmc: return samples_path
    
    backend = emcee.backends.HDFBackend(samples_path)
    if args.continue_mcmc:
        initial_state = backend.get_last_sample()
    else:
        backend.reset(nwalkers, ndim)
    
    exp_mean = pd.read_csv(
        f'{previous_path}/Step_HM_act_no_volume/{args.patient_case}/{args.day}/Orig_training_{args.N_samples}_{args.N_cycles_hm}/means.csv',
        index_col = 'Index'
    )
    
    exp_vars = pd.read_csv(
        f'{previous_path}/Step_HM_act_no_volume/{args.patient_case}/{args.day}/Orig_training_{args.N_samples}_{args.N_cycles_hm}/vars.csv',
        index_col = 'Index'
    )
    
    
    print('Bounds Min Max')
    print(pd.DataFrame(boundsMaxMin, index = datasets['sys'].x_labels, columns = ['min', 'max']))
    print('Centre')
    print(boundsCentre)
    
    # get walkers...
    X_walkers, _ = wave.get_nimps(nwalkers)
    print(get_minmax(X_walkers))
    
    # get emulators and data mean and variance...
    emulators_list = list(emulators.values())
    emulators_flags = [(key == 'pcwp') for key in emulators.keys()]
    # emulators_flags = [False for key in emulators.keys()]
    exp_mean = exp_mean.loc[list(emulators.keys())]
    exp_vars = exp_vars.loc[list(emulators.keys())]
    
    print(boundsRange)
    print(exp_mean)
    
    os.environ["OMP_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    
    print(' ')
    print('Run MCMC:')
    ##################################################
    sampler = emcee.EnsembleSampler(
        nwalkers, 
        ndim, 
        mcmc_functions_max.log_prob_4, 
        args=[
            emulators_list, 
            exp_mean.values, 
            exp_vars.values, 
            boundsMaxMin,
            emulators_flags,
            ], 
        backend=backend,
        moves=emcee.moves.StretchMove(a=1.5),
        vectorize=True
    )

    if args.continue_mcmc:
        sampler.run_mcmc(
        initial_state=initial_state, 
        nsteps=args.N_samples_mcmc, 
        progress=True
        )
    else:
        sampler.run_mcmc(
            initial_state=X_walkers, 
            nsteps=args.N_samples_mcmc, 
            progress=True
            )
    ##################################################
            
    print(f' MCMC finish: sampler min {sampler.acceptance_fraction.min():.3f}, mean {sampler.acceptance_fraction.mean():.3f}, max {sampler.acceptance_fraction.max():.3f} acceptance fraction')
    df_accepatance = pd.DataFrame(sampler.acceptance_fraction)
    df_accepatance.to_csv(f'{samples_dir_path}/acceptance_{args.N_samples_hm}_{args.N_cycles_hm}_{args.memory}_mcmc_{args.N_samples_mcmc}.csv')
    return samples_path


def plot_case(datasets, samples, fig_prefix:str='samples', wave_ind=-1):
    x_labels = datasets['esp'].x_labels
    ndim = len(x_labels)
    
    fig, axes = plt.subplots(ndim, figsize=(15, 10), sharex=True)
    for i in range(ndim):
        ax = axes[i]
        if len(samples.shape) == 3:
            ax.plot(samples[:, :, i], alpha=0.8)
        elif samples.shape[-1]  == ndim:
            ax.plot(samples[:,i], alpha=0.8)
        else:
            ax.plot(samples, alpha=0.8)
        ax.set_xlim(0, len(samples))
        ax.set_ylabel(x_labels[i],rotation=0)
        ax.yaxis.set_label_coords(-0.1, 0.5)

    axes[-1].set_xlabel("step number")
    
    fig.tight_layout()
    
    figures_path = f"{main_path}/Step_MCMC_act_no_volume/{args.patient_case}/{args.day}/Orig_training_{args.N_samples}_{args.N_cycles_hm}/Figures_wave_{wave_ind}"
    os.system(f'mkdir -p {figures_path}')
    plt.savefig(os.path.join(figures_path, f'{fig_prefix}_{args.N_samples_hm}_{args.N_cycles_hm}_{args.memory}_mcmc_{args.N_samples_mcmc}.png'), dpi=300)
    return

def plot_log_prob(datasets, samples, wave_ind):    
    fig, ax = plt.subplots(figsize=(15, 3))
    ax.plot(samples, alpha=0.8)
    ax.set_xlim(0, len(samples))
    ax.yaxis.set_label_coords(-0.1, 0.5)
    ax.set_xlabel("step number")
    
    fig.tight_layout()
    figures_path = f"{main_path}/Step_MCMC_act_no_volume/{args.patient_case}/{args.day}/Orig_training_{args.N_samples}_{args.N_cycles_hm}/Figures_wave_{wave_ind}"
    os.system(f'mkdir -p {figures_path}')
    plt.savefig(os.path.join(figures_path, f'log_prob_{args.N_samples_hm}_{args.N_cycles_hm}_{args.memory}_mcmc_{args.N_samples_mcmc}.png'), dpi=300)
    return

def plot_2(samples, xlabels, max_prob_values, wave_ind):
    print(samples.shape, samples.dtype)
    print(xlabels)
    fig = corner.corner(samples, labels=xlabels)
    corner.overplot_lines(fig, max_prob_values, lw=3, alpha=0.75)
    corner.overplot_points(fig, max_prob_values[None], marker="s", markersize=5, alpha=0.75)

    fig.tight_layout()
    figures_path = f"{main_path}/Step_MCMC_act_no_volume/{args.patient_case}/{args.day}/Orig_training_{args.N_samples}_{args.N_cycles_hm}/Figures_wave_{wave_ind}"
    plt.savefig(os.path.join(figures_path, f'posterior_{args.N_samples_hm}_{args.N_cycles_hm}_{args.memory}_mcmc_{args.N_samples_mcmc}.png'), dpi=300)
    return

def main(args):
    os.environ["OMP_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    
    wave : Wave
    
    wave, wave_ind = get_wave(args)
    emulators, datasets = get_emulators(args)
    
    
    mcmc_samples_path = run_mcmc_experiment(args, wave, datasets, emulators, wave_ind=wave_ind)
    reader = emcee.backends.HDFBackend(mcmc_samples_path)
    print(mcmc_samples_path)
    assert os.path.isfile(mcmc_samples_path), f'{mcmc_samples_path}\ndoes not exist.'
    
    print(reader)
    samples = reader.get_chain()
    print('Samples')
    print(samples.shape)
    plot_case(datasets, samples, 'samples', wave_ind)
    
    burnin= 20000
    thin  = 10
    flat_samples = reader.get_chain(discard=burnin, 
                                    thin=thin, 
                                    flat=True)
    print('Flat samples')
    print(flat_samples.shape)
    if flat_samples.shape[0] == 0: return
    plot_case(datasets, flat_samples, 'flat_samples', wave_ind)
    
    log_prob_samples = reader.get_log_prob(discard=burnin, flat=True,
                                           thin=thin
                                           )
    max_log_prob = np.max(log_prob_samples)
    print('prob: ', max_log_prob)
    print(log_prob_samples.shape)
    plot_log_prob(datasets, log_prob_samples, wave_ind)
    
    sorted_indices = np.argsort(log_prob_samples, axis=0)
    max_prob_idx = sorted_indices[-50:]
    max_prob_idx = max_prob_idx[::-1]
    max_log_prob_idx = np.where(log_prob_samples == max_log_prob)[0]

    max_prob_values = flat_samples[max_log_prob_idx][0]
    print('Plotting posterior distributions')
    plot_2(flat_samples, datasets['esp'].x_labels, max_prob_values, wave_ind)
    
    print('')
    print('Autocorrelation')
    try:
        tau = reader.get_autocorr_time()
    except Exception as e:
        print(e)
        tau = reader.get_autocorr_time(tol=0)
    print(tau)
    
    flat_samples_df = pd.DataFrame(flat_samples, columns=datasets['esp'].x_labels)
    flat_samples_df.index.name = 'Index'
    flat_samples_df.to_parquet(
        os.path.join("/".join(mcmc_samples_path.split('/')[:-1]), f'data_{args.N_samples_hm}_{args.N_cycles_hm}_{args.memory}_mcmc_{args.N_samples_mcmc}.parquet.gzip'), 
        compression='gzip'
        )
    
    log_prob_samples_series = pd.DataFrame(log_prob_samples)
    log_prob_samples_series.index.name = 'Index'
    log_prob_samples_series.to_parquet(
        os.path.join("/".join(mcmc_samples_path.split('/')[:-1]), f'log_prob_{args.N_samples_hm}_{args.N_cycles_hm}_{args.memory}_mcmc_{args.N_samples_mcmc}.parquet.gzip'), 
        compression='gzip'
        )
    os.system(f'rm {mcmc_samples_path}')
    return


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='N/A')
    parser.formatter_class = argparse.ArgumentDefaultsHelpFormatter
    
    parser.add_argument('--N_samples_hm',     
                        type=int, 
                        required=False, 
                        default=4,
                        help='Number of cases to run.')
    parser.add_argument('--N_samples',     
                        type=int, 
                        required=False, 
                        default=65536,)
    parser.add_argument('--N_cycles_hm',
                        type=int, 
                        required=False,
                        default=60, 
                        help='Number of cycles.')
    parser.add_argument('--N_samples_mcmc',
                        type=int,
                        required=False,
                        default=10)
    parser.add_argument('--memory',
                        type=int, 
                        required=False,
                        default=3, 
                        help='Number of components from the PCA model which are used.')
    parser.add_argument('--dt',
                        type=float,
                        required=False,
                        default=0.001,
                        help='Time step size.')
    parser.add_argument('--patient_case',
                        type=str,
                        required=True)
    parser.add_argument('--day',
                        type=str,
                        required=True)
    parser.add_argument('--skip_mcmc',
                        action='store_true')
    parser.add_argument('--N_components',
                        type=int,
                        required=True,
                        default=1,
                        help='Number of PCA components used in HM.')
    parser.add_argument('--continue_mcmc',
                        action='store_true')
    args = parser.parse_args()
    
    main(args)