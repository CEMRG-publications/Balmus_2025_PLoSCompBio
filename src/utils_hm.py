import pandas as pd
import numpy as np
import os
import joblib

from tqdm import tqdm

from GPErks.utils.sampling import Sampler

from GPErks.perks.history_matching import Wave
from GPErks.utils.array import get_minmax
from GPErks.perks.inference import Inference

## 
import torch 
###

import utils
import time

from giessen_data_analysis import analyseGiessen

dict_parameters_condensed_range = dict()
dict_parameters_condensed_single = dict()

def condense_dict_parameters(dict_param:dict, params_set:set, prev=""):
    for key, val in dict_param.items():
        if len(prev) > 0:
            new_key = prev.split('.')[-1] + '.' + key
        else:
            new_key = key
        if isinstance(val, dict):
            condense_dict_parameters(val, params_set, new_key)
        else:
            if len(val) > 1:
                value, r = val
                if new_key in params_set:
                    dict_parameters_condensed_range[new_key] = tuple(np.array(r) * value)
                else:
                    dict_parameters_condensed_single[new_key] = value
            else:
                dict_parameters_condensed_single[new_key] = val[0]
    return 


def run_simulation_set_hm(args,  waveno, main_path, global_targets, map_=None):
    if waveno == 0:
        seed = int(time.time())
        sampler = Sampler(design='lhs', dim=len(dict_parameters_condensed_range), seed=seed)
        lbounds = np.array([rval[0] for rval in dict_parameters_condensed_range.values()])
        ubounds = np.array([rval[1] for rval in dict_parameters_condensed_range.values()])
        
        samples = sampler.sample(n_samples=args.N_samples_hm, l_bounds=lbounds, u_bounds=ubounds)
        
    else:
        orig_training_dir = f'Orig_training_{args.N_samples}_{args.N_cycles}'
        samples = pd.read_parquet(os.path.join(main_path, args.data_path0, orig_training_dir, f'Wave_{waveno-1}', 'NIMP',  f'case_{args.N_samples_hm}_{args.N_cycles_hm}_{args.dt}_{args.memory}', 'X_simul.parquet'), engine='pyarrow').values

    samples_df   = pd.DataFrame(samples, columns=dict_parameters_condensed_range.keys())
    samples_df_2 = utils.add_fixed_parameters(samples_df, dict_parameters_condensed_single, map_=map_)
    samples_df_3 = utils.set_specific_delay_times(samples_df_2)
    
    results = generate_simulation_results(args, samples_df_3, global_targets=global_targets)
    print(results[0].head())
    print(f'Successful sims no: {len(results[0])}')

    utils.export_dataset_hm(args, 
                            main_path=main_path, 
                            data_out0=args.data_path0, 
                            Xdf=samples_df.loc[results[1].index], 
                            ydf=results, 
                            waveno=waveno)
    return 

def generate_simulation_results(args, df, global_targets):
    test = joblib.Parallel(n_jobs=args.N_cores, timeout=int(1e4))(joblib.delayed(utils.run_case)(row, args.N_cycles_hm, args.dt, None, filter_on=False, method='LSODA', atol=1e-6, rtol=1e-6) for _, row in tqdm(df.iterrows(), total=args.N_samples_hm))    
        
    results_post = pd.DataFrame(columns=global_targets)
    pcols = [str(i) for i in range(101)]
    results_pre  = pd.DataFrame(columns=pcols+['T', 'EF', 'CO', 'PCWP'])
    
    for i, case in enumerate(test):
        if not isinstance(case, pd.Series): continue
        signal = case[:101]
        signaln = np.tile(signal[:-1], 1)
        mask = np.full(signaln.shape, False)
        delayed = 100 - 15
        mask[[i for i in range(len(mask)) if i % 100 > delayed]] = True
        df0 = pd.DataFrame({'Pressure' : signaln.copy(),
                           'cPressure': signaln.copy()})
        ag = analyseGiessen(df=df0, t_resolution=case['T']/100.)
        
        ag.sigma_filter_pressure = 0.001
        ag.sigma_filter_dpdt     = 0.001
        ag.sigma_filter_d2pdt2   = 0.001
        
        ag.compute_derivatives()

        ag.compute_points_of_interest_2(height=0.0, height_d2pdt2=0.0, height_dpdt=0.0, sim_len=100, distance=100, mask=mask)
        ag._points_df['t_max_p'] = (ag._points_df['sys_ind'] % 100.) * ag._t_resolution
        ag._points_df['t_dia']   = (ag._points_df['dia_ind'] % 100.) * ag._t_resolution
        ag._points_df['m_rvp'] = np.mean(signal)
        ag._points_df['pcwp']  = case['PCWP']
        ag._points_df['EDV']   = case['EDV']
        ag._points_df['ESV']   = case['ESV']
        try:
            results_post.loc[i, global_targets] = ag.points_df[global_targets].loc[0]
            results_pre.loc[i,pcols] = signal
            results_pre.loc[i,['T', 'EF', 'CO', 'PCWP']] = case[['T', 'EF', 'CO', 'PCWP']]
            results_post.loc[i, 'eivc'] = case['dPAP_rvP']
        except:
            print('fail 2')
            print((df.loc[i]))
            raise Exception()
            continue
                
    return results_pre, results_post


def run_wave(args, main_path, global_targets, waveno, orig_training_dir, means, vars, seed, case_sufix, cutoff_id=3, map_=None):
    print(f'**** WAVE {waveno} ****')
    
    # Run simulations if asked to...
    if args.run_simulations or waveno > args.restart_wave : run_simulation_set_hm(args, waveno=waveno, main_path=main_path, global_targets=global_targets, map_=map_)    
        
    # Load dataset 
    Xdf, ydf  = utils.load_dataset_hm(args, 
                                        main_path=main_path, 
                                        data_out0=args.data_path0, 
                                        wave_no=waveno)
    xlabels = Xdf.columns
    
    # Load/define test point cloud
    minmax0 = np.array([lims for _, lims in dict_parameters_condensed_range.items()])
    if waveno == 0:
        sampler   = Sampler(design="lhs", dim=Xdf.values.shape[1], seed=seed)
        n_samples = 500000
        X_test = sampler.sample(
            n_samples,
            l_bounds=list(minmax0[:, 0]),
            u_bounds=list(minmax0[:, 1]),
        )
    else:
        X_test = pd.read_parquet(os.path.join(main_path, args.data_path0, orig_training_dir, f'Wave_{waveno-1}', 'NIMP', f'case_{case_sufix}', 'X_test.parquet'), engine='pyarrow').values
    
    #### New code ####
    minmax = get_minmax(X_test)
    range_sc = np.abs(minmax[:,1] -minmax[:,0]) * 0.1
    minmax[:,1] = minmax[:,1] + range_sc
    minmax[:,0] = np.where(minmax[:,0] - range_sc < minmax0[:,0], minmax0[:,0], minmax[:,0] - range_sc)
    ##################
    record = (args.memory+1) * args.N_samples_hm
    
    Xdf_array = [Xdf,]
    ydf_array = [ydf,]
    
    if waveno > 0:
        other_waves = range(1, args.memory+1)
        print(f'Other waves: {other_waves}')
        wavep = 1
        while args.memory > wavep or len(Xdf) < record:
            if waveno-wavep < 0: break
            XP, yP = utils.load_dataset_hm(args, 
                                            main_path=main_path, 
                                            data_out0=args.data_path0, 
                                            wave_no=waveno-wavep
                                            )
            # print(yP)
            Xdf = pd.concat([Xdf, XP], ignore_index=True)
            ydf = pd.concat([ydf, yP], ignore_index=True)
            
            Xdf_array.append(XP)
            ydf_array.append(yP)
            wavep += 1 
    
    ###
    emulators = []
    inferencers =[]
    device    = "cpu"
    emulator_dir = os.path.join(main_path, 
                                args.data_path0,
                                orig_training_dir,
                                f'Wave_{waveno}', 'Emulators', 
                                f'case_{args.N_samples_hm}_{args.N_cycles_hm}_{args.dt}_{args.memory}'
                                )
    if not os.path.isdir: os.makedirs(emulator_dir)
    emulator_kfold_stats_dir = os.path.join(emulator_dir, 'kfold_stats')
    os.system(f'mkdir -p {emulator_kfold_stats_dir}')
    os.system(f'rm {emulator_kfold_stats_dir}/*')
            
    
    targets = global_targets
    for feature in targets:
        # compute or load the emulator
        if args.restart_wave == waveno and not args.retrain_emulator:
            emulator = utils.load_emulator(Xdf, ydf, feature, emulator_dir, device)
            print(emulator)
        else:
            try:
                emulator, inference = utils.get_emulator_2(Xdf_array, ydf_array, feature, emulator_dir, device, retrain_all=True)
            except Exception as e:
                raise Exception(e)
        # add emulator
        emulators.append(emulator)
        inferencers.append(inference)
        
    print("**********************************")
    print("Emulator inference summary.......")
    for feature, emulator, inference in zip(targets, emulators, inferencers):
        if args.restart_wave == waveno and not args.retrain_emulator: continue
        print(f' - feature {feature}')
        inference.summary()
            

    if waveno < cutoff_id:
        cutoff = 5  # threshold value for the implausibility criterion
    else: 
        cutoff = 3.
    maxno = 1  # explained below

    w = Wave(
        emulator=emulators,
        Itrain=minmax,
        cutoff=cutoff,
        maxno=maxno,
        mean=means[targets].values,
        var=vars[targets].values,
    )  # instantiate the wave object

    figures_path = os.path.join(main_path, 
                                args.data_path0,
                                orig_training_dir,
                                f'Wave_{waveno}', 
                                'Figures', 
                                f'case_{case_sufix}'
                                )
    if not os.path.isdir(figures_path): os.makedirs(figures_path)
    w.find_regions(X_test)
    w.print_stats()  # show statistics about the two obtained spaces
    w.plot_wave(xlabels=xlabels, 
                display="impl", 
                filepath=f"{figures_path}/impl.png", 
                figsize=(28, 28)
                )  # plot the current wave of history matching (impl. measure plot)
    w.plot_wave(xlabels=xlabels, 
                display="var",  
                filepath=f"{figures_path}/var.png",  
                figsize=(28, 28)
                )  # we can also check the accuracy of the GPEs for the current wave

    # orig_training_dir = f'Orig_training_{args.N_samples}_{args.N_cycles}'
    wave_path = os.path.join(main_path, 
                                args.data_path0,
                                orig_training_dir,
                                f'Wave_{waveno}', 
                                'Wave', 
                                f'case_{case_sufix}'
                                )
    if not os.path.isdir(wave_path): os.makedirs(wave_path)
    w.save(os.path.join(wave_path, "wave.json"))
    
    w0 = w.copy()
    n_tests = 40000  # number of TEST points we want for the next wave
    n_simuls = args.N_samples_hm  # number of current NIMP points we want to simulate to augment training dataset for the next wave
    n_avail_nimps = len(w.nimp_idx)  # we currently have available only this number of NIMP points
    if n_tests + n_simuls > n_avail_nimps:  # if they are not enough
        n_total_points = n_tests + n_simuls
        # w.cutoff = 3.0
        if waveno == cutoff_id-1: 
            w_augment = Wave(
                emulator=emulators,
                Itrain=minmax,
                cutoff=3.0,
                maxno=maxno,
                mean=means[targets].values,
                var=vars[targets].values,
            )  # instantiate the wave object
            w_augment.find_regions(X_test)
            w_augment.augment_nimp(n_total_points)  # use 'cloud technique' to generate new NIMP points starting from existing ones
            print('Get NIMPs')
            X_simul, X_test = w_augment.get_nimps(n_simuls)
        else:
            w.augment_nimp(n_total_points)  # use 'cloud technique' to generate new NIMP points starting from existing ones
            print('Get NIMPs')
            X_simul, X_test = w.get_nimps(n_simuls)
    # Get the requested datasets
   
    X_simul_df = pd.DataFrame(X_simul)
    X_test_df  = pd.DataFrame(X_test)
    
    nimp_path = os.path.join(main_path, 
                                args.data_path0,
                                orig_training_dir,
                                f'Wave_{waveno}', 
                                'NIMP', 
                                f'case_{case_sufix}'
                                )
    if not os.path.isdir(nimp_path): os.makedirs(nimp_path)
    print('Export NIMPs')
    # np.savetxt(os.path.join(nimp_path, 'X_simul.txt'), X_simul, fmt="%.15e")
    # np.savetxt(os.path.join(nimp_path, 'X_test.txt'),  X_test, fmt="%.15e")
    X_simul_df.to_parquet(os.path.join(nimp_path, 'X_simul.parquet'), engine='pyarrow')
    X_test_df.to_parquet(os.path.join(nimp_path, 'X_test.parquet'),   engine='pyarrow')
    
    return (len(w0.NIMP) / (len(w0.NIMP) + len(w0.IMP)) > 0.90) and (waveno >= cutoff_id)
