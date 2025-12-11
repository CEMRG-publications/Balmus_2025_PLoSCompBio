import matplotlib.axes
import pandas as pd
import numpy as np
import argparse
import os
import copy
import json
import joblib
import utils
import matplotlib.pyplot as plt
import matplotlib

from datetime import datetime
from tqdm import tqdm
from giessen_data_analysis import analyseGiessen
from ModularCirc.Analysis.BaseAnalysis import BaseAnalysis

main_path = '/home/user/Git/ModularCircEmulate/Study_04_GiessenData_KorakianitisMixedModel_08'

with open(os.path.join(main_path, 'Step_07_i', 'parameter_ranges_19.json')) as f:
    dict_parameters=json.load(f)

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


def get_interior_dirs(source, ftypy=None, excl=None):
    dirs = os.listdir(source)
    if ftypy is not None : dirs = [dir_ for dir_ in dirs if ftypy in dir_]
    if excl is not None  : dirs = [dir_ for dir_ in dirs if excl not in dir_]
    dirs = sorted(dirs)
    return dirs

def get_datetime_from_case(case):
    _, date, time = case.split('_')
    day = datetime.strptime(date + ' ' + time, '%Y-%m-%d %H-%M-%S') 
    return day

def get_day0(day):
    day0 = day.replace(hour=0, minute=0, second=0)
    if get_day_frac(day, day0) > 0.9: day0 = day.replace(day=day.day+1, hour=0, minute=0, second=0)
    return day0

def get_day_frac(day, day0):
    dayf = (day - day0).total_seconds() / 3600. / 24.
    return dayf

def get_pat_files(args, input_path, pat):
    dir_path = os.path.join(input_path, f'{pat}')
    days = get_interior_dirs(dir_path, excl='Figures')
    days = [day for day in days if '.csv' not in day]
    
    day0, day1f = None, None
    dict_path = dict()
    for day in days:         
        day_path = os.path.join(dir_path, f'{day}')
        cases = get_interior_dirs(day_path)
        
        for case in cases:
            case_path = os.path.join(day_path, f'{case}', f'Orig_training_{args.N_samples}_{args.N_cycles}')
            try:
                samples_dir = get_interior_dirs(case_path, ftypy='Samples_wave_')[0]
            except:
                continue
            samples_path = os.path.join(case_path, samples_dir)
            try: 
                data_file = get_interior_dirs(samples_path, 'data_')[0]
            except:
                continue
            data_path = os.path.join(samples_path, data_file)
            
            day = get_datetime_from_case(case)
            if day0 is None: day0 = get_day0(day)
            
            dayf = get_day_frac(day, day0)
            if day1f is not None: 
                if dayf - day1f < 0.2: continue
            
            dict_path[dayf] = (day, data_path)
            day1f = dayf
            
    return dict_path


def run_simulation(args, row):
    TEMPLATE_TIME_SETUP_DICT, model, _ = utils.run_case_pure(row=row, N_cycles_hm=args.N_cycles, dt=args.dt, method='LSODA', atol=1e-6, rtol=1e-6)
    aobj = BaseAnalysis(model)
    work = aobj.compute_chamber_work('rv')
    CO   = aobj.compute_cardiac_output('rv') / 1000.
    
    ind = (model.time_object.n_c - 1) * TEMPLATE_TIME_SETUP_DICT['export_min'] + 1
    rpat_p = model.components['rv'].P_i[-ind:]
    t, pat_p = utils.signal_get_rv_pulse(rpat_p.values, dt=model.time_object.dt, raw_n=model.time_object.n_c)
    df0 = pd.DataFrame({'Pressure' : pat_p[:-1].copy(),
                           'cPressure': pat_p[:-1].copy()})
    
    ag = analyseGiessen(df=df0, t_resolution=t/100)
    ag.sigma_filter_pressure = 0.001
    ag.sigma_filter_dpdt     = 0.001
    ag.sigma_filter_d2pdt2   = 0.001
    ag.compute_derivatives()
    ag.compute_points_of_interest_2(height=0.0, height_d2pdt2=0.0, height_dpdt=0.0, sim_len=100, distance=100,)
    esp = ag._points_df.loc[0, 'esp']
    sys = ag._points_df.loc[0, 'sys']
    dia = ag._points_df.loc[0, 'dia']
    eivc = ag._points_df.loc[0, 'eivc']
    # p_max = ag._points_df.loc[0, 'P_max']
    
    rpat_v = model.components['rv'].V[-ind:]
    EDV = rpat_v.max()
    ESV = rpat_v.min()
    EF  = (EDV - ESV) / EDV 
    
    lv_v = model.components['lv'].V[-ind:]
    lv_EDV = lv_v.max()
    lv_ESV = lv_v.min() 
    
    lv_p = model.components['lv'].P[-ind:]
    lv_p_min = lv_p.min()
    lv_p_max = lv_p.max()
    
    sat_p = model.components['sat'].P_i[-ind:]
    sat_p_min = sat_p.min()
    sat_p_max = sat_p.max()
    
    pat_p = model.components['pat'].P[-ind:]
    pat_p_mpap = pat_p.mean()
    
    pvn_p = model.components['pvn'].P[-ind:]
    pvn_p_mean = pvn_p.mean()
    
    TPR = pat_p_mpap / CO 
    PVR = (pat_p_mpap - pvn_p_mean) / CO 
    
    func = model.components['rv']._P_o.i_func
    # p_max= func(row['rv.tr']*t, EDV)
    p_max= func(row['rv.tr'], EDV)
        
    EES_EA = (p_max/esp) - 1.        
    EES = (p_max - esp) / (EDV - ESV)
    EA  = esp / (EDV - ESV)
    
    out =  pd.Series({'work' : work, 'esp': esp, 'sys': sys, 'dia': dia, 'edv': EDV, 'esv': ESV, 'ef': EF, 'Ees/Ea':EES_EA, 
                      'Ees':EES, 'Ea':EA, 'CO' : CO, 'lv_EDV' : lv_EDV, 'lv_ESV' : lv_ESV,
                      'lv_p_min' : lv_p_min, 'lv_p_max' : lv_p_max,
                      'sat_p_min' : sat_p_min, 'sat_p_max' : sat_p_max,
                      'eivc' : eivc, 'pat_p_mpap' : pat_p_mpap,
                      'TPR' : TPR, 'PVR' : PVR})
    return out

def gen_sims_results(args, item, iT):
    dict_parameters_condensed_single['T'] = iT
    samples = pd.read_parquet(item)
    samples_2 = utils.add_fixed_parameters(samples, dict_parameters_condensed_single)
    samples_3 = utils.set_specific_delay_times(samples_2)
    print(samples_3.shape)
    print(samples_3.head())
    samples_3 = samples_3.sample(args.N_samples_mcmc)
    
    sims = joblib.Parallel(n_jobs=args.N_cores, timeout=int(1e4))(joblib.delayed(run_simulation)(args, row) for _, row in tqdm(samples_3.iterrows(), total=args.N_samples_mcmc))  
    df   = pd.DataFrame(sims)
    df.index.name = 'Index'
    df_describe = df.describe([0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95]).T
    print(df_describe)
    # raise Exception()
    return df

def get_iT(args, input_path0, pat, day):
    d_, h_ = str(day).split(' ')
    h_ = '-'.join(h_.split(':'))
    
    case_id = '_'.join([d_, h_])
    pat_path = os.path.join(input_path0, pat)
    day_path = os.path.join(pat_path, d_)
    cases = sorted(os.listdir(day_path))
    for case in cases:
        if case_id in case: break
    final_path = os.path.join(day_path, case, 'rest.csv')
    df = pd.read_csv(final_path, index_col='Index')
    iT = df.loc['mean', 'iT']
    return iT


def plot_forward_simulations(args, out, data):
    plt.close()
    fig, ax = plt.subplots(nrows=4, ncols=2, figsize=(15, 10))
    ax:list[matplotlib.axes.Axes]
    ax = ax.reshape((-1,))
    ax_dict = {
        'Work' :   ax[0],
        'EDV' :    ax[1],
        'ESV' :    ax[2],
        'EF' :     ax[3],
        'Ees/Ea' : ax[4],
        'Ees'    : ax[5],
        'Ea'     : ax[6],
        'CO'     : ax[7]
    }
    
    for key,df in data.items():
        name = key
        ax_dict[name].fill_between(df.index, df['min'],  df['max'], alpha=0.4, label='min-max')
        ax_dict[name].fill_between(df.index, df['5%'],   df['95%'], alpha=0.4, label='5-95%')
        ax_dict[name].fill_between(df.index, df['25%'],  df['75%'], alpha=0.4, label='25-75%')
        ax_dict[name].plot(df.index, df['mean'], '-o', label='mean')
        ax_dict[name].set_title(name, fontsize=15)
        ax_dict[name].set_xlabel('Day', fontsize=15)
        ax_dict[name].tick_params(axis='both', labelsize=15)
        
        for spine in ax_dict[name].spines.values():
            spine.set_linewidth(2.0)
            
        ax_dict[name].grid('both')
        ax_dict[name].set_xlim([0, df.index.to_list()[-1]])
    
    ax_dict[name].legend()
    # fig.delaxes(ax[-1])
    fig.tight_layout()
    fig.savefig(os.path.join(out, f'data_{args.N_samples_mcmc}.png'))
    plt.close()
    return

def main(args):
    patients = [
        'III.1',
        'III.2',
        'III.3',
        'III.4',
        'III.5',
        'III.6',
        'III.7',
        'III.8',
        'III.9',
        'III.10',
        'III.11',
        'IV.1',
        'IV.2',
        'IV.3',
        'IV.4',
        ]
    
    params_set = ['svn.c', 'rv.E_act', 'rv.k_pas', 'pat.r', 'pat.c', 'td0', 'tr']
    condense_dict_parameters(dict_parameters, params_set)
    dict_parameters_condensed_single['T'] = 1.
    
    end_file_name = f'data_{args.N_samples_hm}_{args.N_cycles}_{args.memory}_mcmc_{args.N_mcmc}.parquet.gzip' 
    print(end_file_name)
    
    input_path  = os.path.join(main_path, 'Step_MCMC_rest_w_volume')
    output_path = input_path.replace('Step_MCMC_rest_w_volume', 'Step_F_rest_w_volume') 
    input_path0 = input_path.replace('Step_MCMC_rest_w_volume', 'Rest_data_01') 
    
    for pat in patients:
        print(f'Patient {pat}')
        dict_path = get_pat_files(args, input_path, pat)
        print(dict_path)
        
        os.system(f'mkdir -p {output_path}/{pat}/Outputs_{args.N_samples_mcmc}')
        
        dict_out = dict()  
        dict_out   
        for key, (day, item) in dict_path.items():
            print(f'Day: {key:.2f} -> {day}')
            
            d_, h_ = str(day).split(' ')
            h_ = "-".join(h_.split(':'))
            day0 = '_'.join([d_, h_])
            
            iT = get_iT(args, input_path0, pat, day)
            
            if not args.plot_only:
                df= gen_sims_results(args, item, iT)
                df.to_csv(f'{output_path}/{pat}/Outputs_{args.N_samples_mcmc}/{day0}.csv')
            else:
                df = pd.read_csv(f'{output_path}/{pat}/Outputs_{args.N_samples_mcmc}/{day0}.csv')
            
            # df['CO'] /= 1000
            dict_out[key] = df.describe([0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95]).T
        
        df_work = pd.DataFrame({key: item.loc['work'] for key, item in dict_out.items()}).T
        df_work.index.name = 'Day'
        df_work.name =  'Work' 
        
        df_edv = pd.DataFrame({key: item.loc['edv'] for key, item in dict_out.items()}).T
        df_edv.index.name = 'Day'
        
        df_esv = pd.DataFrame({key: item.loc['esv'] for key, item in dict_out.items()}).T
        df_esv.index.name = 'Day'
        
        df_ef = pd.DataFrame({key: item.loc['ef'] for key, item in dict_out.items()}).T
        df_ef.index.name = 'Day'
        
        df_ees_ea = pd.DataFrame({key: item.loc['Ees/Ea'] for key, item in dict_out.items()}).T
        df_ees_ea.index.name = 'Day'
        
        df_ees = pd.DataFrame({key: item.loc['Ees'] for key, item in dict_out.items()}).T
        df_ees.index.name = 'Day'
        
        df_ea = pd.DataFrame({key: item.loc['Ea'] for key, item in dict_out.items()}).T
        df_ea.index.name = 'Day'
        
        df_co = pd.DataFrame({key: item.loc['CO'] for key, item in dict_out.items()}).T
        df_co.index.name = 'Day'
        
        
        # out_path_pat = os.path.join(output_path, pat, f'Figures_{args.N_samples_mcmc}')
        # os.system(f'mkdir -p {out_path_pat}')
        
        # if len(df_work) == 0: continue
        # if args.plot_only:
        #     plot_forward_simulations(args, out_path_pat, 
        #                              {'Work':df_work, 'EDV':df_edv, 'ESV':df_esv, 'EF': df_ef, 'Ees/Ea':df_ees_ea,
        #                               'Ees':df_ees, 'Ea':df_ea, 'CO': df_co}
        #                              )
            # print(df_work)
    return


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='N/A')
    parser.formatter_class = argparse.ArgumentDefaultsHelpFormatter
    parser.add_argument('--N_samples',     
                        type=int, 
                        required=False, 
                        default=16384,)
    parser.add_argument('--N_samples_hm',     
                        type=int, 
                        required=False, 
                        default=256,)
    parser.add_argument('--N_samples_mcmc',     
                        type=int, 
                        required=False, 
                        default=256,)
    parser.add_argument('--N_mcmc',     
                        type=int, 
                        required=False, 
                        default=60000,)
    parser.add_argument('--N_cycles',
                        type=int, 
                        required=False,
                        default=30, 
                        help='Number of cycles.')
    parser.add_argument('--N_cores',
                        type=int, 
                        required=False,
                        default=64, 
                        help='Number of cores.')
    parser.add_argument('--dt',
                        type=float,
                        required=False,
                        default=0.001,
                        help='Time step size.')
    parser.add_argument('--memory',
                        type=int, 
                        required=False,
                        default=4)
    parser.add_argument('--plot_only',
                        action='store_true')
    args = parser.parse_args()
    main(args)