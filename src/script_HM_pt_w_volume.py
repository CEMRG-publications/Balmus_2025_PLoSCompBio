from utils_hm import *

main_path = '/home/mb5613/Git/ModularCircEmulate/Study_04_GiessenData_KorakianitisMixedModel_08' 
global_targets = ['edp', 'eivc', 'sys', 'esp', 'dia', 't_max_p', 't_dia']
reduced_targets = copy.deepcopy(global_targets)
retrain_all = True
out_dir = 'Step_HM_pt_w_volume'

with open(os.path.join(main_path, 'Step_07_i', 'parameter_ranges_19.json')) as f:
    dict_parameters=json.load(f)

    
def main(args):
    seed = int(time.time())
    device = torch.device("cpu")
    torch.set_num_threads(8)
    
    case_sufix = f"{args.N_samples_hm}_{args.N_cycles_hm}_{args.dt}_{args.memory}"
    data_path1 = os.path.join(main_path, 'Rest_data_01', args.data_path0)
        
    params_set = ["tr", "rv.E_act", "svn.c", "pat.c", "td0", "pat.r", "rv.k_pas"]
        
    condense_dict_parameters(dict_parameters, params_set)
    print(' ')
    print('dict_parameters_condensed_range')
    print(dict_parameters_condensed_range)
    print(' ')
    print('dict_parameters_condensed_single')
    print(dict_parameters_condensed_single)
    
    print(' ')
    # global_targets.append('dia')
    df_target = utils.get_target_data(data_path1, global_targets, 'rest.csv')
    print(df_target)
    global_targets.append('EDV')
    
    # Added pcwp
    df_target.loc['mean', 'pcwp'] = 9.5
    df_target.loc['std' , 'pcwp'] = 1.83
    global_targets.append('pcwp')
            
    cols = [col for col in df_target.columns if col != 'iT']
    for col in ['edp', 'eivc', 'sys', 'esp', 'dia', 'm_rvp']:
        if col not in cols: continue
        if df_target.loc['std', col] < 1.0: df_target.loc['std', col] = 1.
    for col in ['t_max_p', 't_dia']:
        if df_target.loc['std', col] < 1e-2: df_target.loc['std', col] = 1e-2
        
    df_volumes = pd.read_csv(args.volumes_json)
    
    means = df_target[cols].loc['mean']
    vars  = df_target[cols].loc['std'] ** 2.0 
    #########################################
    means['EDV'] = df_volumes['mean'].iloc[0]
    vars['EDV']  = df_volumes['std'].iloc[0] ** 2.0
    #########################################
    means.index.name = 'Index'
    vars.index.name  = 'Index'
    T     = df_target['iT'].loc['mean']
    
    # means[['m_rvp', 'edp', 'eivc', 'sys', 'esp']] = (means[['m_rvp', 'edp', 'eivc', 'sys', 'esp']] + 4.0 
    #                                                  - df_target.loc['mean', 'dia'])
    # means.drop('dia', inplace=True)
    # vars.drop('dia', inplace=True)
    # global_targets.remove('dia')
        
    orig_training_dir = f'Orig_training_{args.N_samples}_{args.N_cycles}'
    os.system(f"mkdir -p {os.path.join(main_path, out_dir, args.data_path0, orig_training_dir)}")
    means.to_csv(os.path.join(main_path, out_dir, args.data_path0, orig_training_dir, 'means.csv'))
    vars.to_csv(os.path.join(main_path, out_dir,  args.data_path0, orig_training_dir, 'vars.csv'))
    
    dict_parameters_condensed_single['T'] = T
    
    print(f'\n\nMeans:\n{means}\n\n')
    print(f'Vars:\n{vars}\n\n')
    print(f'T:  {T}\n\n')
    
    if args.print_targets_only: 
        print('Done.')
        return

    for waveno in range(max(args.restart_wave, 0), args.N_waves): # number of iteration we are at (wave id if you want)
        flag = run_wave(args, os.path.join(main_path, out_dir), global_targets, waveno, orig_training_dir, means, vars, seed, case_sufix, map_=map_)
        if flag: break
    return
    
    
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='N/A')
    parser.formatter_class = argparse.ArgumentDefaultsHelpFormatter
    
    # parse the number of realization to study...
    parser.add_argument('--N_samples_hm',     
                        type=int, 
                        required=False, 
                        default=4,
                        help='Number of cases to run.')
    parser.add_argument('--N_samples',     
                        type=int, 
                        required=False, 
                        default=16384,
                        help='Number of cases to run.')
    parser.add_argument('--N_cycles_hm',
                        type=int, 
                        required=False,
                        default=30, 
                        help='Number of cycles.')
    parser.add_argument('--N_cycles',
                        type=int, 
                        required=False,
                        default=30, 
                        help='Number of cycles.')
    parser.add_argument('--N_cores',     
                        type=int, 
                        required=False, 
                        default=1,
                        help='Number of cases to run.')
    parser.add_argument('--dt',
                        type=float,
                        required=False,
                        default=0.001,
                        help='Time step size.')
    parser.add_argument('--N_waves',
                        type=int, 
                        required=False,
                        default=3, 
                        help='Number of waves used in HM analysis.')
    parser.add_argument('--memory',
                        type=int, 
                        required=False,
                        default=3, 
                        help='Number of previous waves used to train the current emulator.')
    parser.add_argument('--restart_wave',
                        type=int,
                        required=False,
                        default=-1,
                        help='Restart HM from given wave ID.')
    parser.add_argument('--volumes_json',
                        type=str,
                        required=True)
    parser.add_argument('--data_path0',
                        type=str,
                        required=True)
    parser.add_argument('--run_simulations',
                        action='store_true')
    parser.add_argument('--retrain_emulator',
                        action='store_true')
    parser.add_argument('--print_targets_only',
                        action='store_true')
    args = parser.parse_args()
    main(args)