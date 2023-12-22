# python scripts/run_ren_simulation.py 2602 cell7VC long_small_syns 3600 .42 .08 .05 .5 0
import sys
sys.path.append('src/')
import numpy
from ren_simulation import RenSimulation
import argparse

parser = argparse.ArgumentParser(description='Groundtruth connectivity pipeline')
parser.add_argument('chip', type=int, help='Chip ID')
parser.add_argument('experiment', type=str, help='Name of experiment')
parser.add_argument('sim_name', type=str, help='Name of simulation')
parser.add_argument('sim_length', type=int, help='Length of simulation [s]')
parser.add_argument('mu_noise', type=float, help='Noise mean [mV]', default=6.5)
parser.add_argument('std_noise', type=float, help='Noise std [mV/sqrt(s)]', default=3.2)
parser.add_argument('p_con', type=float, help='Connection probability', default=.05)
parser.add_argument('ei_ratio', type=float, help='E/I ratio', default=.5)
parser.add_argument('min_syn', type=float, help='Min synaptic cond', default=.05)
args = parser.parse_args()
T = args.sim_length
experiment_name = args.experiment
sim_name = args.sim_name
mu_noise = args.mu_noise
std_noise = args.std_noise
chip_id = args.chip
p_con = args.p_con
ei_ratio = args.ei_ratio
min_syn=args.min_syn
name = '%s_%d_%s' %(sim_name, chip_id, experiment_name)
simulation = RenSimulation(p_con=p_con, EI_ratio=ei_ratio, min_syn=min_syn)
input_data = numpy.load('data/synthetic_data/ren_input_%d_%s_input.npz' %(chip_id, experiment_name))
times_X, ids_X, pos_X = input_data['times_X'], input_data['ids_X'], input_data['pos_X']
ids_X = ids_X[times_X < T]
times_X = times_X[times_X < T]
ec_dict = simulation.run_simulation(T, times_X, ids_X, pos_X, name=name, mu_noise=mu_noise, std_noise=std_noise, only_ec=True)
save_path = ''
name = '%s_%d_%s_long_%d_%d_ei%d_msyn%d' %(sim_name, chip_id, experiment_name, int(mu_noise * 1000), int(std_noise * 100), int(ei_ratio*10), int(min_syn*10))
numpy.savez('%sec_data_%s.npz' %(save_path, name), **ec_dict)