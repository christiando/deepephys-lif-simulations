import numpy
import brian2 as b2


class BrunelWangSimulation:
    
    def __init__(self, N: int=300, EI_ratio: float=.5, p_con: float=.01, p_con_X: float=.01):
        self.N = N
        self.EI_ratio = EI_ratio
        self.set_parameters()
        self.p_con = p_con
        self.p_con_X = p_con_X
    
    def set_parameters(self):
        
        # simulation parameters
        self.dt = .05 * b2.ms
        
        # population parameters
        self.N_VC = 10

        
        ### Neuron model
        # voltage
        self.V_L = -70. * b2.mV
        self.V_clamp = -55. * b2.mV3570
        self.V_thr = -50. * b2.mV
        self.V_reset = -55. * b2.mV
        self.V_E = 0. * b2.mV
        self.V_I = -70. * b2.mV
        # membrane capacitance
        self.C_m_E = 0.5 * b2.nF
        self.C_m_I = 0.5 * b2.nF#0.2 * nF

        # membrane leak
        self.g_m_E = 25. * b2.nS
        self.g_m_I = 25. * b2.nS#20. * nS

        # refractory period
        self.tau_rp_E = 2. * b2.ms
        self.tau_rp_I = 2. * b2.ms
        
        # AMPA (excitatory)
        self.g_AMPA_ext_E = 2.08 * b2.nS
        self.g_AMPA_rec_E = 0.104 * b2.nS
        self.g_AMPA_ext_I = 1.62 * b2.nS
        self.g_AMPA_rec_I = 0.081 * b2.nS
        self.tau_AMPA = 2. * b2.ms

        # NMDA (excitatory)
        self.g_NMDA_E = 0.327 * b2.nS 
        self.g_NMDA_I = 0.258 * b2.nS
        self.tau_NMDA_rise = 2. * b2.ms
        self.tau_NMDA_decay = 100. * b2.ms
        self.alpha = 0.5 / b2.ms
        self.Mg2 = 1.

        # GABAergic (inhibitory)
        self.g_GABA_E = 1.25 * b2.nS 
        self.g_GABA_I = 0.973 * b2.nS
        self.tau1_GABA = 1. * b2.ms
        self.tau2_GABA = 10. * b2.ms
        
    
    
    def run_simulation(self, T, times_X, ids_X, pos_X, save_path: str='data/synthetic_data/', name: str='xyz', mu_noise: float=-.48, std_noise: float=1., 
                       only_ec=False, ic_rec='VC'):
        EI_ratio = .5
        set_ids_X = numpy.unique(ids_X)
        # Divide into exc. and inh. input
        N_X = len(set_ids_X)

        # Make spike times for exc. population brian conform
        ids_brian_X = []
        times_brian_X = []
        for iunit, unit_id in enumerate(set_ids_X):
            times_unit = times_X[ids_X==unit_id]
            # deletes ISIs that are too short
            invalid_times = numpy.where(numpy.diff(times_unit) < (self.dt / b2.second))[0] + 1
            times_unit = numpy.delete(times_unit, invalid_times)
            times_brian_X.append(times_unit)
            ids_brian_X.append(iunit * numpy.ones(len(times_unit), dtype=int))
        pos_X_brian = pos_X[:,1:] * b2.umeter
        times_brian_X = numpy.concatenate(times_brian_X)
        ids_brian_X = numpy.concatenate(ids_brian_X)
        sort_idx_X = numpy.argsort(times_brian_X)
        times_brian_X = times_brian_X[sort_idx_X]
        ids_brian_X = ids_brian_X[sort_idx_X]
        ids_brian_X = ids_brian_X[times_brian_X < T]
        times_brian_X = times_brian_X[times_brian_X < T] * b2.second

        

        # populations
        
        N_E = int(self.N * self.EI_ratio)  # pyramidal neurons
        N_I = self.N - N_E  # interneurons

        # noise parameters
        tau_noise = .1 * b2.ms
        mu_noise = mu_noise * b2.nA
        sigma_noise = std_noise * b2.nA / b2.second ** .5

        # subpopulations
        f = 0.1
        p = 5
        N_sub = int(N_E * f)
        N_non = int(N_E * (1. - f * p))
        w_plus = 2.1
        w_minus = 1. - f * (w_plus - 1.) / (1. - f)
        
        
        G_X = b2.SpikeGeneratorGroup(N=N_X, indices=ids_brian_X, times=times_brian_X, dt=self.dt)
        
        
        V_L = self.V_L
        V_clamp = self.V_clamp
        V_thr = self.V_thr
        V_reset = self.V_reset
        V_E = self.V_E 
        V_I = self.V_I
        
        # membrane capacitance
        C_m_E = self.C_m_E 
        C_m_I = self.C_m_I

        # membrane leak
        g_m_E = self.g_m_E 
        g_m_I = self.g_m_I

        # refractory period
        tau_rp_E = self.tau_rp_E 
        tau_rp_I = self.tau_rp_I
        
        
        
        # synapses
        C_E = N_E 
        C_I = N_I

        # AMPA (excitatory)
        g_AMPA_ext_E = self.g_AMPA_ext_E = 2.08 * b2.nS
        g_AMPA_rec_E = self.g_AMPA_rec_E * 800. / C_E
        g_AMPA_ext_I = self.g_AMPA_ext_I
        g_AMPA_rec_I = self.g_AMPA_rec_I * 800. / C_E
        tau_AMPA = self.tau_AMPA = 2. * b2.ms

        # NMDA (excitatory)
        g_NMDA_E = self.g_NMDA_E * 800. / C_E
        g_NMDA_I = self.g_NMDA_I * 800. / C_E
        tau_NMDA_rise = self.tau_NMDA_rise
        tau_NMDA_decay = self.tau_NMDA_decay
        alpha = self.alpha
        Mg2 = self.Mg2

        # GABAergic (inhibitory)
        g_GABA_E = self.g_GABA_E * 200. / C_I
        g_GABA_I = self.g_GABA_I * 200. / C_I
        tau1_GABA = self.tau1_GABA
        tau2_GABA = self.tau2_GABA
        # modeling
        eqs_E = '''
        dv / dt = (- g_m_E * (v - V_L) - I_syn) / C_m_E : volt (unless refractory)

        I_syn = I_AMPA_ext + I_AMPA_rec + I_NMDA_rec + I_GABA_rec + I_noise: amp
        dI_noise / dt = (mu_noise - I_noise) / tau_noise + sigma_noise * xi: amp

        I_AMPA_ext = g_AMPA_ext_E * (v - V_E) * s_AMPA_ext : amp
        I_AMPA_rec = g_AMPA_rec_E * (v - V_E) * 1 * s_AMPA : amp
        ds_AMPA_ext / dt = (x_AMPA_ext - s_AMPA_ext) / tau_AMPA : 1
        dx_AMPA_ext / dt = - x_AMPA_ext / tau_AMPA : 1
        ds_AMPA / dt = (x_AMPA - s_AMPA) / tau_AMPA : 1
        dx_AMPA / dt = - x_AMPA / tau_AMPA : 1

        I_NMDA_rec = g_NMDA_E * (v - V_E) / (1 + Mg2 * exp(-0.062 * v / mV) / 3.57) * s_NMDA_tot : amp
        s_NMDA_tot : 1

        I_GABA_rec = g_GABA_E * (v - V_I) * s_GABA : amp
        ds_GABA / dt = ((tau2_GABA / tau1_GABA) ** (tau1_GABA / (tau2_GABA - tau1_GABA))*x_GABA-s_GABA)/tau1_GABA : 1
        dx_GABA / dt = - x_GABA / tau2_GABA : 1
        '''
        # ds_GABA / dt = (x_GABA - s_GABA) / tau_GABA : 1

        eqs_I = '''
        dv / dt = (- g_m_I * (v - V_L) - I_syn) / C_m_I : volt (unless refractory)

        I_syn = I_AMPA_ext + I_AMPA_rec + I_NMDA_rec + I_GABA_rec + I_noise: amp
        dI_noise / dt = (mu_noise - I_noise)  / tau_noise + sigma_noise * xi: amp

        I_AMPA_ext = g_AMPA_ext_I * (v - V_E) * s_AMPA_ext : amp
        I_AMPA_rec = g_AMPA_rec_I * (v - V_E) * 1 * s_AMPA : amp
        ds_AMPA_ext / dt = (x_AMPA_ext - s_AMPA_ext) / tau_AMPA : 1
        dx_AMPA_ext / dt = - x_AMPA_ext / tau_AMPA : 1
        ds_AMPA / dt = (x_AMPA - s_AMPA) / tau_AMPA : 1
        dx_AMPA / dt = - x_AMPA / tau_AMPA : 1

        I_NMDA_rec = g_NMDA_I * (v - V_E) / (1 + Mg2 * exp(-0.062 * v / mV) / 3.57) * s_NMDA_tot : amp
        s_NMDA_tot : 1

        I_GABA_rec = g_GABA_I * (v - V_I) * s_GABA : amp
        ds_GABA / dt = ((tau2_GABA / tau1_GABA) ** (tau1_GABA / (tau2_GABA - tau1_GABA))*x_GABA-s_GABA)/tau1_GABA : 1
        dx_GABA / dt = - x_GABA / tau2_GABA : 1
        '''

        eqs_VC = '''
        Im = - g_m_E * (V_clamp - V_L) - I_syn: amp

        I_syn = I_AMPA_ext + I_AMPA_rec + I_NMDA_rec + I_GABA_rec + I_noise: amp
        dI_noise / dt = (mu_noise - I_noise) / tau_noise + sigma_noise * xi: amp

        I_AMPA_ext = g_AMPA_ext_E * (V_clamp - V_E) * s_AMPA_ext : amp
        I_AMPA_rec = g_AMPA_rec_E * (V_clamp - V_E) * 1 * s_AMPA : amp
        ds_AMPA_ext / dt = (x_AMPA_ext - s_AMPA_ext) / tau_AMPA : 1
        dx_AMPA_ext / dt = - x_AMPA_ext / tau_AMPA : 1
        ds_AMPA / dt = (x_AMPA - s_AMPA) / tau_AMPA : 1
        dx_AMPA / dt = - x_AMPA / tau_AMPA : 1

        I_NMDA_rec = g_NMDA_E * (V_clamp - V_E) / (1 + Mg2 * exp(-0.062 * V_clamp / mV) / 3.57) * s_NMDA_tot : amp
        s_NMDA_tot : 1

        I_GABA_rec = g_GABA_E * (V_clamp - V_I) * s_GABA : amp
        ds_GABA / dt = ((tau2_GABA / tau1_GABA) ** (tau1_GABA / (tau2_GABA - tau1_GABA))*x_GABA-s_GABA)/tau1_GABA : 1
        dx_GABA / dt = - x_GABA / tau2_GABA : 1
        '''

        G_E = b2.NeuronGroup(N_E, eqs_E, threshold='v > V_thr', reset='v = V_reset', refractory=tau_rp_E, method='euler', dt=self.dt)
        G_E.v = V_L
        G_I = b2.NeuronGroup(N_I, eqs_I, threshold='v > V_thr', reset='v = V_reset', refractory=tau_rp_I, method='euler', dt=self.dt)
        G_I.v = V_L
        if ic_rec == 'VC':
            G_VC = b2.NeuronGroup(self.N_VC, eqs_VC, method='euler', dt=self.dt)

        eqs_glut = '''
        s_NMDA_tot_post = w * s_NMDA : 1 (summed)
        ds_NMDA / dt = - s_NMDA / tau_NMDA_decay + alpha * x * (1 - s_NMDA) : 1 (clock-driven)
        dx / dt = - x / tau_NMDA_rise : 1 (clock-driven)
        w : 1
        '''

        eqs_pre_glut = '''
        x_AMPA += w
        x += 1
        '''

        eqs_gaba = '''
        w : 1
        '''

        eqs_pre_gaba = '''
        x_GABA += w
        '''

        eqs_ext = '''
        w : 1
        '''

        eqs_pre_ext = '''
        x_AMPA_ext += w
        '''
    
    
        # Get positions
        min_x, max_x = numpy.amin(pos_X[:,1]), numpy.amax(pos_X[:,1])
        min_y, max_y = numpy.amin(pos_X[:,2]), numpy.amax(pos_X[:,2])
        pos_E = numpy.random.rand(N_E, 2)
        pos_E[:,0] = (max_x - min_x) * pos_E[:,0] + min_x
        pos_E[:,1] = (max_y - min_y) * pos_E[:,1] + min_y
        pos_E = pos_E * b2.umeter
        pos_I = numpy.random.rand(N_I, 2)
        pos_I[:,0] = (max_x - min_x) * pos_I[:,0] + min_x
        pos_I[:,1] = (max_y - min_y) * pos_I[:,1] + min_y
        pos_I = pos_I * b2.umeter
        if ic_rec == 'VC':
            pos_VC = numpy.random.rand(self.N_VC, 2)
            pos_VC[:,0] = (max_x - min_x) * pos_VC[:,0] + min_x
            pos_VC[:,1] = (max_y - min_y) * pos_VC[:,1] + min_y
            pos_VC = pos_VC * b2.umeter


        ################ Connect populations ####################

        # Compute distances
        d_EX = numpy.sqrt(numpy.sum((pos_X_brian[:,None] - pos_E[None]) ** 2, axis=2))
        d_IX = numpy.sqrt(numpy.sum((pos_X_brian[:,None] - pos_I[None]) ** 2, axis=2))
        d_EE = numpy.sqrt(numpy.sum((pos_E[:,None] - pos_E[None]) ** 2, axis=2))
        d_II = numpy.sqrt(numpy.sum((pos_I[:,None] - pos_I[None]) ** 2, axis=2))
        d_IE = numpy.sqrt(numpy.sum((pos_E[:,None] - pos_I[None]) ** 2, axis=2))

        if ic_rec == 'VC':
            d_VCE = numpy.sqrt(numpy.sum((pos_E[:,None] - pos_VC[None]) ** 2, axis=2))
            d_VCI = numpy.sqrt(numpy.sum((pos_I[:,None] - pos_VC[None]) ** 2, axis=2))


        #  Connect randomly
        conn_dict = {}
        conn_dict['EX'] = numpy.where(numpy.random.rand(N_X, N_E) < self.p_con_X)
        conn_dict['IX'] = numpy.where(numpy.random.rand(N_X, N_I) < self.p_con_X)
        rand_nums = numpy.random.rand(N_E, N_E)
        diag_idx = numpy.diag_indices(N_E)
        rand_nums[diag_idx] = 1.
        conn_dict['EE'] = numpy.where(rand_nums < self.p_con)
        conn_dict['IE'] = numpy.where(numpy.random.rand(N_E, N_I) < self.p_con)
        rand_nums = numpy.random.rand(N_I, N_I)
        diag_idx = numpy.diag_indices(N_I)
        rand_nums[diag_idx] = 1.
        conn_dict['II'] = numpy.where(rand_nums < self.p_con)
        conn_dict['EI'] = numpy.where(numpy.random.rand(N_I, N_E) < self.p_con)
        if ic_rec == 'VC':
            rand_nums = numpy.random.rand(N_E, self.N_VC)
            conn_dict['VCE'] = numpy.where(rand_nums < self.p_con)
            rand_nums = numpy.random.rand(N_I, self.N_VC)
            conn_dict['VCI'] = numpy.where(rand_nums < self.p_con)

        # Set delays based on distances
        con_velocity = (.5 + .5*numpy.random.rand(self.N + N_X)) * b2.meter / b2.second
        delay_dict = {}
        delay_dict['EX'] = d_EX[conn_dict['EX'][0], conn_dict['EX'][1]] / con_velocity[conn_dict['EX'][1]]
        delay_dict['IX'] = d_IX[conn_dict['IX'][0], conn_dict['IX'][1]] / con_velocity[conn_dict['IX'][1]]
        delay_dict['EE'] = d_EE[conn_dict['EE'][0], conn_dict['EE'][1]] / con_velocity[conn_dict['EE'][1] + N_X]
        delay_dict['IE'] = d_IE[conn_dict['IE'][0], conn_dict['IE'][1]] / con_velocity[conn_dict['IE'][1] + N_X]
        delay_dict['II'] = d_II[conn_dict['II'][0], conn_dict['II'][1]] / con_velocity[conn_dict['II'][1] + N_X + N_E]
        delay_dict['EI'] = d_IE[conn_dict['EI'][1], conn_dict['EI'][0]] / con_velocity[conn_dict['EI'][1] + N_X + N_I]
        if ic_rec == 'VC':
            delay_dict['VCE'] = d_VCE[conn_dict['VCE'][0], conn_dict['VCE'][1]] / con_velocity[conn_dict['VCE'][1] + N_X]
            delay_dict['VCI'] = d_VCI[conn_dict['VCI'][0], conn_dict['VCI'][1]] / con_velocity[conn_dict['VCI'][1] + N_X + N_E]

        mean_weight_X = 1.
        mean_weight = 1.
        # Set weights randomly
        weight_dict = {}
        weight_dict['EX'] = numpy.e * numpy.random.lognormal(mean_weight_X,.1, len(conn_dict['EX'][0]))
        weight_dict['IX'] = numpy.e * numpy.random.lognormal(mean_weight_X,.1, len(conn_dict['IX'][0]))
        weight_dict['EE'] = numpy.e * numpy.random.lognormal(mean_weight,.1, len(conn_dict['EE'][0]))
        weight_dict['IE'] = numpy.e * numpy.random.lognormal(mean_weight,.1, len(conn_dict['IE'][0]))
        weight_dict['II'] = numpy.random.lognormal(mean_weight,.1, len(conn_dict['II'][0]))
        weight_dict['EI'] = numpy.random.lognormal(mean_weight,.1, len(conn_dict['EI'][0]))
        if ic_rec == 'VC':
            weight_dict['VCE'] = numpy.e * numpy.random.lognormal(mean_weight,.1, len(conn_dict['VCE'][0])) 
            weight_dict['VCI'] = numpy.random.lognormal(mean_weight,.1, len(conn_dict['VCI'][0])) 

        # Xe -> E
        C_E_X = b2.Synapses(G_X, G_E, model=eqs_ext, on_pre=eqs_pre_ext, method='euler', dt=self.dt)
        C_E_X.connect(i=conn_dict['EX'][0],j=conn_dict['EX'][1])
        C_E_X.w = weight_dict['EX']
        C_E_X.delay = delay_dict['EX']

        # Xe -> I

        C_I_X = b2.Synapses(G_X, G_I, model=eqs_ext, on_pre=eqs_pre_ext, method='euler', dt=self.dt)
        C_I_X.connect(i=conn_dict['IX'][0],j=conn_dict['IX'][1])
        C_I_X.w = weight_dict['IX']
        C_I_X.delay = delay_dict['IX']

        # E -> E
        C_E_E = b2.Synapses(G_E, G_E, model=eqs_glut, on_pre=eqs_pre_glut, method='euler', dt=self.dt)
        C_E_E.connect(i=conn_dict['EE'][0],j=conn_dict['EE'][1])
        C_E_E.w = weight_dict['EE']
        C_E_E.delay = delay_dict['EE']

        # E -> I
        C_I_E = b2.Synapses(G_E, G_I, model=eqs_glut, on_pre=eqs_pre_glut, method='euler', dt=self.dt)
        C_I_E.connect(i=conn_dict['IE'][0],j=conn_dict['IE'][1])
        C_I_E.w = weight_dict['IE']
        C_I_E.delay = delay_dict['IE']

        # I -> E
        C_E_I = b2.Synapses(G_I, G_E, model=eqs_gaba, on_pre=eqs_pre_gaba, method='euler', dt=self.dt)
        C_E_I.connect(i=conn_dict['EI'][0],j=conn_dict['EI'][1])
        C_E_I.w = weight_dict['EI']
        C_E_I.delay = delay_dict['EI']

        # I -> I
        C_I_I = b2.Synapses(G_I, G_I, model=eqs_gaba, on_pre=eqs_pre_gaba, method='euler', dt=self.dt)
        C_I_I.connect(i=conn_dict['II'][0],j=conn_dict['II'][1])
        C_I_I.w = weight_dict['II']
        C_I_I.delay = delay_dict['II']

        if ic_rec == 'VC':
            # E -> I
            C_VC_E = b2.Synapses(G_E, G_VC, model=eqs_glut, on_pre=eqs_pre_glut, method='euler', dt=self.dt)
            C_VC_E.connect(i=conn_dict['VCE'][0],j=conn_dict['VCE'][1])
            C_VC_E.w = weight_dict['VCE']
            C_VC_E.delay = delay_dict['VCE']
            # I -> I
            C_VC_I = b2.Synapses(G_I, G_VC, model=eqs_gaba, on_pre=eqs_pre_gaba, method='euler', dt=self.dt)
            C_VC_I.connect(i=conn_dict['VCI'][0],j=conn_dict['VCI'][1])
            C_VC_I.w = weight_dict['VCI']
            C_VC_I.delay = delay_dict['VCI']
            
        # Monitors EC activity
        M_E = b2.SpikeMonitor(G_E)
        M_I = b2.SpikeMonitor(G_I)

        # Monitors IC activity
        if not only_ec:
            if ic_rec == 'VC':
                M_VC = b2.StateMonitor(G_VC, 'Im', record=True)
            else:
                M_Ev = b2.StateMonitor(G_E[:5], 'v', record=True)
                M_Iv = b2.StateMonitor(G_I[:5], 'v', record=True)
        # Runs simulation
        b2.run(T * b2.second, report='text')

        ################ Save brian simulation ####################
        EC_dict = {}
        times = numpy.concatenate([numpy.array(M_E.t), numpy.array(M_I.t)])
        ids = numpy.concatenate([numpy.array(M_E.i), numpy.array(M_I.i) + N_E])
        sort_idx = numpy.argsort(times)
        EC_dict['times'] = times[sort_idx]
        EC_dict['ids'] = ids[sort_idx]
        sort_idx_X = numpy.argsort(times_X)
        EC_dict['times_X'] = times_X[sort_idx_X]
        EC_dict['ids_X'] = ids_X[sort_idx_X]
        EC_dict['pre_syn'] = numpy.concatenate([conn_dict['EE'][0], conn_dict['IE'][0], conn_dict['II'][0] + N_E, conn_dict['EI'][0] + N_E])
        EC_dict['post_syn'] = numpy.concatenate([conn_dict['EE'][1], conn_dict['IE'][1] + N_E, conn_dict['II'][1] + N_E, conn_dict['EI'][1]])
        if ic_rec == 'VC':
            EC_dict['pre_syn_VC'] = numpy.concatenate([conn_dict['VCE'][0], conn_dict['VCI'][0] + N_E])
            EC_dict['post_syn_VC'] = numpy.concatenate([conn_dict['VCE'][1], conn_dict['VCI'][1]])

        EC_dict['type_syn'] = numpy.concatenate([numpy.ones(len(conn_dict['EE'][1])), numpy.ones(len(conn_dict['IE'][1])),
                                                       -numpy.ones(len(conn_dict['II'][1])),
                                                       -numpy.ones(len(conn_dict['EI'][1]))])

        EC_dict['weights_syn'] = numpy.concatenate([weight_dict['EE'], weight_dict['IE'], weight_dict['II'], weight_dict['EI']])
        EC_dict['delay_syn'] = numpy.concatenate([delay_dict['EE'], delay_dict['IE'], delay_dict['II'], delay_dict['EI']])
        EC_dict['pos_unit'] = numpy.vstack([pos_E, pos_I])
        EC_dict['con_prob_X'] = self.p_con_X
        EC_dict['con_prob'] = self.p_con
        EC_dict['mu_noise'] = mu_noise
        EC_dict['std_noise'] = std_noise
        type_unit = numpy.ones(self.N)
        type_unit[N_E:] = -1
        EC_dict['type_unit'] = type_unit
        # numpy.savez(sorted_path + 'simulation_spike_connectivity_%d_%s.npz' %(chip_id, experiment_name), **spk_conn_dict)
        
        #numpy.savez('%sec_data_%s.npz' %(save_path, name), **EC_dict)
        #  intra cellular
        if not only_ec:
            if ic_rec == 'VC':
                IC_dict = {}
                IC_dict['Im'] = numpy.array(M_VC.Im[:,numpy.where(numpy.array(M_VC.t) < 600)[0]])
                IC_dict['t'] = numpy.array(M_VC.t[numpy.where(numpy.array(M_VC.t) < 600)[0]])
                #numpy.savez('%sic_data_%s_vc.npz' %(save_path, name), **IC_dict)     
            else:
                IC_dict = {}
                print(M_Ev.t.shape, M_Ev.v.shape)
                IC_dict['E_v'] = numpy.array(M_Ev.v[:,numpy.where(numpy.array(M_Ev.t) < 600)[0]])
                IC_dict['t'] = numpy.array(M_Ev.t[numpy.where(numpy.array(M_Ev.t) < 600)[0]])
                IC_dict['I_v'] = numpy.array(M_Iv.v[:,numpy.where(numpy.array(M_Ev.t) < 600)[0]])
                # ic_group.create_dataset('t', data=M_Ev.t)
                # numpy.savez(sorted_path + 'simulation_spike_connectivity_IC_%d_%s.npz' %(chip_id, experiment_name), **IC_dict)
                #numpy.savez('%sic_data_%s.npz' %(save_path, name), **IC_dict)     
        return EC_dict, IC_dict


class RenSimulation:
    
    def __init__(self, N: int=300, EI_ratio: float=.5, p_con: float=.05, p_con_X: float=.1, min_syn: float=.05, max_syn: float=.4):
        self.N = N
        self.EI_ratio = EI_ratio
        self.N_E = int(self.N * self.EI_ratio)
        self.N_I = self.N - self.N_E
        self.neuron_model_params()
        self.set_simulation_params()
        self.p_con = p_con
        self.p_con_X = p_con_X
        self.min_syn = min_syn
        self.max_syn = max_syn
        
    def set_simulation_params(self):
        self.dt = .05 * b2.ms
        
        
    def neuron_model_params(self):
        # %% Neuron model parameters
        self.neuron_params = {}
        self.neuron_params['V_th'] = -50.*b2.mV
        self.neuron_params['tau_m'] = 20. * b2.ms
        self.neuron_params['R_m'] = 40.*b2.Mohm
        self.neuron_params['g_leak'] = .25*b2.uS
        self.neuron_params['V_rest'] = -65.*b2.mV
        self.neuron_params['V_c'] = -55.*b2.mV

        self.neuron_params['g_AHP'] = 0.15*b2.uS # Check
        self.neuron_params['V_AHP'] = -80.*b2.mV
        self.neuron_params['tau_Ca2'] = 100.*b2.ms
        self.neuron_params['alpha'] = .2
        self.neuron_params['tau_syn'] = 1. * b2.ms
        self.neuron_params['tau_noise'] = .5 * b2.ms
        
    def run_simulation(self, T: float, times_X: numpy.array, ids_X: numpy.array, pos_X: numpy.array, save_path: str='data/synthetic_data/', name: str='xyz', mu_noise: float=3.5, std_noise: float=1.5, 
                       only_ec=False, ic_rec='VC'):
        
        ################ Setup input population ####################
        
        set_ids_X = numpy.unique(ids_X)
        # Divide into exc. and inh. input
        N_X = len(set_ids_X)
        N_Xe = int(N_X * self.EI_ratio)
        N_Xi = N_X - N_Xe
        numpy.random.shuffle(set_ids_X)
        set_ids_Xe = set_ids_X[:N_Xe]
        set_ids_Xi = set_ids_X[N_Xe:]
        
        # Make spike times for exc. population brian conform
        idx_Xe = numpy.where(numpy.isin(ids_X, set_ids_Xe))[0]
        times_Xe = times_X[idx_Xe]
        ids_Xe = ids_X[idx_Xe]
        ids_brian_Xe = []
        times_brian_Xe = []
        pos_Xe = numpy.zeros((N_Xe, 2))
        for iunit, unit_id in enumerate(set_ids_Xe):
            times_unit = times_Xe[ids_Xe==unit_id]
            # deletes ISIs that are too short
            invalid_times = numpy.where(numpy.diff(times_unit) < (self.dt / b2.second))[0] + 1
            times_unit = numpy.delete(times_unit, invalid_times)
            times_brian_Xe.append(times_unit)
            ids_brian_Xe.append(iunit * numpy.ones(len(times_unit), dtype=int))
            pos_Xe[iunit] = pos_X[unit_id==pos_X[:,0],1:]
        pos_Xe = pos_Xe * b2.umeter
        times_brian_Xe = numpy.concatenate(times_brian_Xe)
        ids_brian_Xe = numpy.concatenate(ids_brian_Xe)
        sort_idx_Xe = numpy.argsort(times_brian_Xe)
        times_brian_Xe = times_brian_Xe[sort_idx_Xe]
        ids_brian_Xe = ids_brian_Xe[sort_idx_Xe]
        ids_brian_Xe = ids_brian_Xe[times_brian_Xe < T]
        times_brian_Xe = times_brian_Xe[times_brian_Xe < T] * b2.second
        
        # Make spike times for exc. population brian conform
        idx_Xi = numpy.where(numpy.isin(ids_X, set_ids_Xi))[0]
        times_Xi = times_X[idx_Xi]
        ids_Xi = ids_X[idx_Xi]
        ids_brian_Xi = []
        times_brian_Xi = []
        pos_Xi = numpy.zeros((N_Xi, 2))
        for iunit, unit_id in enumerate(set_ids_Xi):
            times_unit = times_Xi[ids_Xi==unit_id]
            # deletes ISIs that are too short
            invalid_times = numpy.where(numpy.diff(times_unit) < (self.dt / b2.second))[0] + 1
            times_unit = numpy.delete(times_unit, invalid_times)
            times_brian_Xi.append(times_unit)
            ids_brian_Xi.append(iunit * numpy.ones(len(times_unit), dtype=int))
            pos_Xi[iunit] = pos_X[unit_id==pos_X[:,0],1:]
        pos_Xi = pos_Xi * b2.umeter
        times_brian_Xi = numpy.concatenate(times_brian_Xi)
        ids_brian_Xi = numpy.concatenate(ids_brian_Xi)
        sort_idx_Xi = numpy.argsort(times_brian_Xi)
        times_brian_Xi = times_brian_Xi[sort_idx_Xi]
        ids_brian_Xi = ids_brian_Xi[sort_idx_Xi]
        ids_brian_Xi = ids_brian_Xi[times_brian_Xi < T]
        times_brian_Xi = times_brian_Xi[times_brian_Xi < T] * b2.second
        
        # Setup input populations
        G_Xe = b2.SpikeGeneratorGroup(N=N_Xe, indices=ids_brian_Xe, times=times_brian_Xe, dt=self.dt)
        G_Xi = b2.SpikeGeneratorGroup(N=N_Xi, indices=ids_brian_Xi, times=times_brian_Xi, dt=self.dt)
        
        ################ Setup I&F populations ####################
        
        
        # Read out neuron model parameters
        V_th = self.neuron_params['V_th']
        V_c = self.neuron_params['V_c']
        R_m = self.neuron_params['R_m']
        tau_m = self.neuron_params['tau_m']
        g_leak = self.neuron_params['g_leak']
        V_rest = self.neuron_params['V_rest']
        g_AHP = self.neuron_params['g_AHP']
        V_AHP = self.neuron_params['V_AHP']
        tau_Ca2 = self.neuron_params['tau_Ca2']
        alpha = self.neuron_params['alpha']
        tau_syn = self.neuron_params['tau_syn']
        tau_noise = self.neuron_params['tau_noise']
        mu_xi = mu_noise * b2.nA
        sigma_xi = std_noise * b2.nA / b2.sqrt(b2.ms)
        dt = self.dt
        # Create exc. population
        eqs_E = b2.Equations('''dv/dt = (-(v - V_rest) - g_AHP * Ca2 *  (v - V_AHP) * R_m + (x + mu_xi + I_noise) * R_m)/tau_m: volt
                                  dI_noise / dt = -I_noise / tau_noise + sigma_xi * xi_e: amp
                                  dCa2/dt = - Ca2 / tau_Ca2 : 1
                                  dx/dt= (s-x)/tau_syn : amp
                                  ds/dt= -s/tau_syn : amp
                                 ''')
        G_E = b2.NeuronGroup(self.N_E, eqs_E, threshold='v>V_th', reset='v=V_rest; Ca2+=alpha', method='euler', dt=dt)
        initial_values = {'v': (1.+.1 * numpy.random.randn(self.N_E)) * V_rest, 'Ca2': numpy.zeros(self.N_E)}
        G_E.set_states(initial_values)
        
        # Create inh. population
        eqs_I = b2.Equations('''dv/dt = (-(v - V_rest) - g_AHP * Ca2 *  (v - V_AHP) * R_m + (x + mu_xi + I_noise) * R_m)/tau_m : volt
                                  dI_noise / dt = - I_noise / tau_noise + sigma_xi * xi_i: amp
                                  dCa2/dt = - Ca2 / tau_Ca2 : 1
                                  dx/dt= (s-x)/tau_syn : amp
                                  ds/dt= -s/tau_syn : amp
                                 ''')
        #
        G_I = b2.NeuronGroup(self.N_I, eqs_I, threshold='v>V_th', reset='v=V_rest; Ca2+=alpha', method='euler', dt=dt)
        initial_values = {'v':(1+.1 * numpy.random.randn(self.N_I)) * V_rest, 'Ca2': numpy.zeros(self.N_I)}
        G_I.set_states(initial_values)
        
        if ic_rec == 'VC':
            eqs_IC = b2.Equations('''Im = (-(V_c - V_rest)/R_m - g_AHP * Ca2 *  (V_c - V_AHP) + x + mu_xi + I_noise) : amp
                                      dI_noise / dt = - I_noise / tau_noise + sigma_xi * xi_v : amp
                                      dCa2/dt = - Ca2 / tau_Ca2 : 1
                                      dx/dt= (s-x)/tau_syn : amp
                                      ds/dt= -s/tau_syn : amp
                                     ''')
            N_IC = 10
            initial_values = {'Im': numpy.zeros(N_IC), 'Ca2': numpy.zeros(N_IC)}
            G_IC = b2.NeuronGroup(10, eqs_IC, method='euler', dt=dt)
            
        
        # Get positions
        min_x, max_x = numpy.amin(pos_X[:,1]), numpy.amax(pos_X[:,1])
        min_y, max_y = numpy.amin(pos_X[:,2]), numpy.amax(pos_X[:,2])
        pos_E = numpy.random.rand(self.N_E, 2)
        pos_E[:,0] = (max_x - min_x) * pos_E[:,0] + min_x
        pos_E[:,1] = (max_y - min_y) * pos_E[:,1] + min_y
        pos_E = pos_E * b2.umeter
        pos_I = numpy.random.rand(self.N_I, 2)
        pos_I[:,0] = (max_x - min_x) * pos_I[:,0] + min_x
        pos_I[:,1] = (max_y - min_y) * pos_I[:,1] + min_y
        pos_I = pos_I * b2.umeter
        if ic_rec == 'VC':
            pos_IC = numpy.random.rand(N_IC, 2)
            pos_IC[:,0] = (max_x - min_x) * pos_IC[:,0] + min_x
            pos_IC[:,1] = (max_y - min_y) * pos_IC[:,1] + min_y
            pos_IC = pos_IC * b2.umeter
            
        
        ################ Connect populations ####################
        
        # Compute distances
        d_EXe = numpy.sqrt(numpy.sum((pos_Xe[:,None] - pos_E[None]) ** 2, axis=2))
        d_IXe = numpy.sqrt(numpy.sum((pos_Xe[:,None] - pos_I[None]) ** 2, axis=2))
        d_EXi = numpy.sqrt(numpy.sum((pos_Xi[:,None] - pos_E[None]) ** 2, axis=2))
        d_IXi = numpy.sqrt(numpy.sum((pos_Xi[:,None] - pos_I[None]) ** 2, axis=2))
        d_EE = numpy.sqrt(numpy.sum((pos_E[:,None] - pos_E[None]) ** 2, axis=2))
        d_II = numpy.sqrt(numpy.sum((pos_I[:,None] - pos_I[None]) ** 2, axis=2))
        d_IE = numpy.sqrt(numpy.sum((pos_E[:,None] - pos_I[None]) ** 2, axis=2))
        
        if ic_rec == 'VC':
            d_ICE = numpy.sqrt(numpy.sum((pos_E[:,None] - pos_IC[None]) ** 2, axis=2))
            d_ICI = numpy.sqrt(numpy.sum((pos_I[:,None] - pos_IC[None]) ** 2, axis=2))
            
        
        #  Connect randomly
        conn_dict = {}
        conn_dict['EXe'] = numpy.where(numpy.random.rand(N_Xe, self.N_E) < self.p_con_X)
        conn_dict['EXi'] = numpy.where(numpy.random.rand(N_Xi, self.N_E) < self.p_con_X)
        conn_dict['IXe'] = numpy.where(numpy.random.rand(N_Xe, self.N_I) < self.p_con_X)
        conn_dict['IXi'] = numpy.where(numpy.random.rand(N_Xi, self.N_I) < self.p_con_X)
        rand_nums = numpy.random.rand(self.N_E, self.N_E)
        diag_idx = numpy.diag_indices(self.N_E)
        rand_nums[diag_idx] = 1.
        conn_dict['EE'] = numpy.where(rand_nums < self.p_con)
        conn_dict['IE'] = numpy.where(numpy.random.rand(self.N_E, self.N_I) < self.p_con)
        rand_nums = numpy.random.rand(self.N_I, self.N_I)
        diag_idx = numpy.diag_indices(self.N_I)
        rand_nums[diag_idx] = 1.
        conn_dict['II'] = numpy.where(rand_nums < self.p_con)
        conn_dict['EI'] = numpy.where(numpy.random.rand(self.N_I, self.N_E) < self.p_con)
        if ic_rec == 'VC':
            rand_nums = numpy.random.rand(self.N_E, N_IC)
            conn_dict['ICE'] = numpy.where(rand_nums < self.p_con)
            rand_nums = numpy.random.rand(self.N_I, N_IC)
            conn_dict['ICI'] = numpy.where(rand_nums < self.p_con)
        
        # Set delays based on distances
        con_velocity = (.5 + .5*numpy.random.rand(self.N + N_X)) * b2.meter / b2.second
        delay_dict = {}
        delay_dict['EXe'] = d_EXe[conn_dict['EXe'][0], conn_dict['EXe'][1]] / con_velocity[conn_dict['EXe'][1]]
        delay_dict['IXe'] = d_IXe[conn_dict['IXe'][0], conn_dict['IXe'][1]] / con_velocity[conn_dict['IXe'][1]]
        delay_dict['EXi'] = d_EXi[conn_dict['EXi'][0], conn_dict['EXi'][1]] / con_velocity[conn_dict['EXi'][1] + N_Xe]
        delay_dict['IXi'] = d_IXi[conn_dict['IXi'][0], conn_dict['IXi'][1]] / con_velocity[conn_dict['IXi'][1] + N_Xe]
        delay_dict['EE'] = d_EE[conn_dict['EE'][0], conn_dict['EE'][1]] / con_velocity[conn_dict['EE'][1] + N_X]
        delay_dict['IE'] = d_IE[conn_dict['IE'][0], conn_dict['IE'][1]] / con_velocity[conn_dict['IE'][1] + N_X]
        delay_dict['II'] = d_II[conn_dict['II'][0], conn_dict['II'][1]] / con_velocity[conn_dict['II'][1] + N_X + self.N_E]
        delay_dict['EI'] = d_IE[conn_dict['EI'][1], conn_dict['EI'][0]] / con_velocity[conn_dict['EI'][1] + N_X + self.N_I]
        if ic_rec == 'VC':
            delay_dict['ICE'] = d_ICE[conn_dict['ICE'][0], conn_dict['ICE'][1]] / con_velocity[conn_dict['ICE'][1] + N_X]
            delay_dict['ICI'] = d_ICI[conn_dict['ICI'][0], conn_dict['ICI'][1]] / con_velocity[conn_dict['ICI'][1] + N_X + self.N_E]
        
        # Set weights randomly
        weight_dict = {}
        conn_pops = ['EXe', 'IXe', 'EXi', 'IXi', 'EE', 'IE', 'II', 'EI']
        if ic_rec == 'VC':
            conn_pops += ['ICE', 'ICI']
        for conn_pop in conn_pops:
            rand_weights = numpy.random.lognormal(-2.5,.5, len(conn_dict[conn_pop][0]))
            rand_weights[rand_weights < self.min_syn] = self.min_syn
            rand_weights[rand_weights > self.max_syn] = self.max_syn
            weight_dict[conn_pop] = numpy.e * rand_weights * b2.nA
        
        # Setup brian synaptic structure
        
        # Xe -> E
        S_E_Xe = b2.Synapses(G_Xe, G_E, model='w : ampere', on_pre='s += w', dt=dt)
        S_E_Xe.connect(i=conn_dict['EXe'][0],j=conn_dict['EXe'][1])
        S_E_Xe.w = weight_dict['EXe']
        S_E_Xe.delay = delay_dict['EXe']
        
        # Xi -> E
        S_E_Xi = b2.Synapses(G_Xi, G_E, model='w : ampere', on_pre='s -= w', dt=dt)
        S_E_Xi.connect(i=conn_dict['EXi'][0],j=conn_dict['EXi'][1])
        S_E_Xi.w = weight_dict['EXi']
        S_E_Xi.delay = delay_dict['EXi']
        
        # Xe -> I
        S_I_Xe = b2.Synapses(G_Xe, G_I, model='w : ampere', on_pre='s += w', dt=dt)
        S_I_Xe.connect(i=conn_dict['IXe'][0],j=conn_dict['IXe'][1])
        S_I_Xe.w = weight_dict['IXe']
        S_I_Xe.delay = delay_dict['IXe']
        
        # Xi -> I
        S_I_Xi = b2.Synapses(G_Xi, G_I, model='w : ampere', on_pre='s -= w', dt=dt)
        S_I_Xi.connect(i=conn_dict['IXi'][0],j=conn_dict['IXi'][1])
        S_I_Xi.w = weight_dict['IXi']
        S_I_Xi.delay = delay_dict['IXi']
        
        # E -> E
        S_EE = b2.Synapses(G_E, G_E, model='w : ampere', on_pre='s += w', dt=dt)
        S_EE.connect(i=conn_dict['EE'][0],j=conn_dict['EE'][1])
        S_EE.w = weight_dict['EE']
        S_EE.delay = delay_dict['EE']
        
        # E -> I
        S_IE = b2.Synapses(G_E, G_I, model='w : ampere', on_pre='s += w', dt=dt)
        S_IE.connect(i=conn_dict['IE'][0],j=conn_dict['IE'][1])
        S_IE.w = weight_dict['IE']
        S_IE.delay = delay_dict['IE']
        
        # I -> I
        S_II = b2.Synapses(G_I, G_I, model='w : ampere', on_pre='s -= w', dt=dt)
        S_II.connect(i=conn_dict['II'][0],j=conn_dict['II'][1])
        S_II.w = weight_dict['II']
        S_II.delay = delay_dict['II']
        
        # I -> E
        S_EI = b2.Synapses(G_I, G_E, model='w : ampere', on_pre='s -= w', dt=dt)
        S_EI.connect(i=conn_dict['EI'][0],j=conn_dict['EI'][1])
        S_EI.w = weight_dict['EI']
        S_EI.delay = delay_dict['EI']
        
        if ic_rec == 'VC':
            # E -> IC
            S_ICE = b2.Synapses(G_E, G_IC, model='w : ampere', on_pre='s += w', dt=dt)
            print(conn_dict['ICE'][0], conn_dict['ICE'][1])
            S_ICE.connect(i=conn_dict['ICE'][0],j=conn_dict['ICE'][1])
            S_ICE.w = weight_dict['ICE']
            S_ICE.delay = delay_dict['ICE']
            # I -> IC
            S_ICI = b2.Synapses(G_I, G_IC, model='w : ampere', on_pre='s -= w', dt=dt)
            S_ICI.connect(i=conn_dict['ICI'][0],j=conn_dict['ICI'][1])
            S_ICI.w = weight_dict['ICI']
            S_ICI.delay = delay_dict['ICI']
            
        
        ################ Set brian simulation and run ####################
        
        # Monitors EC activity
        M_E = b2.SpikeMonitor(G_E)
        M_I = b2.SpikeMonitor(G_I)
        # Monitors IC activity
        if not only_ec:
            if ic_rec == 'VC':
                M_IC = b2.StateMonitor(G_IC, 'Im', record=True)
            else:
                M_Ev = b2.StateMonitor(G_E[:5], 'v', record=True)
                M_Iv = b2.StateMonitor(G_I[:5], 'v', record=True)
        # Runs simulation
        b2.run(T * b2.second, report='text')
        
        ################ Save brian simulation ####################
        EC_dict = {}
        times = numpy.concatenate([numpy.array(M_E.t), numpy.array(M_I.t)])
        ids = numpy.concatenate([numpy.array(M_E.i), numpy.array(M_I.i) + self.N_E])
        sort_idx = numpy.argsort(times)
        EC_dict['times'] = times[sort_idx]
        EC_dict['ids'] = ids[sort_idx]
        times_X = numpy.concatenate([numpy.array(times_brian_Xe), numpy.array(times_brian_Xi)])
        ids_X = numpy.concatenate([ids_brian_Xe, ids_brian_Xi + N_Xe])
        sort_idx_X = numpy.argsort(times_X)
        EC_dict['times_X'] = times_X[sort_idx_X]
        EC_dict['ids_X'] = ids_X[sort_idx_X]
        EC_dict['pre_syn'] = numpy.concatenate([conn_dict['EE'][0], conn_dict['IE'][0], conn_dict['II'][0] + self.N_E, conn_dict['EI'][0] + self.N_E])
        EC_dict['post_syn'] = numpy.concatenate([conn_dict['EE'][1], conn_dict['IE'][1] + self.N_E, conn_dict['II'][1] + self.N_E, conn_dict['EI'][1]])
        if ic_rec == 'VC':
            EC_dict['pre_syn_IC'] = numpy.concatenate([conn_dict['ICE'][0], conn_dict['ICI'][0] + self.N_E])
            EC_dict['post_syn_IC'] = numpy.concatenate([conn_dict['ICE'][1], conn_dict['ICI'][1]])
            
        EC_dict['type_syn'] = numpy.concatenate([numpy.ones(len(conn_dict['EE'][1])), numpy.ones(len(conn_dict['IE'][1])),
                                                       -numpy.ones(len(conn_dict['II'][1])),
                                                       -numpy.ones(len(conn_dict['EI'][1]))])

        EC_dict['weights_syn'] = numpy.concatenate([weight_dict['EE'], weight_dict['IE'], weight_dict['II'], weight_dict['EI']])
        EC_dict['delay_syn'] = numpy.concatenate([delay_dict['EE'], delay_dict['IE'], delay_dict['II'], delay_dict['EI']])
        EC_dict['pos_unit'] = numpy.vstack([pos_E, pos_I])
        EC_dict['con_prob'] = self.p_con
        EC_dict['mu_noise'] = mu_noise
        EC_dict['std_noise'] = std_noise
        type_unit = numpy.ones(self.N_E + self.N_I)
        type_unit[self.N_E:] = -1
        EC_dict['type_unit'] = type_unit
        EC_dict['syn_lim'] = (self.min_syn, self.max_syn)
        # numpy.savez(sorted_path + 'simulation_spike_connectivity_%d_%s.npz' %(chip_id, experiment_name), **spk_conn_dict)
        
        numpy.savez('%sec_data_%s.npz' %(save_path, name), **EC_dict)
        #  intra cellular
        if not only_ec:
            if ic_rec == 'VC':
                IC_dict = {}
                IC_dict['Im'] = numpy.array(M_IC.Im[:,numpy.where(numpy.array(M_IC.t) < 600)[0]])
                IC_dict['t'] = numpy.array(M_IC.t[numpy.where(numpy.array(M_IC.t) < 600)[0]])
                #numpy.savez('%sic_data_%s_vc.npz' %(save_path, name), **IC_dict)     
            else:
                IC_dict = {}
                IC_dict['E_v'] = numpy.array(M_Ev.v[:,numpy.where(numpy.array(M_Ev.t) < 600)[0]])
                IC_dict['t'] = numpy.array(M_Ev.t[numpy.where(numpy.array(M_Ev.t) < 600)[0]])
                IC_dict['I_v'] = numpy.array(M_Iv.v[:,numpy.where(numpy.array(M_Ev.t) < 600)[0]])
                # ic_group.create_dataset('t', data=M_Ev.t)
                # numpy.savez(sorted_path + 'simulation_spike_connectivity_IC_%d_%s.npz' %(chip_id, experiment_name), **IC_dict)
                #numpy.savez('%sic_data_%s.npz' %(save_path, name), **IC_dict)     
            return EC_dict, IC_dict
        else:
            return EC_dict

class RenSimulationNoAdaptation:
    
    def __init__(self, N: int=300, EI_ratio: float=.5, p_con: float=.05, p_con_X: float=.1, min_syn: float=.05, max_syn: float=.4):
        self.N = N
        self.EI_ratio = EI_ratio
        self.N_E = int(self.N * self.EI_ratio)
        self.N_I = self.N - self.N_E
        self.neuron_model_params()
        self.set_simulation_params()
        self.p_con = p_con
        self.p_con_X = p_con_X
        self.min_syn = min_syn
        self.max_syn = max_syn
        
    def set_simulation_params(self):
        self.dt = .05 * b2.ms
        
        
    def neuron_model_params(self):
        # %% Neuron model parameters
        self.neuron_params = {}
        self.neuron_params['V_th'] = -50.*b2.mV
        self.neuron_params['tau_m'] = 20. * b2.ms
        self.neuron_params['R_m'] = 40.*b2.Mohm
        self.neuron_params['g_leak'] = .25*b2.uS
        self.neuron_params['V_rest'] = -65.*b2.mV
        self.neuron_params['V_c'] = -55.*b2.mV

        #self.neuron_params['g_AHP'] = 0.15*b2.uS # Check
        #self.neuron_params['V_AHP'] = -80.*b2.mV
        #self.neuron_params['tau_Ca2'] = 100.*b2.ms
        #self.neuron_params['alpha'] = .2
        self.neuron_params['tau_syn'] = 1. * b2.ms
        self.neuron_params['tau_noise'] = .5 * b2.ms
        
    def run_simulation(self, T: float, times_X: numpy.array, ids_X: numpy.array, pos_X: numpy.array, save_path: str='data/synthetic_data/', name: str='xyz', mu_noise: float=3.5, std_noise: float=1.5, 
                       only_ec=False, ic_rec='VC'):
        
        ################ Setup input population ####################
        
        set_ids_X = numpy.unique(ids_X)
        # Divide into exc. and inh. input
        N_X = len(set_ids_X)
        N_Xe = int(N_X * self.EI_ratio)
        N_Xi = N_X - N_Xe
        numpy.random.shuffle(set_ids_X)
        set_ids_Xe = set_ids_X[:N_Xe]
        set_ids_Xi = set_ids_X[N_Xe:]
        
        # Make spike times for exc. population brian conform
        idx_Xe = numpy.where(numpy.isin(ids_X, set_ids_Xe))[0]
        times_Xe = times_X[idx_Xe]
        ids_Xe = ids_X[idx_Xe]
        ids_brian_Xe = []
        times_brian_Xe = []
        pos_Xe = numpy.zeros((N_Xe, 2))
        for iunit, unit_id in enumerate(set_ids_Xe):
            times_unit = times_Xe[ids_Xe==unit_id]
            # deletes ISIs that are too short
            invalid_times = numpy.where(numpy.diff(times_unit) < (self.dt / b2.second))[0] + 1
            times_unit = numpy.delete(times_unit, invalid_times)
            times_brian_Xe.append(times_unit)
            ids_brian_Xe.append(iunit * numpy.ones(len(times_unit), dtype=int))
            pos_Xe[iunit] = pos_X[unit_id==pos_X[:,0],1:]
        pos_Xe = pos_Xe * b2.umeter
        times_brian_Xe = numpy.concatenate(times_brian_Xe)
        ids_brian_Xe = numpy.concatenate(ids_brian_Xe)
        sort_idx_Xe = numpy.argsort(times_brian_Xe)
        times_brian_Xe = times_brian_Xe[sort_idx_Xe]
        ids_brian_Xe = ids_brian_Xe[sort_idx_Xe]
        ids_brian_Xe = ids_brian_Xe[times_brian_Xe < T]
        times_brian_Xe = times_brian_Xe[times_brian_Xe < T] * b2.second
        
        # Make spike times for exc. population brian conform
        idx_Xi = numpy.where(numpy.isin(ids_X, set_ids_Xi))[0]
        times_Xi = times_X[idx_Xi]
        ids_Xi = ids_X[idx_Xi]
        ids_brian_Xi = []
        times_brian_Xi = []
        pos_Xi = numpy.zeros((N_Xi, 2))
        for iunit, unit_id in enumerate(set_ids_Xi):
            times_unit = times_Xi[ids_Xi==unit_id]
            # deletes ISIs that are too short
            invalid_times = numpy.where(numpy.diff(times_unit) < (self.dt / b2.second))[0] + 1
            times_unit = numpy.delete(times_unit, invalid_times)
            times_brian_Xi.append(times_unit)
            ids_brian_Xi.append(iunit * numpy.ones(len(times_unit), dtype=int))
            pos_Xi[iunit] = pos_X[unit_id==pos_X[:,0],1:]
        pos_Xi = pos_Xi * b2.umeter
        times_brian_Xi = numpy.concatenate(times_brian_Xi)
        ids_brian_Xi = numpy.concatenate(ids_brian_Xi)
        sort_idx_Xi = numpy.argsort(times_brian_Xi)
        times_brian_Xi = times_brian_Xi[sort_idx_Xi]
        ids_brian_Xi = ids_brian_Xi[sort_idx_Xi]
        ids_brian_Xi = ids_brian_Xi[times_brian_Xi < T]
        times_brian_Xi = times_brian_Xi[times_brian_Xi < T] * b2.second
        
        # Setup input populations
        G_Xe = b2.SpikeGeneratorGroup(N=N_Xe, indices=ids_brian_Xe, times=times_brian_Xe, dt=self.dt)
        G_Xi = b2.SpikeGeneratorGroup(N=N_Xi, indices=ids_brian_Xi, times=times_brian_Xi, dt=self.dt)
        
        ################ Setup I&F populations ####################
        
        
        # Read out neuron model parameters
        V_th = self.neuron_params['V_th']
        V_c = self.neuron_params['V_c']
        R_m = self.neuron_params['R_m']
        tau_m = self.neuron_params['tau_m']
        g_leak = self.neuron_params['g_leak']
        V_rest = self.neuron_params['V_rest']
        #g_AHP = self.neuron_params['g_AHP']
        #V_AHP = self.neuron_params['V_AHP']
        #tau_Ca2 = self.neuron_params['tau_Ca2']
        #alpha = self.neuron_params['alpha']
        tau_syn = self.neuron_params['tau_syn']
        tau_noise = self.neuron_params['tau_noise']
        mu_xi = mu_noise * b2.nA
        sigma_xi = std_noise * b2.nA / b2.sqrt(b2.ms)
        dt = self.dt
        # Create exc. population
        eqs_E = b2.Equations('''dv/dt = (-(v - V_rest) + (x + mu_xi + I_noise) * R_m)/tau_m: volt
                                  dI_noise / dt = -I_noise / tau_noise + sigma_xi * xi_e: amp
                                  dx/dt= (s-x)/tau_syn : amp
                                  ds/dt= -s/tau_syn : amp
                                 ''')
        G_E = b2.NeuronGroup(self.N_E, eqs_E, threshold='v>V_th', reset='v=V_rest', method='euler', dt=dt)
        initial_values = {'v': (1.+.1 * numpy.random.randn(self.N_E)) * V_rest}
        G_E.set_states(initial_values)
        
        # Create inh. population
        eqs_I = b2.Equations('''dv/dt = (-(v - V_rest) + (x + mu_xi + I_noise) * R_m)/tau_m : volt
                                  dI_noise / dt = - I_noise / tau_noise + sigma_xi * xi_i: amp
                                  dx/dt= (s-x)/tau_syn : amp
                                  ds/dt= -s/tau_syn : amp
                                 ''')
        #
        G_I = b2.NeuronGroup(self.N_I, eqs_I, threshold='v>V_th', reset='v=V_rest', method='euler', dt=dt)
        initial_values = {'v':(1+.1 * numpy.random.randn(self.N_I)) * V_rest}
        G_I.set_states(initial_values)
        
        if ic_rec == 'VC':
            eqs_IC = b2.Equations('''Im = (-(V_c - V_rest)/R_m + x + mu_xi + I_noise) : amp
                                      dI_noise / dt = - I_noise / tau_noise + sigma_xi * xi_v : amp
                                      dx/dt= (s-x)/tau_syn : amp
                                      ds/dt= -s/tau_syn : amp
                                     ''')
            N_IC = 10
            initial_values = {'Im': numpy.zeros(N_IC)}
            G_IC = b2.NeuronGroup(10, eqs_IC, method='euler', dt=dt)
            
        
        # Get positions
        min_x, max_x = numpy.amin(pos_X[:,1]), numpy.amax(pos_X[:,1])
        min_y, max_y = numpy.amin(pos_X[:,2]), numpy.amax(pos_X[:,2])
        pos_E = numpy.random.rand(self.N_E, 2)
        pos_E[:,0] = (max_x - min_x) * pos_E[:,0] + min_x
        pos_E[:,1] = (max_y - min_y) * pos_E[:,1] + min_y
        pos_E = pos_E * b2.umeter
        pos_I = numpy.random.rand(self.N_I, 2)
        pos_I[:,0] = (max_x - min_x) * pos_I[:,0] + min_x
        pos_I[:,1] = (max_y - min_y) * pos_I[:,1] + min_y
        pos_I = pos_I * b2.umeter
        if ic_rec == 'VC':
            pos_IC = numpy.random.rand(N_IC, 2)
            pos_IC[:,0] = (max_x - min_x) * pos_IC[:,0] + min_x
            pos_IC[:,1] = (max_y - min_y) * pos_IC[:,1] + min_y
            pos_IC = pos_IC * b2.umeter
            
        
        ################ Connect populations ####################
        
        # Compute distances
        d_EXe = numpy.sqrt(numpy.sum((pos_Xe[:,None] - pos_E[None]) ** 2, axis=2))
        d_IXe = numpy.sqrt(numpy.sum((pos_Xe[:,None] - pos_I[None]) ** 2, axis=2))
        d_EXi = numpy.sqrt(numpy.sum((pos_Xi[:,None] - pos_E[None]) ** 2, axis=2))
        d_IXi = numpy.sqrt(numpy.sum((pos_Xi[:,None] - pos_I[None]) ** 2, axis=2))
        d_EE = numpy.sqrt(numpy.sum((pos_E[:,None] - pos_E[None]) ** 2, axis=2))
        d_II = numpy.sqrt(numpy.sum((pos_I[:,None] - pos_I[None]) ** 2, axis=2))
        d_IE = numpy.sqrt(numpy.sum((pos_E[:,None] - pos_I[None]) ** 2, axis=2))
        
        if ic_rec == 'VC':
            d_ICE = numpy.sqrt(numpy.sum((pos_E[:,None] - pos_IC[None]) ** 2, axis=2))
            d_ICI = numpy.sqrt(numpy.sum((pos_I[:,None] - pos_IC[None]) ** 2, axis=2))
            
        
        #  Connect randomly
        conn_dict = {}
        conn_dict['EXe'] = numpy.where(numpy.random.rand(N_Xe, self.N_E) < self.p_con_X)
        conn_dict['EXi'] = numpy.where(numpy.random.rand(N_Xi, self.N_E) < self.p_con_X)
        conn_dict['IXe'] = numpy.where(numpy.random.rand(N_Xe, self.N_I) < self.p_con_X)
        conn_dict['IXi'] = numpy.where(numpy.random.rand(N_Xi, self.N_I) < self.p_con_X)
        rand_nums = numpy.random.rand(self.N_E, self.N_E)
        diag_idx = numpy.diag_indices(self.N_E)
        rand_nums[diag_idx] = 1.
        conn_dict['EE'] = numpy.where(rand_nums < self.p_con)
        conn_dict['IE'] = numpy.where(numpy.random.rand(self.N_E, self.N_I) < self.p_con)
        rand_nums = numpy.random.rand(self.N_I, self.N_I)
        diag_idx = numpy.diag_indices(self.N_I)
        rand_nums[diag_idx] = 1.
        conn_dict['II'] = numpy.where(rand_nums < self.p_con)
        conn_dict['EI'] = numpy.where(numpy.random.rand(self.N_I, self.N_E) < self.p_con)
        if ic_rec == 'VC':
            rand_nums = numpy.random.rand(self.N_E, N_IC)
            conn_dict['ICE'] = numpy.where(rand_nums < self.p_con)
            rand_nums = numpy.random.rand(self.N_I, N_IC)
            conn_dict['ICI'] = numpy.where(rand_nums < self.p_con)
        
        # Set delays based on distances
        con_velocity = (.5 + .5*numpy.random.rand(self.N + N_X)) * b2.meter / b2.second
        delay_dict = {}
        delay_dict['EXe'] = d_EXe[conn_dict['EXe'][0], conn_dict['EXe'][1]] / con_velocity[conn_dict['EXe'][1]]
        delay_dict['IXe'] = d_IXe[conn_dict['IXe'][0], conn_dict['IXe'][1]] / con_velocity[conn_dict['IXe'][1]]
        delay_dict['EXi'] = d_EXi[conn_dict['EXi'][0], conn_dict['EXi'][1]] / con_velocity[conn_dict['EXi'][1] + N_Xe]
        delay_dict['IXi'] = d_IXi[conn_dict['IXi'][0], conn_dict['IXi'][1]] / con_velocity[conn_dict['IXi'][1] + N_Xe]
        delay_dict['EE'] = d_EE[conn_dict['EE'][0], conn_dict['EE'][1]] / con_velocity[conn_dict['EE'][1] + N_X]
        delay_dict['IE'] = d_IE[conn_dict['IE'][0], conn_dict['IE'][1]] / con_velocity[conn_dict['IE'][1] + N_X]
        delay_dict['II'] = d_II[conn_dict['II'][0], conn_dict['II'][1]] / con_velocity[conn_dict['II'][1] + N_X + self.N_E]
        delay_dict['EI'] = d_IE[conn_dict['EI'][1], conn_dict['EI'][0]] / con_velocity[conn_dict['EI'][1] + N_X + self.N_I]
        if ic_rec == 'VC':
            delay_dict['ICE'] = d_ICE[conn_dict['ICE'][0], conn_dict['ICE'][1]] / con_velocity[conn_dict['ICE'][1] + N_X]
            delay_dict['ICI'] = d_ICI[conn_dict['ICI'][0], conn_dict['ICI'][1]] / con_velocity[conn_dict['ICI'][1] + N_X + self.N_E]
        
        # Set weights randomly
        weight_dict = {}
        conn_pops = ['EXe', 'IXe', 'EXi', 'IXi', 'EE', 'IE', 'II', 'EI']
        if ic_rec == 'VC':
            conn_pops += ['ICE', 'ICI']
        for conn_pop in conn_pops:
            rand_weights = numpy.random.lognormal(-2.5,.5, len(conn_dict[conn_pop][0]))
            rand_weights[rand_weights < self.min_syn] = self.min_syn
            rand_weights[rand_weights > self.max_syn] = self.max_syn
            weight_dict[conn_pop] = numpy.e * rand_weights * b2.nA
        
        # Setup brian synaptic structure
        
        # Xe -> E
        S_E_Xe = b2.Synapses(G_Xe, G_E, model='w : ampere', on_pre='s += w', dt=dt)
        S_E_Xe.connect(i=conn_dict['EXe'][0],j=conn_dict['EXe'][1])
        S_E_Xe.w = weight_dict['EXe']
        S_E_Xe.delay = delay_dict['EXe']
        
        # Xi -> E
        S_E_Xi = b2.Synapses(G_Xi, G_E, model='w : ampere', on_pre='s -= w', dt=dt)
        S_E_Xi.connect(i=conn_dict['EXi'][0],j=conn_dict['EXi'][1])
        S_E_Xi.w = weight_dict['EXi']
        S_E_Xi.delay = delay_dict['EXi']
        
        # Xe -> I
        S_I_Xe = b2.Synapses(G_Xe, G_I, model='w : ampere', on_pre='s += w', dt=dt)
        S_I_Xe.connect(i=conn_dict['IXe'][0],j=conn_dict['IXe'][1])
        S_I_Xe.w = weight_dict['IXe']
        S_I_Xe.delay = delay_dict['IXe']
        
        # Xi -> I
        S_I_Xi = b2.Synapses(G_Xi, G_I, model='w : ampere', on_pre='s -= w', dt=dt)
        S_I_Xi.connect(i=conn_dict['IXi'][0],j=conn_dict['IXi'][1])
        S_I_Xi.w = weight_dict['IXi']
        S_I_Xi.delay = delay_dict['IXi']
        
        # E -> E
        S_EE = b2.Synapses(G_E, G_E, model='w : ampere', on_pre='s += w', dt=dt)
        S_EE.connect(i=conn_dict['EE'][0],j=conn_dict['EE'][1])
        S_EE.w = weight_dict['EE']
        S_EE.delay = delay_dict['EE']
        
        # E -> I
        S_IE = b2.Synapses(G_E, G_I, model='w : ampere', on_pre='s += w', dt=dt)
        S_IE.connect(i=conn_dict['IE'][0],j=conn_dict['IE'][1])
        S_IE.w = weight_dict['IE']
        S_IE.delay = delay_dict['IE']
        
        # I -> I
        S_II = b2.Synapses(G_I, G_I, model='w : ampere', on_pre='s -= w', dt=dt)
        S_II.connect(i=conn_dict['II'][0],j=conn_dict['II'][1])
        S_II.w = weight_dict['II']
        S_II.delay = delay_dict['II']
        
        # I -> E
        S_EI = b2.Synapses(G_I, G_E, model='w : ampere', on_pre='s -= w', dt=dt)
        S_EI.connect(i=conn_dict['EI'][0],j=conn_dict['EI'][1])
        S_EI.w = weight_dict['EI']
        S_EI.delay = delay_dict['EI']
        
        if ic_rec == 'VC':
            # E -> IC
            S_ICE = b2.Synapses(G_E, G_IC, model='w : ampere', on_pre='s += w', dt=dt)
            print(conn_dict['ICE'][0], conn_dict['ICE'][1])
            S_ICE.connect(i=conn_dict['ICE'][0],j=conn_dict['ICE'][1])
            S_ICE.w = weight_dict['ICE']
            S_ICE.delay = delay_dict['ICE']
            # I -> IC
            S_ICI = b2.Synapses(G_I, G_IC, model='w : ampere', on_pre='s -= w', dt=dt)
            S_ICI.connect(i=conn_dict['ICI'][0],j=conn_dict['ICI'][1])
            S_ICI.w = weight_dict['ICI']
            S_ICI.delay = delay_dict['ICI']
            
        
        ################ Set brian simulation and run ####################
        
        # Monitors EC activity
        M_E = b2.SpikeMonitor(G_E)
        M_I = b2.SpikeMonitor(G_I)
        # Monitors IC activity
        if not only_ec:
            if ic_rec == 'VC':
                M_IC = b2.StateMonitor(G_IC, 'Im', record=True)
            else:
                M_Ev = b2.StateMonitor(G_E[:5], 'v', record=True)
                M_Iv = b2.StateMonitor(G_I[:5], 'v', record=True)
        # Runs simulation
        b2.run(T * b2.second, report='text')
        
        ################ Save brian simulation ####################
        EC_dict = {}
        times = numpy.concatenate([numpy.array(M_E.t), numpy.array(M_I.t)])
        ids = numpy.concatenate([numpy.array(M_E.i), numpy.array(M_I.i) + self.N_E])
        sort_idx = numpy.argsort(times)
        EC_dict['times'] = times[sort_idx]
        EC_dict['ids'] = ids[sort_idx]
        times_X = numpy.concatenate([numpy.array(times_brian_Xe), numpy.array(times_brian_Xi)])
        ids_X = numpy.concatenate([ids_brian_Xe, ids_brian_Xi + N_Xe])
        sort_idx_X = numpy.argsort(times_X)
        EC_dict['times_X'] = times_X[sort_idx_X]
        EC_dict['ids_X'] = ids_X[sort_idx_X]
        EC_dict['pre_syn'] = numpy.concatenate([conn_dict['EE'][0], conn_dict['IE'][0], conn_dict['II'][0] + self.N_E, conn_dict['EI'][0] + self.N_E])
        EC_dict['post_syn'] = numpy.concatenate([conn_dict['EE'][1], conn_dict['IE'][1] + self.N_E, conn_dict['II'][1] + self.N_E, conn_dict['EI'][1]])
        if ic_rec == 'VC':
            EC_dict['pre_syn_IC'] = numpy.concatenate([conn_dict['ICE'][0], conn_dict['ICI'][0] + self.N_E])
            EC_dict['post_syn_IC'] = numpy.concatenate([conn_dict['ICE'][1], conn_dict['ICI'][1]])
            
        EC_dict['type_syn'] = numpy.concatenate([numpy.ones(len(conn_dict['EE'][1])), numpy.ones(len(conn_dict['IE'][1])),
                                                       -numpy.ones(len(conn_dict['II'][1])),
                                                       -numpy.ones(len(conn_dict['EI'][1]))])

        EC_dict['weights_syn'] = numpy.concatenate([weight_dict['EE'], weight_dict['IE'], weight_dict['II'], weight_dict['EI']])
        EC_dict['delay_syn'] = numpy.concatenate([delay_dict['EE'], delay_dict['IE'], delay_dict['II'], delay_dict['EI']])
        EC_dict['pos_unit'] = numpy.vstack([pos_E, pos_I])
        EC_dict['con_prob'] = self.p_con
        EC_dict['mu_noise'] = mu_noise
        EC_dict['std_noise'] = std_noise
        type_unit = numpy.ones(self.N_E + self.N_I)
        type_unit[self.N_E:] = -1
        EC_dict['type_unit'] = type_unit
        EC_dict['syn_lim'] = (self.min_syn, self.max_syn)
        # numpy.savez(sorted_path + 'simulation_spike_connectivity_%d_%s.npz' %(chip_id, experiment_name), **spk_conn_dict)
        
        numpy.savez('%sec_data_%s.npz' %(save_path, name), **EC_dict)
        #  intra cellular
        if not only_ec:
            if ic_rec == 'VC':
                IC_dict = {}
                IC_dict['Im'] = numpy.array(M_IC.Im[:,numpy.where(numpy.array(M_IC.t) < 600)[0]])
                IC_dict['t'] = numpy.array(M_IC.t[numpy.where(numpy.array(M_IC.t) < 600)[0]])
                #numpy.savez('%sic_data_%s_vc.npz' %(save_path, name), **IC_dict)     
            else:
                IC_dict = {}
                IC_dict['E_v'] = numpy.array(M_Ev.v[:,numpy.where(numpy.array(M_Ev.t) < 600)[0]])
                IC_dict['t'] = numpy.array(M_Ev.t[numpy.where(numpy.array(M_Ev.t) < 600)[0]])
                IC_dict['I_v'] = numpy.array(M_Iv.v[:,numpy.where(numpy.array(M_Ev.t) < 600)[0]])
                # ic_group.create_dataset('t', data=M_Ev.t)
                # numpy.savez(sorted_path + 'simulation_spike_connectivity_IC_%d_%s.npz' %(chip_id, experiment_name), **IC_dict)
                #numpy.savez('%sic_data_%s.npz' %(save_path, name), **IC_dict)     
            return EC_dict, IC_dict
        else:
            return EC_dict

        
        
class SpatialRenSimulation:
    
    def __init__(self, N: int=300, EI_ratio: float=.5, p_0: float=.2, tau_x: float=1000):
        self.N = N
        self.EI_ratio = EI_ratio
        self.N_E = int(self.N * self.EI_ratio)
        self.N_I = self.N - self.N_E
        self.neuron_model_params()
        self.set_simulation_params()
        self.p_0 = p_0
        self.tau_x = tau_x * b2.umeter
        
    def set_simulation_params(self):
        self.dt = .05 * b2.ms
        
        
    def neuron_model_params(self):
        # %% Neuron model parameters
        self.neuron_params = {}
        self.neuron_params['V_th'] = -50.*b2.mV
        self.neuron_params['tau_m'] = 20. * b2.ms
        self.neuron_params['R_m'] = 40.*b2.Mohm
        self.neuron_params['g_leak'] = .25*b2.uS
        self.neuron_params['V_rest'] = -65.*b2.mV
        self.neuron_params['V_c'] = -55.*b2.mV

        self.neuron_params['g_AHP'] = 0.15*b2.uS # Check
        self.neuron_params['V_AHP'] = -80.*b2.mV
        self.neuron_params['tau_Ca2'] = 100.*b2.ms
        self.neuron_params['alpha'] = .2
        self.neuron_params['tau_syn'] = 1. * b2.ms
        self.neuron_params['tau_noise'] = .5 * b2.ms
        
        
    def run_simulation(self, T: float, times_X: numpy.array, ids_X: numpy.array, pos_X: numpy.array, save_path: str='data/synthetic_data/', name: str='xyz', mu_noise: float=3.5, std_noise: float=1.5):
        
        ################ Setup input population ####################
        
        set_ids_X = numpy.unique(ids_X)
        # Divide into exc. and inh. input
        N_X = len(set_ids_X)
        N_Xe = int(N_X * self.EI_ratio)
        N_Xi = N_X - N_Xe
        numpy.random.shuffle(set_ids_X)
        set_ids_Xe = set_ids_X[:N_Xe]
        set_ids_Xi = set_ids_X[N_Xe:]
        
        # Make spike times for exc. population brian conform
        idx_Xe = numpy.where(numpy.isin(ids_X, set_ids_Xe))[0]
        times_Xe = times_X[idx_Xe]
        ids_Xe = ids_X[idx_Xe]
        ids_brian_Xe = []
        times_brian_Xe = []
        pos_Xe = numpy.zeros((N_Xe, 2))
        for iunit, unit_id in enumerate(set_ids_Xe):
            times_unit = times_Xe[ids_Xe==unit_id]
            # deletes ISIs that are too short
            invalid_times = numpy.where(numpy.diff(times_unit) < (self.dt / b2.second))[0] + 1
            times_unit = numpy.delete(times_unit, invalid_times)
            times_brian_Xe.append(times_unit)
            ids_brian_Xe.append(iunit * numpy.ones(len(times_unit), dtype=int))
            pos_Xe[iunit] = pos_X[unit_id==pos_X[:,0],1:]
        pos_Xe = pos_Xe * b2.umeter
        times_brian_Xe = numpy.concatenate(times_brian_Xe)
        ids_brian_Xe = numpy.concatenate(ids_brian_Xe)
        sort_idx_Xe = numpy.argsort(times_brian_Xe)
        times_brian_Xe = times_brian_Xe[sort_idx_Xe]
        ids_brian_Xe = ids_brian_Xe[sort_idx_Xe]
        ids_brian_Xe = ids_brian_Xe[times_brian_Xe < T]
        times_brian_Xe = times_brian_Xe[times_brian_Xe < T] * b2.second
        
        # Make spike times for exc. population brian conform
        idx_Xi = numpy.where(numpy.isin(ids_X, set_ids_Xi))[0]
        times_Xi = times_X[idx_Xi]
        ids_Xi = ids_X[idx_Xi]
        ids_brian_Xi = []
        times_brian_Xi = []
        pos_Xi = numpy.zeros((N_Xi, 2))
        for iunit, unit_id in enumerate(set_ids_Xi):
            times_unit = times_Xi[ids_Xi==unit_id]
            # deletes ISIs that are too short
            invalid_times = numpy.where(numpy.diff(times_unit) < (self.dt / b2.second))[0] + 1
            times_unit = numpy.delete(times_unit, invalid_times)
            times_brian_Xi.append(times_unit)
            ids_brian_Xi.append(iunit * numpy.ones(len(times_unit), dtype=int))
            pos_Xi[iunit] = pos_X[unit_id==pos_X[:,0],1:]
        pos_Xi = pos_Xi * b2.umeter
        times_brian_Xi = numpy.concatenate(times_brian_Xi)
        ids_brian_Xi = numpy.concatenate(ids_brian_Xi)
        sort_idx_Xi = numpy.argsort(times_brian_Xi)
        times_brian_Xi = times_brian_Xi[sort_idx_Xi]
        ids_brian_Xi = ids_brian_Xi[sort_idx_Xi]
        ids_brian_Xi = ids_brian_Xi[times_brian_Xi < T]
        times_brian_Xi = times_brian_Xi[times_brian_Xi < T] * b2.second
        
        # Setup input populations
        G_Xe = b2.SpikeGeneratorGroup(N=N_Xe, indices=ids_brian_Xe, times=times_brian_Xe, dt=self.dt)
        G_Xi = b2.SpikeGeneratorGroup(N=N_Xi, indices=ids_brian_Xi, times=times_brian_Xi, dt=self.dt)
        
        ################ Setup I&F populations ####################
        
        
        # Read out neuron model parameters
        V_th = self.neuron_params['V_th']
        V_c = self.neuron_params['V_c']
        R_m = self.neuron_params['R_m']
        tau_m = self.neuron_params['tau_m']
        g_leak = self.neuron_params['g_leak']
        V_rest = self.neuron_params['V_rest']
        g_AHP = self.neuron_params['g_AHP']
        V_AHP = self.neuron_params['V_AHP']
        tau_Ca2 = self.neuron_params['tau_Ca2']
        alpha = self.neuron_params['alpha']
        tau_syn = self.neuron_params['tau_syn']
        tau_noise = self.neuron_params['tau_noise']
        mu_xi = mu_noise * b2.nA
        sigma_xi = std_noise * b2.nA / b2.sqrt(b2.ms)
        dt = self.dt
        # Create exc. population
        eqs_E = b2.Equations('''dv/dt = (-(v - V_rest) - g_AHP * Ca2 *  (v - V_AHP) * R_m + (x + mu_xi + I_noise) * R_m)/tau_m: volt
                                  dI_noise / dt = -I_noise / tau_noise + sigma_xi * xi_e: amp
                                  dCa2/dt = - Ca2 / tau_Ca2 : 1
                                  dx/dt= (s-x)/tau_syn : amp
                                  ds/dt= -s/tau_syn : amp
                                 ''')
        G_E = b2.NeuronGroup(self.N_E, eqs_E, threshold='v>V_th', reset='v=V_rest; Ca2+=alpha', method='euler', dt=dt)
        initial_values = {'v': (1.+.1 * numpy.random.randn(self.N_E)) * V_rest, 'Ca2': numpy.zeros(self.N_E)}
        G_E.set_states(initial_values)
        
        # Create inh. population
        eqs_I = b2.Equations('''dv/dt = (-(v - V_rest) - g_AHP * Ca2 *  (v - V_AHP) * R_m + (x + mu_xi + I_noise) * R_m)/tau_m : volt
                                  dI_noise / dt = - I_noise / tau_noise + sigma_xi * xi_i: amp
                                  dCa2/dt = - Ca2 / tau_Ca2 : 1
                                  dx/dt= (s-x)/tau_syn : amp
                                  ds/dt= -s/tau_syn : amp
                                 ''')
        #
        G_I = b2.NeuronGroup(self.N_I, eqs_I, threshold='v>V_th', reset='v=V_rest; Ca2+=alpha', method='euler', dt=dt)
        initial_values = {'v':(1+.1 * numpy.random.randn(self.N_I)) * V_rest, 'Ca2': numpy.zeros(self.N_I)}
        G_I.set_states(initial_values)
        
        # Get positions
        min_x, max_x = numpy.amin(pos_X[:,1]), numpy.amax(pos_X[:,1])
        min_y, max_y = numpy.amin(pos_X[:,2]), numpy.amax(pos_X[:,2])
        pos_E = numpy.random.rand(self.N_E, 2)
        pos_E[:,0] = (max_x - min_x) * pos_E[:,0] + min_x
        pos_E[:,1] = (max_y - min_y) * pos_E[:,1] + min_y
        pos_E = pos_E * b2.umeter
        pos_I = numpy.random.rand(self.N_I, 2)
        pos_I[:,0] = (max_x - min_x) * pos_I[:,0] + min_x
        pos_I[:,1] = (max_y - min_y) * pos_I[:,1] + min_y
        pos_I = pos_I * b2.umeter
        
        ################ Connect populations ####################
        
        # Compute distances
        d_EXe = numpy.sqrt(numpy.sum((pos_Xe[:,None] - pos_E[None]) ** 2, axis=2))
        d_IXe = numpy.sqrt(numpy.sum((pos_Xe[:,None] - pos_I[None]) ** 2, axis=2))
        d_EXi = numpy.sqrt(numpy.sum((pos_Xi[:,None] - pos_E[None]) ** 2, axis=2))
        d_IXi = numpy.sqrt(numpy.sum((pos_Xi[:,None] - pos_I[None]) ** 2, axis=2))
        d_EE = numpy.sqrt(numpy.sum((pos_E[:,None] - pos_E[None]) ** 2, axis=2))
        d_II = numpy.sqrt(numpy.sum((pos_I[:,None] - pos_I[None]) ** 2, axis=2))
        d_IE = numpy.sqrt(numpy.sum((pos_E[:,None] - pos_I[None]) ** 2, axis=2))
        
        #  Connect randomly
        conn_dict = {}
        p_con = lambda delta_x: self.p_0 * numpy.exp(- .5 * delta_x ** 2 / self.tau_x ** 2)
        conn_dict['EXe'] = numpy.where(numpy.random.rand(N_Xe, self.N_E) < p_con(d_EXe))
        conn_dict['EXi'] = numpy.where(numpy.random.rand(N_Xi, self.N_E) < p_con(d_EXi))
        conn_dict['IXe'] = numpy.where(numpy.random.rand(N_Xe, self.N_I) < p_con(d_IXe))
        conn_dict['IXi'] = numpy.where(numpy.random.rand(N_Xi, self.N_I) < p_con(d_IXi))
        rand_nums = numpy.random.rand(self.N_E, self.N_E)
        diag_idx = numpy.diag_indices(self.N_E)
        rand_nums[diag_idx] = 1.
        conn_dict['EE'] = numpy.where(rand_nums < p_con(d_EE))
        conn_dict['IE'] = numpy.where(numpy.random.rand(self.N_E, self.N_I) < p_con(d_IE))
        rand_nums = numpy.random.rand(self.N_I, self.N_I)
        diag_idx = numpy.diag_indices(self.N_I)
        rand_nums[diag_idx] = 1.
        conn_dict['II'] = numpy.where(rand_nums < p_con(d_II))
        conn_dict['EI'] = numpy.where(numpy.random.rand(self.N_I, self.N_E) < p_con(d_IE.T))
        
        # Set delays based on distances
        con_velocity = (.5 + .5*numpy.random.rand(self.N + N_X)) * b2.meter / b2.second
        delay_dict = {}
        delay_dict['EXe'] = d_EXe[conn_dict['EXe'][0], conn_dict['EXe'][1]] / con_velocity[conn_dict['EXe'][1]]
        delay_dict['IXe'] = d_IXe[conn_dict['IXe'][0], conn_dict['IXe'][1]] / con_velocity[conn_dict['IXe'][1]]
        delay_dict['EXi'] = d_EXi[conn_dict['EXi'][0], conn_dict['EXi'][1]] / con_velocity[conn_dict['EXi'][1] + N_Xe]
        delay_dict['IXi'] = d_IXi[conn_dict['IXi'][0], conn_dict['IXi'][1]] / con_velocity[conn_dict['IXi'][1] + N_Xe]
        delay_dict['EE'] = d_EE[conn_dict['EE'][0], conn_dict['EE'][1]] / con_velocity[conn_dict['EE'][1] + N_X]
        delay_dict['IE'] = d_IE[conn_dict['IE'][0], conn_dict['IE'][1]] / con_velocity[conn_dict['IE'][1] + N_X]
        delay_dict['II'] = d_II[conn_dict['II'][0], conn_dict['II'][1]] / con_velocity[conn_dict['II'][1] + N_X + self.N_E]
        delay_dict['EI'] = d_IE[conn_dict['EI'][1], conn_dict['EI'][0]] / con_velocity[conn_dict['EI'][1] + N_X + self.N_I]
                # Set weights randomly
        weight_dict = {}
        conn_pops = ['EXe', 'IXe', 'EXi', 'IXi', 'EE', 'IE', 'II', 'EI']
        for conn_pop in conn_pops:
            rand_weights = numpy.random.lognormal(-2.5,.5, len(conn_dict[conn_pop][0]))
            rand_weights[rand_weights < .05] = .05
            rand_weights[rand_weights > .4] = .4
            weight_dict[conn_pop] = numpy.e * rand_weights * b2.nA
        
        # Setup brian synaptic structure
        
        # Xe -> E
        S_E_Xe = b2.Synapses(G_Xe, G_E, model='w : ampere', on_pre='s += w', dt=dt)
        S_E_Xe.connect(i=conn_dict['EXe'][0],j=conn_dict['EXe'][1])
        S_E_Xe.w = weight_dict['EXe']
        S_E_Xe.delay = delay_dict['EXe']
        
        # Xi -> E
        S_E_Xi = b2.Synapses(G_Xi, G_E, model='w : ampere', on_pre='s -= w', dt=dt)
        S_E_Xi.connect(i=conn_dict['EXi'][0],j=conn_dict['EXi'][1])
        S_E_Xi.w = weight_dict['EXi']
        S_E_Xi.delay = delay_dict['EXi']
        
        # Xe -> I
        S_I_Xe = b2.Synapses(G_Xe, G_I, model='w : ampere', on_pre='s += w', dt=dt)
        S_I_Xe.connect(i=conn_dict['IXe'][0],j=conn_dict['IXe'][1])
        S_I_Xe.w = weight_dict['IXe']
        S_I_Xe.delay = delay_dict['IXe']
        
        # Xi -> I
        S_I_Xi = b2.Synapses(G_Xi, G_I, model='w : ampere', on_pre='s -= w', dt=dt)
        S_I_Xi.connect(i=conn_dict['IXi'][0],j=conn_dict['IXi'][1])
        S_I_Xi.w = weight_dict['IXi']
        S_I_Xi.delay = delay_dict['IXi']
        
        # E -> E
        S_EE = b2.Synapses(G_E, G_E, model='w : ampere', on_pre='s += w', dt=dt)
        S_EE.connect(i=conn_dict['EE'][0],j=conn_dict['EE'][1])
        S_EE.w = weight_dict['EE']
        S_EE.delay = delay_dict['EE']
        
        # E -> I
        S_IE = b2.Synapses(G_E, G_I, model='w : ampere', on_pre='s += w', dt=dt)
        S_IE.connect(i=conn_dict['IE'][0],j=conn_dict['IE'][1])
        S_IE.w = weight_dict['IE']
        S_IE.delay = delay_dict['IE']
        
        # I -> I
        S_II = b2.Synapses(G_I, G_I, model='w : ampere', on_pre='s -= w', dt=dt)
        S_II.connect(i=conn_dict['II'][0],j=conn_dict['II'][1])
        S_II.w = weight_dict['II']
        S_II.delay = delay_dict['II']
        
        # I -> E
        S_EI = b2.Synapses(G_I, G_E, model='w : ampere', on_pre='s -= w', dt=dt)
        S_EI.connect(i=conn_dict['EI'][0],j=conn_dict['EI'][1])
        S_EI.w = weight_dict['EI']
        S_EI.delay = delay_dict['EI']
        ################ Set brian simulation and run ####################
        
        # Monitors EC activity
        M_E = b2.SpikeMonitor(G_E)
        M_I = b2.SpikeMonitor(G_I)
        # Runs simulation
        b2.run(T * b2.second, report='text')
        
        ################ Save brian simulation ####################
        EC_dict = {}
        times = numpy.concatenate([numpy.array(M_E.t), numpy.array(M_I.t)])
        ids = numpy.concatenate([numpy.array(M_E.i), numpy.array(M_I.i) + self.N_E])
        sort_idx = numpy.argsort(times)
        EC_dict['times'] = times[sort_idx]
        EC_dict['ids'] = ids[sort_idx]
        times_X = numpy.concatenate([numpy.array(times_brian_Xe), numpy.array(times_brian_Xi)])
        ids_X = numpy.concatenate([ids_brian_Xe, ids_brian_Xi + N_Xe])
        sort_idx_X = numpy.argsort(times_X)
        EC_dict['times_X'] = times_X[sort_idx_X]
        EC_dict['ids_X'] = ids_X[sort_idx_X]
        EC_dict['pre_syn'] = numpy.concatenate([conn_dict['EE'][0], conn_dict['IE'][0], conn_dict['II'][0] + self.N_E, conn_dict['EI'][0] + self.N_E])
        EC_dict['post_syn'] = numpy.concatenate([conn_dict['EE'][1], conn_dict['IE'][1] + self.N_E, conn_dict['II'][1] + self.N_E, conn_dict['EI'][1]])
            
        EC_dict['type_syn'] = numpy.concatenate([numpy.ones(len(conn_dict['EE'][1])), numpy.ones(len(conn_dict['IE'][1])),
                                                       -numpy.ones(len(conn_dict['II'][1])),
                                                       -numpy.ones(len(conn_dict['EI'][1]))])

        EC_dict['weights_syn'] = numpy.concatenate([weight_dict['EE'], weight_dict['IE'], weight_dict['II'], weight_dict['EI']])
        EC_dict['delay_syn'] = numpy.concatenate([delay_dict['EE'], delay_dict['IE'], delay_dict['II'], delay_dict['EI']])
        EC_dict['pos_unit'] = numpy.vstack([pos_E, pos_I])
        EC_dict['p_0'] = self.p_0
        EC_dict['tau_x'] = self.tau_x
        EC_dict['mu_noise'] = mu_noise
        EC_dict['std_noise'] = std_noise
        type_unit = numpy.ones(self.N_E + self.N_I)
        type_unit[self.N_E:] = -1
        EC_dict['type_unit'] = type_unit
        # numpy.savez(sorted_path + 'simulation_spike_connectivity_%d_%s.npz' %(chip_id, experiment_name), **spk_conn_dict)
        #numpy.savez('%sec_data_%s.npz' %(save_path, name), **EC_dict)
        #  intra cellular

        return EC_dict
            