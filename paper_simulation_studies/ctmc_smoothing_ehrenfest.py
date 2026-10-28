# -*- coding: utf-8 -*-

"""

Particle filtering and smoothing for Ehrenfest transition rates.

"""


#### IMPORTS ####

import numpy as np

from true_rates_data_simulation.true_rates_simulation_functions import (
    simulate_ehrenfest_rates
)
from true_rates_data_simulation.data_simulation_functions import (
    simulate_data
)

from ctmc_modules.functions import (
    gen_pos_to_lams_idx,
    get_rates_of_interest_ehrenfest,
    run_particle_filter,
    run_particle_smoother,
    make_true_rates_dataframe,
)
from ctmc_modules.ctmc_ssms import CTMC

from plotting_modules.paper_plotting import (
    plot_volumes_and_true_rates,
    plot_central_90_bandplots_stacked_fs,
    plot_ess,
    plot_state_proportions
)


#### CONSTANTS ####

PLOT_EXTRAS = False


# %%

#### RATE FUNCTIONS ####

def V_A(k, K):
    return np.ones_like(K) * (
        (k <= K/3) +
        (k > 2*K/3) * 0.5 +
        (k > K/3) * (k <= 2*K/3) * (1.5 + 3*k*(-0.5)/K)
    )

def V_B(k, K):
    return np.ones_like(k)

def get_a_to_b_rate(k, K):
    return 25 / V_A(k, K)

def get_b_to_a_rate(k, K):
    return 25 / V_B(k, K)


#### CTMC SSM Parameters ####

delta_t = 0.001
tv_type = "PV"
C = 2
J = 1

M = 4
n = M + 1
num_rates_of_interest = 2 * M

rates_of_interest = get_rates_of_interest_ehrenfest(M)
print("Rates of interest:\n ", rates_of_interest)

lam_indices_of_interest = [
    gen_pos_to_lams_idx(p, q, n)
    for p, q in rates_of_interest
]

#### Particle filtering, simulation, and other parameters ####

N = 10000

K = 3000
k_series = np.arange(K + 1)
time_series = delta_t * k_series


# %%

## Simulate true rates: sigmoid growth ##

true_rates = simulate_ehrenfest_rates(
    get_a_to_b_rate, get_b_to_a_rate, M, K
)

## Define CTMC SSM ##

mu0  = true_rates[0].reshape(-1)[lam_indices_of_interest]
var0 = np.array([4] * num_rates_of_interest)
assert mu0.shape[0] == num_rates_of_interest

ctmc_ssm = CTMC(
    mu0=mu0, var0=var0, n=n, delta_t=delta_t, J=J, tv_type=tv_type, C=C,
    rates_of_interest=set(rates_of_interest),
    px_verbose=True, px_verbose_int=20, 
)

y_init = ctmc_ssm.y_init

lam_indices_of_interest = ctmc_ssm.lam_indices_of_interest

## Simulate data ##

data = simulate_data(
    true_rates=true_rates, n=n, J=J, delta_t=delta_t, y_init=y_init
)

## Store true transition rates in pandas dataframe ##

true_rates = [
    true_rates_k.reshape(-1)[lam_indices_of_interest]
    for true_rates_k in true_rates
]

true_rates_df = make_true_rates_dataframe(
    true_rates=true_rates,
    n=n,
    lams_gen_positions=rates_of_interest
)

# %%

## Plot true rates and box volumes over time ##

plot_volumes_and_true_rates(
    true_rates_df=true_rates_df,
    k_series=k_series,
    time_series=time_series,
    K=K, V_A=V_A, V_B=V_B
)

# %%

#### Run bootstrap particle filter ####

ds_boot, pf_boot = run_particle_filter(
    ctmc_ssm=ctmc_ssm,
    data=data,
    N=N,
    k_series=k_series,
    also_return_pf_boot=True,
)

# %%

#### Run particle smoother ####

lam_coords = [f"L_{p}_{q}" for p, q in rates_of_interest]

smooth_trajectories, smooth_quantiles = run_particle_smoother(
    pf_boot, N_smooth=N, lam_coords=lam_coords
)

# %%

#### Plot filtering and smoothing quantiles ####


lams_to_plot_pq_all = []

for i in range(1, len(rates_of_interest), 2):
    lams_to_plot_pq_all.append(
        [rates_of_interest[i-1], rates_of_interest[i]]
    )


for lams_to_plot_pq in lams_to_plot_pq_all:
    
    lams_to_plot = [f"L_{p}_{q}" for p, q in lams_to_plot_pq]
    
    plot_central_90_bandplots_stacked_fs(
        filt_quantiles=ds_boot["X_quantiles"].sel(lam=lams_to_plot),
        smooth_quantiles=smooth_quantiles.sel(lam=lams_to_plot),
        true_rates_df=true_rates_df[lams_to_plot],
        time_series=time_series,
        wspace=0.2
    )

# %%

#### Plot ESS ####

plot_ess(ds_boot["ESS"], time_series, N)

# %%

#### Plot state proportions ####

plot_state_proportions(data, time_series, n)

