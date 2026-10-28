# -*- coding: utf-8 -*-

"""

Particle filtering and smoothing for Sigmoid transition rates.

"""


#### IMPORTS ####

import numpy as np

from true_rates_data_simulation.true_rates_simulation_functions import (
    simulate_sigmoid_growth
)
from true_rates_data_simulation.data_simulation_functions import (
    simulate_data
)

from ctmc_modules.functions import (
    run_particle_filter,
    run_particle_smoother,
    make_true_rates_dataframe
)
from ctmc_modules.ctmc_ssms import CTMC

from plotting_modules.simple_plotting import (
    plot_central_90_bandplots_fs
)


#### CONSTANTS ####

PLOT_EXTRAS = False


# %%

#### CTMC SSM Parameters ####

delta_t = 0.01
tv_type = "CV"
C = 0.5
n = 2
J = 4000
mu0  = np.array([2, 3])
var0 = np.array([1, 1])


#### Particle filtering, simulation and other parameters ####

N = 10000

K = 300
k_series = np.arange(K + 1)
time_series = delta_t * k_series

# %%

#### Define CTMC SSM; simulate true rates and data ####

ctmc_ssm = CTMC(
    mu0=mu0, var0=var0, n=n, delta_t=delta_t, J=J, tv_type=tv_type, C=C,
    px_verbose=True, px_verbose_int=20
)

y_init = ctmc_ssm.y_init

## Simulate true rates: sigmoid growth ##

max_growth = np.array([2, 1]) # Must be same shape as mu0
s = 0.05 # Tune this to achieve desired shape of sigmoid growth

true_rates = simulate_sigmoid_growth(
    mu0=mu0, max_growth=max_growth, K=K, s=s
)

## Simulate data ##

data = simulate_data(
    true_rates=true_rates, n=n, J=J, delta_t=delta_t, y_init=y_init
)

## Store true transition rates in pandas dataframe ##

true_rates_df = make_true_rates_dataframe(true_rates=true_rates, n=n)

# %%

#### Run the bootstrap particle filter ####

ds_boot, pf_boot = run_particle_filter(
    ctmc_ssm=ctmc_ssm,
    data=data,
    N=N,
    k_series=k_series,
    also_return_pf_boot=True,
)

# %%

#### Run particle smoother ####

smooth_trajectories, smooth_quantiles = run_particle_smoother(
    pf_boot, N_smooth=10000
)

# %%

#### Plot filtering and smoothing quantiles ####

plot_central_90_bandplots_fs(
    filt_quantiles=ds_boot["X_quantiles"],
    smooth_quantiles=smooth_quantiles,
    true_rates_df=true_rates_df,
    time_series=time_series
)

