# -*- coding: utf-8 -*-

"""

Basic SSM and applying a particle filter and smoother. Copied from the
particles documentation.

"""


#### IMPORTS ####

from matplotlib import pyplot as plt
import numpy as np

import particles
from particles import distributions as dists
from particles import state_space_models as ssm
from particles.collectors import Moments

# %%

#### Define SSM; simulate it and plot the data ####

class StochVol(ssm.StateSpaceModel):
    def PX0(self):
        return dists.Normal(
            loc=self.mu, scale=self.sigma / np.sqrt(1. - self.rho**2)
        )
    def PX(self, t, xp):
        return dists.Normal(
            loc=self.mu + self.rho * (xp - self.mu), scale=self.sigma
        )
    def PY(self, t, xp, x):
        return dists.Normal(loc=0., scale=np.exp(0.5 * x))

my_model = StochVol(mu=-1., rho=.9, sigma=.1)
true_states, data = my_model.simulate(100)

plt.figure()
plt.plot(data)

# %%

#### Run particle filter; plot filtering results ####

fk_model = ssm.Bootstrap(ssm=my_model, data=data)
pf = particles.SMC(
    fk=fk_model, N=100, resampling='stratified',
    collect=[Moments()], store_history=True
)
pf.run()

plt.figure()
plt.plot([yt**2 for yt in data], label='data-squared')
plt.plot([m['mean'] for m in pf.summaries.moments], label='filtering mean')
plt.legend()

# %%

#### Run particle smoother; plot smoothing results ####

smooth_trajectories = pf.hist.backward_sampling_ON2(10)
plt.figure()
plt.plot(smooth_trajectories)


