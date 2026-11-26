![logo_ctmc](logo_ctmc.png)

# ctmc-particle-filtering

Bayesian inference of time-dependent generator paths (transition rates) of continuous-time Markov chains via sequential Monte Carlo methods, specifically particle filters. A tutorial notebook is provided.

This repository accompanies the Master's thesis *Inference of transition rates of continuous-time Markov chains via Sequential Monte Carlo* ([Brydon, 2026](https://ir.canterbury.ac.nz/server/api/core/bitstreams/b8844125-63ea-4057-90db-7299449d8e85/content)). The code used to generate the plots presented in the case studies can be found in `case_studies/`.

## Dependencies and installation

All required dependencies are listed in `environment.yml`.

To recreate the Conda environment:

```bash
conda env create -f environment.yml
conda activate ctmc-particle-filtering
```
