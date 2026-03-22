# Attentional Drift Diffusion Model on Food Choice Eye Tracking Data

A cognitive modeling project fitting an Attentional Drift Diffusion Model (aDDM)
to eye tracking and food choice data from Fisher (2021), examining how visual
attention modulates evidence accumulation during decision-making.

## What This Project Does

When people make decisions, where they look matters. The aDDM formalizes this:
evidence accumulates faster for an option while you are looking at it, and slower
while you are not. This project estimates how much attention discounts unattended
options using Bayesian inference.

**Core behavioral finding (no model needed):**
- Participants who spent 0-20% of gaze on the left option chose it only **25%** of the time
- Participants who spent 80-100% of gaze on the left option chose it **77%** of the time
- Attention alone predicts choice across a 52-percentage-point range

## Model

**Attentional DDM (Krajbich et al., 2010):**

When looking at the LEFT option:
```
drift = d * (V_left - theta * V_right)
```

When looking at the RIGHT option:
```
drift = d * (theta * V_left - V_right)
```

Weighted by proportion of fixation time to each side, giving a per-trial
expected drift that feeds into a Bernoulli choice likelihood via sigmoid.

| Parameter | Meaning | Prior |
|-----------|---------|-------|
| `d` | Drift rate - evidence accumulation speed | HalfNormal(1) |
| `theta` | Attention discount - how much unattended option is downweighted | Beta(2,2) |
| `sigma` | Noise in accumulation process | HalfNormal(1) |

Fitted using **Automatic Differentiation Variational Inference (ADVI)** in PyMC.

## Key Results

| Parameter | Posterior Mean | HDI 94% | Interpretation |
|-----------|---------------|---------|----------------|
| d | 1.203 | [1.013, 1.378] | Moderate evidence accumulation rate |
| theta | 0.686 | [0.500, 0.858] | Unattended option discounted by 31.4% |
| sigma | 0.811 | [0.679, 0.931] | Moderate trial-to-trial noise |

**theta = 0.686** means participants processed the option they were NOT looking
at only 68.6% as much as the attended option - a robust attentional bias
consistent with the original aDDM literature (Krajbich et al., 2010).

## Outputs

- `addm_behavioral.png` - Attention and value both predict choice (raw data)
- `addm_convergence.png` - ADVI ELBO convergence curve
- `addm_posteriors.png` - Posterior distributions for d, theta, sigma
- `addm_ppc.png` - Predicted vs observed choice rates

## Setup

```bash
pip install pymc arviz matplotlib pandas numpy rdata
```

## Dataset

Fisher, G. (2021). A multiattribute attentional drift diffusion model.
Proceedings of the National Academy of Sciences, 118(45).
https://doi.org/10.1073/pnas.2101543118

Data available at: https://osf.io/d2ekr/

> **Note:** Raw data files are not included in this repository.
> Download from the OSF link above and place CSV files in the project root.
> Convert the RData file using:
> ```bash
> pip install rdata
> python -c "
> import rdata, pandas as pd
> r = rdata.conversion.convert(rdata.parser.parse_file('fixLocAndFixTime.RData'))
> for k,v in r.items(): v.to_csv(f'{k}.csv')
> print('Done!')
> "
> ```

## Run

```bash
python addm_eyetracking.py
```

## References

- Krajbich, I., Armel, C., & Rangel, A. (2010). Visual fixations and the
  computation and comparison of value in simple choice. Nature Neuroscience,
  13(10), 1292-1298.
- Fisher, G. (2021). A multiattribute attentional drift diffusion model.
  PNAS, 118(45).
