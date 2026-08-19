# Nine-domain accessibility and urban morphology models

All models use 6,672 Greater London 500 m grid cells. Core predictors are log population density, building coverage ratio, log mean topological street-segment length and log 800 m local walking-network reach. Coefficients are associations, not causal effects.

## Core-model spatial prediction

| Outcome | In-sample R2 | OOF spatial R2 | OOF RMSE | OOF MAE | Population-weighted OOF R2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Domains reachable within 15 minutes | 0.793 | 0.785 | 1.245 | 0.806 | 0.623 |
| Equal-domain mean walking time | 0.810 | 0.803 | 3.293 | 2.037 | 0.765 |
| Distinct facilities reachable within 15 minutes | 0.755 | 0.738 | 66.059 | 34.319 | 0.707 |

## Core spatial-error coefficients

Both predictors and the modelled outcome are standardised. Mean time is modelled on the log scale and facility count on the log1p scale.

| Outcome | Predictor | Coefficient | 95% CI | p |
| --- | --- | ---: | ---: | ---: |
| Domains reachable within 15 minutes | Population density (log) | 0.290 | 0.245 to 0.335 | 5.57e-37 |
| Domains reachable within 15 minutes | Building coverage ratio | -0.018 | -0.036 to -0.000 | 0.0473 |
| Domains reachable within 15 minutes | Topological segment length (log) | 0.020 | 0.003 to 0.037 | 0.0226 |
| Domains reachable within 15 minutes | Local network reach, 800 m (log) | 0.457 | 0.429 to 0.486 | 2.13e-215 |
| Equal-domain mean walking time | Population density (log) | -0.259 | -0.295 to -0.222 | 3.7e-44 |
| Equal-domain mean walking time | Building coverage ratio | -0.152 | -0.169 to -0.134 | 2.05e-63 |
| Equal-domain mean walking time | Topological segment length (log) | 0.011 | 0.000 to 0.021 | 0.0416 |
| Equal-domain mean walking time | Local network reach, 800 m (log) | -0.516 | -0.533 to -0.500 | 0 |
| Distinct facilities reachable within 15 minutes | Population density (log) | 0.233 | 0.196 to 0.271 | 2.56e-34 |
| Distinct facilities reachable within 15 minutes | Building coverage ratio | 0.036 | 0.022 to 0.049 | 2.88e-07 |
| Distinct facilities reachable within 15 minutes | Topological segment length (log) | 0.023 | 0.008 to 0.038 | 0.00245 |
| Distinct facilities reachable within 15 minutes | Local network reach, 800 m (log) | 0.473 | 0.451 to 0.495 | 0 |

## Publication figures

Figure 4.3.1 combines the preferred standardised spatial-error coefficients
with spatial-block out-of-fold density-calibration plots for all three
outcomes. Each validation panel shows the one-to-one reference, a LOWESS fit
and the pooled out-of-fold R2. Figure 4.3.2 maps the out-of-fold predictions and
the local domain-count and mean-time deficit residuals. Both figures use framed
panels, prominent panel letters, minimal legends and no overall title.
