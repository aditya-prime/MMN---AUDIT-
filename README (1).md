# mmn-audit

**Prediction Error or Just Adaptation? A Model-Based Audit of Auditory Deviance Paradigms**

DSG BYOP 2Y 2026-27, Open Track. Author: Aditya Ranjan.

## Question

Across six auditory deviance paradigms, which response patterns can only be produced by prediction-learning models, and which can also be produced by adaptation alone? Which model class (adaptation-only, prediction-only or hybrid) best reproduces published effects on paradigms held out from fitting?

## What is in this repository

Right now, one file:

- `proposal_equation_checks.py`: a short sanity check of the equations in the proposal. It is **not** the project code and uses hand-picked parameters, not fitted ones. The full project code will be added from 10 Dec 2026.

## How to run

Needs Python 3 and NumPy only.

```
pip install numpy
python proposal_equation_checks.py
```

It takes about 10 seconds and prints four checks:

1. Analytic index values for an ideal predictor under the many-standards and cascade controls.
2. The rare repeat in an alternating sequence: a per-tone adaptation model gives a response about 19% smaller (analytic -18.9%, simulated -18.8%).
3. iRS and iPE for four models (A1, P-s, P-w, H) across five tuning widths.
4. Omission response against the omitted tone's probability: 0 for adaptation, rising for prediction.

## Planned structure

Models A1, A2 (adaptation), P-s, P-w (prediction) and H (hybrid); six paradigms; leave-one-paradigm-out comparison; model and parameter recovery; a diagnosticity ranking of paradigms. Details are in the proposal.

## Limits

These are simulations. They show which model classes are compatible with published patterns and which experiments can tell them apart. They do not show what the brain does.
