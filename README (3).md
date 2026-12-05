# mmn-audit

**Prediction Error or Just Adaptation? A Model-Based Audit of Auditory Deviance Paradigms**

DSG BYOP 2Y 2026-27, Open Track. Author: Aditya Ranjan.

## Question

Across auditory deviance experiments, which response patterns can only be produced by prediction-learning models, and which can also be produced by adaptation alone? Which model class (adaptation-only, prediction-only or hybrid) best reproduces published effects on experiments held out from fitting?

## Status

This repository is at the proposal stage. It holds one draft file:

- `proposal_equation_checks.py`: a draft script that checks the signs of the proposal's equations. It was prepared with AI assistance. I ran it on 5 Dec 2026 and its printed numbers match the hand calculations in the proposal. It is not the project code and its parameters are hand-picked, not fitted.

The project code will be added from 10 Dec 2026, following the plan in the proposal.

## How to run the draft script

Needs Python 3 and NumPy only.

```
pip install numpy
python proposal_equation_checks.py
```

## Planned structure

Models A1 and (if time) A2 for adaptation, P-s and P-w for prediction, H for a hybrid, and a small GRU as a learned predictor; five experiments plus one stretch experiment; leave-one-experiment-out comparison, recovery checks and a diagnosticity ranking. Details are in the proposal.

## Limits

These will be simulations. They can show which model classes are compatible with published patterns and which experiments can tell them apart. They cannot show what the brain does.
