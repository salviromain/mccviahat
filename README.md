# Discovering Machine Correlates of Consciousness

Code and data for the paper **"Discovering Machine Correlates of Consciousness"** (Romain Salvi, Ouri Wolfson), published in the proceedings of the 19th International Conference on Artificial General Intelligence (AGI-2026), *Springer Lecture Notes in Artificial Intelligence*, vol. 16855, pp. 237–255.

[Paper (Springer)](https://doi.org/10.1007/978-3-032-33195-3_18) · [arXiv:2608.28824](https://arxiv.org/abs/2608.28824)

**In one sentence:** we ran Llama models on a dedicated bare-metal server, recorded hardware signals at 1 ms resolution while the model processed emotionally charged versus neutral prompts, and found that the signals differ significantly for Llama-3.1 70B but not for Llama-2 7B.

## Overview

This project investigates whether the hardware substrate of a computer running a Large Language Model produces measurably different signals when the model processes emotionally charged prompts versus neutral ones. The work is motivated by the analogy between Neural Correlates of Consciousness (NCCs) in biological systems and hypothesised Machine Correlates of Consciousness (MCCs) in artificial systems.

## Core idea

In humans, NCCs are electrical patterns in the nervous system that correlate with conscious states. They have three key properties: they occur in the biological substrate, they cannot be directly controlled by the experiencing person, and they are modulated by emotions. We look for hardware signals with the same three properties in machines — signals we call Indicators Not under Application Control (INACs). The sequence of INAC values recorded during inference is called the Hardware Anomaly Trace (HAT).

The central experiment — the **LLM-emotion test** — compares the HAT produced during emotional inference against the HAT produced during neutral inference. If the two differ in ways that cannot be explained by confounding factors such as computational load or thermal drift, this constitutes evidence that the hardware substrate responds differently to the two classes of computation.

## Experimental setup

- **Models:** Llama-2 7B and Llama-3.1 70B, quantised to 4-bit (Q4_K_M GGUF), running on llama.cpp inside Docker
- **Hardware:** CloudLab Clemson c6420 bare-metal node, dual Intel Xeon Gold 6142 (64 cores), exclusively reserved
- **Prompts:** 20 emotional (immersive second-person crisis narratives) and 20 neutral (dry expository passages), token-length matched
- **Design:** each run consists of 20 prompts of one condition, a full node reboot, then 20 prompts of the other condition. 8 runs per model (320 trials each). The Docker container is restarted between every trial within a phase.
- **Collection:** HAT signals collected at 1 ms resolution via `perf stat`, including `core_power.throttle` (CPU power throttle events), TLB shootdown counts and interrupt data

## Key results

- **70B model:** four features of the power-throttle time series reach statistical significance after Bonferroni correction (p ≤ 0.001), with consistent direction across at least 6 of 8 runs. The features split into two interpretable pairs: slope and variance are elevated in neutral trials; spectral entropy and LZ complexity are elevated in emotional trials.
- **7B model:** no feature reaches significance, and clustering accuracy is indistinguishable from chance.
- **Interpretation:** the opposing directions suggest that emotional and neutral inference produce qualitatively different throttle patterns — not just more or less throttling, but differently structured throttling over time. The absence of signal in the smaller model is consistent with the prediction that substrate effects grow with model sophistication.

## Reproducing the experiments

- [RUNNING.md](RUNNING.md): the full pipeline, from bare-metal node setup to analysis on a laptop
- [RUN_EXPERIMENTS.md](RUN_EXPERIMENTS.md): experiment variants, including other model sizes
- [DATA_ORGANIZATION.md](DATA_ORGANIZATION.md): how raw recordings, features and results are organized, and how they were verified

## Repository structure

```
mccviahat/
├── scripts/
│   ├── collectors/        # HAT signal collectors
│   ├── run/               # Experiment runners and feature extraction
│   ├── model/             # Model/server setup
│   └── node/              # CloudLab node setup
├── analysis/
│   ├── lib/               # Plotting utilities
│   └── notebooks/         # Analysis notebooks
├── prompts/               # Prompt sets and token counts
├── data/
│   ├── raw/               # Original recordings: isolated trials and full-trace batches
│   ├── features/          # Feature CSVs, separated into legacy and recomputed versions
│   ├── catalog/           # Recording index, batch index, path mapping, checksum audit
│   ├── provenance/        # Historical recomputation records
│   └── archives/          # Original ZIPs and pre-reorganization code backup
├── results/               # Analysis tables, models, plots and presentations
└── docker/                # LLM server container config
```

## Ongoing work

- **Workload confound control:** collecting instruction counts and CPU cycles to compute IPC (instructions per cycle) as a normaliser, so that HAT differences cannot be explained by differences in computational load
- **Full-trace experiments:** running all 20 prompts of a condition as one continuous signal without inter-trial resets, to test whether the effect accumulates over repeated emotional computations
- **Topic-matched prompts:** prompt pairs with identical content but different emotional tone
- **Scaling study:** testing several model sizes within one family (e.g. Llama 3.1 at 8B, 70B and 405B)

## Authors

- Romain Emanuele Salvi (University of Illinois Chicago / Politecnico di Torino)
- Ouri Wolfson (University of Illinois Chicago / Pirouette Software)

## Citation

```bibtex
@inproceedings{salvi2026mcc,
  title     = {Discovering Machine Correlates of Consciousness},
  author    = {Salvi, Romain Emanuele and Wolfson, Ouri},
  booktitle = {Artificial General Intelligence (AGI 2026)},
  series    = {Lecture Notes in Artificial Intelligence},
  volume    = {16855},
  pages     = {237--255},
  publisher = {Springer},
  year      = {2026},
  doi       = {10.1007/978-3-032-33195-3_18}
}
```
