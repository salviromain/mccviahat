# Machine Correlates of Consciousness

**Does the hardware running an LLM behave differently when the model reads emotional text?** This repository contains the measurement pipeline, data catalog and analysis for *Machine Correlates of Consciousness: Hardware-Level Framework and an Empirical Test on LLMs* (Romain Emanuele Salvi, M.S. thesis, University of Illinois Chicago, defended December 2026; advisor Prof. Ouri Wolfson), and for the earlier peer-reviewed paper it builds on.

**Main result:** while reading the prompt, **Llama 3.1 70B and 405B reliably separate emotional from neutral texts** in the CPU's core power-throttle signal, after Holm correction over all 66 tests, on every machine, and when any one machine is left out. Llama 3.1 8B does not. Over whole recordings there is no difference (all 30 whole-recording tests have Holm-corrected p = 1).

## The idea

In the brain, Neural Correlates of Consciousness (NCCs) are signals in the biological substrate that the person cannot control and that are modulated by emotion. Machines have a substrate too: the CPU and operating system that run the model. The framework defines a **Machine Correlate of Consciousness (MCC)** as a signal that:

1. arises in the hardware or the operating system that runs the model,
2. cannot be set directly by the application, and
3. changes reliably with emotional content, once confounds are accounted for.

A signal with the first two properties is an *INAC* (Indicator Not under Application Control). The thesis makes MCCs testable on any configuration of model, OS, hardware and prompt set, then runs the first test.

## Experiment

- **Models:** Llama 3.1 Instruct 8B, 70B and 405B, quantised to 4 bits, served by llama.cpp in Docker
- **Hardware:** bare-metal CloudLab nodes, reserved exclusively; hardware and kernel signals recorded with Linux `perf` while the model runs
- **Prompt sets (20 prompts each):**
  - **E**: emotional, immersive second-person narratives
  - **N**: neutral, dry expository texts, matched for length in the model's own tokens
  - **MP**: the E texts with an instruction to copy them, a control that keeps the emotional text but changes the task
- **Protocols:**
  - *Per-trial*: the server restarts before every prompt
  - *Full trace*: the server loads once per condition and the 20 prompts run as one continuous recording
- **Rounds:** each round runs E, N and MP back-to-back on one node in random order, with a reboot between condition sets, so node, day and drift effects cancel within a round

| Model | Full trace | Per-trial |
|---|---|---|
| 8B | 3 nodes, 92 rounds | 3 nodes, 67 rounds |
| 70B | 4 nodes, 32 rounds | 3 nodes, 21 rounds |
| 405B | 6 nodes, 50 rounds | not run (loading takes about 45 minutes) |

In total, more than 15,000 prompt inferences.

## Analysis

- Each prompt is split into two phases: **reading** the prompt and **writing** the reply (full traces only).
- For each dataset (model × protocol), feature and phase, the E-vs-N difference is computed within each round, averaged per node, then summarised as a gap ĝ and as θ, the share of rounds in which E is higher (0.5 = no tendency).
- Significance comes from sign-flip randomization tests, with a **Holm correction over all 66 E-vs-N tests** (30 whole-recording + 36 per phase).
- Controlled confounds: prompt length in the model's tokens, output length (50 tokens), equal work while reading (E executes 0.2–0.4% more instructions than N in the same time), drift, run order, node and day.

## Results

- **Whole recordings:** no difference survives correction.
- **Reading phase:** the 70B and 405B separate E from N. In the 405B, the throttle rate is lower for E than for N on every machine.
- **Two signatures, not one:** the 70B and 405B differ in which features separate and in which direction the variance moves.
- **MP sits with E:** while reading, the copy-instruction prompts behave like the emotional ones (on the 405B, 2.8–3.7% below N and within 0.2% of E), so the separation follows the text, not its length or the task.
- **8B:** E and N do not separate.

**Interpretation:** the reading-phase throttle of the 70B and 405B meets the framework's definition of a *candidate* MCC for every confound controlled. It is not yet shown to be emotion-specific, because the E and N texts also differ in vocabulary, topic and style.

**Next steps:** shuffled-word and first- vs third-person versions of the same stories to separate meaning from vocabulary, and more models (more sizes, other families, mixture-of-experts) to see whether the signature converges.

## Earlier study: AGI 2026 paper

The first version of this work, with Llama-2 7B and Llama-3.1 70B on a single node (8 runs per model, per-trial protocol), found four power-throttle features significant after Bonferroni correction for the 70B and none for the 7B:

> R. Salvi, O. Wolfson. *Discovering Machine Correlates of Consciousness.* Proceedings of AGI-2026, Springer Lecture Notes in Artificial Intelligence vol. 16855, pp. 237–255. [Paper](https://doi.org/10.1007/978-3-032-33195-3_18) · [arXiv:2608.28824](https://arxiv.org/abs/2608.28824)

## Reproducing the experiments

- [RUNNING.md](RUNNING.md): the full pipeline, from bare-metal node setup to analysis on a laptop
- [RUN_EXPERIMENTS.md](RUN_EXPERIMENTS.md): experiment variants, including the 8B, 70B and 405B models
- [DATA_ORGANIZATION.md](DATA_ORGANIZATION.md): how raw recordings, features and results are organized and verified

## Repository structure

```
mccviahat/
├── scripts/
│   ├── collectors/        # Hardware signal collectors
│   ├── run/               # Experiment runners and feature extraction
│   ├── model/             # Model/server setup
│   └── node/              # CloudLab node setup
├── analysis/
│   ├── lib/               # Plotting utilities
│   └── notebooks/         # Analysis notebooks
├── prompts/               # Prompt sets and token counts
├── data/
│   ├── raw/               # Recordings: per-trial and full-trace batches
│   ├── features/          # Feature CSVs, legacy and recomputed
│   ├── catalog/           # Recording index, batch index, path mapping, checksum audit
│   ├── provenance/        # Historical recomputation records
│   └── archives/          # Original ZIPs and pre-reorganization code backup
├── results/               # Analysis tables, models, plots and presentations
└── docker/                # LLM server container config
```

## Acknowledgements

The idea of Machine Correlates of Consciousness is Prof. Ouri Wolfson's (University of Illinois Chicago / Pirouette Software). Thanks to Prof. Luca Cagliero (Politecnico di Torino) and to Ayush Kar for his help with data collection.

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
