# Self-Growing Sensor Evidence for Interpretable IIoT Fault Diagnosis

Reproducibility package for the peer-reviewed paper:

**Fault Diagnosis of Industrial Sensor Streams Based on Self-Growing
Frequent-Pattern Evidence: Anytime Threshold-Free Mining with LLM Grounding**,
Xinjiang Zhang, Wei Yu, Jun Yang, and Yalong Zhang.
*Entropy* **2026**, 28(12), 1410.
[https://doi.org/10.3390/e28121410](https://doi.org/10.3390/e28121410)

Industrial IoT sensor networks generate massive multivariate telemetry, yet
diagnosis pipelines that exploit cross-sensor co-occurrence patterns remain
impractical: mining algorithms demand preset support thresholds that field
engineers rarely know in advance, and the evidence consumed by LLM-based
diagnosis is manually curated, costly, and quickly stale. This project mines
the equipment's **own sensor stream** — without any threshold and
interruptible at any moment — into a library of maximal frequent patterns
(MFIs) with counted supports, and lets an LLM attribute faults by **citing**
those patterns, so every diagnostic claim is auditable against mined evidence.

Two mining engines are included as source code (each described by pseudocode
in the paper):

| Engine | Role | Location |
|---|---|---|
| **AnyFIM** | anytime, threshold-free MFI mining (CUDA) | `code/engine_anyfim/` |
| **TensorFIM** | tensor-core (BMMA) accelerated support counting (CUDA) | `code/engine_tensorfim/` |

## Repository layout

```
code/
  engine_anyfim/     AnyFIM engine source + baselines (CD, DMM, FPmax, GMiner)
  engine_tensorfim/  TensorFIM engine source + prebuilt Windows x64 binaries
  pipeline/          full analysis pipeline: discretization, transactionization,
                     engine adapter, and experiment scripts E1/E4/E5
experiments/         ablation scripts: E6/E7 (front end) and LLM diagnosis
tools/               figure plotting scripts (all paper figures)
results/             complete experiment outputs reported in the paper
data/                exported FIMI transactions + download instructions
                     for the raw benchmark datasets (not committed)
```

## Setup

```bash
git clone https://github.com/hap04210384/20261008-self-growing-evidence-agent.git
cd 20261008-self-growing-evidence-agent
pip install -r requirements.txt
```

Python ≥ 3.10, numpy/pandas/matplotlib only. The mining engines are Windows
x64 CUDA programs; TensorFIM ships prebuilt binaries in
`code/engine_tensorfim/portable/prebuilt/`, and both engines can be rebuilt
from source (Visual Studio + CUDA toolkit, see each engine's `README.md`).

Download the raw benchmark datasets per [`data/README.md`](data/README.md)
(SKAB, C-MAPSS, CWRU, AI4I 2020, HAI — all public) and verify them against the
committed SHA-256 manifests.

## Experiment → paper mapping

All commands are run from the repository root. `results/` already contains the
exact outputs reported in the paper; every command regenerates them.

| Paper output | Experiment | Command |
|---|---|---|
| §4.1 pattern–fault cross-check | E1 | `python code/pipeline/exp_e1_crosscheck.py` |
| Fig. 2 anytime coverage curve | E4 | `python code/pipeline/exp_e4_anytime.py` then `python tools/plot_e4_curve.py` |
| Fig. 3 threshold sensitivity | E5 data | `python code/pipeline/exp_e5_efficiency.py` then `python tools/plot_threshold_sensitivity.py` |
| Fig. 4 + Table 3 BMMA speedup (incl. CPU-vectorization baseline) | E5 + E6-CPU | `python tools/plot_bmma_speedup.py` (E5) and `python code/pipeline/exp_e6_cpuvec.py` (CPU vec) |
| §4.3 cross-dataset patterns | spike | `python code/pipeline/multi_dataset_spike.py --data data --out results/spike_v2` |
| Fig. 5 LLM diagnosis ablation | E-LLM | see below |
| Fig. 6 evidence-budget ablation + Table 4 | E-LLM budget | see below |
| Fig. 7 discretizer & window ablation | E6/E7 | `python experiments/exp_e6e7_ablation.py` then `python tools/plot_e6e7.py` |
| Table 5 discretization-granularity ablation | E8 | `python experiments/exp_e8_granularity.py` |
| §4.14 deterministic matching baseline (SKAB 60/198 windows) | matcher | `python experiments/exp_deterministic_matcher.py` |
| §4.14 deterministic matcher, CWRU leave-one-fault-class-out | matcher LOFO | `python experiments/exp_deterministic_matcher_lofo.py` |
| exact two-sided McNemar p-values (all experiments) | stats | `python experiments/exact_mcnemar_all.py` |
| §4.15 mechanical consumers (weighted voting / CBA-style / template) + LLM fault naming & physical attribution, LORO protocol (Table 15) | naming | `python experiments/exp_naming_loro.py` then `python experiments/summarize_naming.py` |
| §4.15 binary-classification ablation behind naming collapse | naming-binary | `python experiments/exp_binary_loro_full.py` (smoke check: `python experiments/smoke_binary_prompt.py`) |
| Proposition 1 differential validation vs brute force (206 random databases, 1,153 stages, all agreed set-for-set) | prop1-diff | `python experiments/a5_differential_test.py` |
| Fig. 1 framework schematic | — | design source under the manuscript workspace (`figures/fig1_framework/`) |

Auxiliary: `python code/pipeline/exp_export_datasets.py` re-exports the raw
datasets into the integer-transaction files under `data/fimi/` that the
engines consume; `python code/pipeline/validate_mine_mfi.py` cross-checks the
reference Python miner against both engines on gold datasets.

### LLM diagnosis (Fig. 5, Fig. 6, Table 4)

```bash
cp experiments/.env.example experiments/.env   # fill in your own keys
python experiments/exp_llm_scaleup.py          # 198 windows: 1188 diagnosis calls
                                               # + 2970 budget-ablation calls
python experiments/summarize_llm_diag.py       # Fig. 5 data + summary.json
python experiments/summarize_llm_budget.py     # Fig. 6 data + budget_stats.json (Table 4)
```

Three providers are used exactly as in the paper (DeepSeek-V3, Qwen-Plus,
GLM-4-Air); all calls go through standard OpenAI-compatible chat endpoints.
The frozen prompt, sampling (198 balanced SKAB windows — 33 normal and 33
faulty per valve-1, valve-2, and other-fault run, seed 42), retry policy
(transport/parse errors only, never resampling answers), and parsing logic
are embedded in the scripts for reviewer inspection. `experiments/exp_llm_diagnosis.py`
is the earlier 60-window pilot retained for provenance; the paper reports
the 198-window run.

## Lift reporting convention

The paper defines lift(X) = Pr(X | faulty) / Pr(X). For a pattern that
never occurs in normal windows this statistic is **finite**: it saturates
exactly at the inverse fault prevalence 1/Pr(faulty). The JSON libraries under
`results/` print `"inf"` for such patterns purely as a **flag** meaning "not
observed in normal windows"; it is not a value of the lift function, and among
exclusive patterns lift carries no ordinal information (ranking falls back to
anomalous-window support). This matches the convention stated in Section 3.5
of the paper.

## License

MIT, see [LICENSE](LICENSE). Benchmark datasets retain their own licenses and
are not redistributed here.

## Citing this repository

If you use this code or these reproducibility materials, please cite the
associated paper:

> Zhang, X., Yu, W., Yang, J., & Zhang, Y. (2026). Fault diagnosis of industrial
> sensor streams based on self-growing frequent-pattern evidence: Anytime
> threshold-free mining with LLM grounding. *Entropy*, 28(12), Article 1410.
> https://doi.org/10.3390/e28121410

### APA 7

```text
Zhang, X., Yu, W., Yang, J., & Zhang, Y. (2026). Fault diagnosis of industrial sensor streams based on self-growing frequent-pattern evidence: Anytime threshold-free mining with LLM grounding. Entropy, 28(12), Article 1410. https://doi.org/10.3390/e28121410
```

### MLA 9

```text
Zhang, Xinjiang, et al. “Fault Diagnosis of Industrial Sensor Streams Based on Self-Growing Frequent-Pattern Evidence: Anytime Threshold-Free Mining with LLM Grounding.” Entropy, vol. 28, no. 12, 2026, article 1410. MDPI, https://doi.org/10.3390/e28121410.
```

### Chicago author–date

```text
Zhang, Xinjiang, Wei Yu, Jun Yang, and Yalong Zhang. 2026. “Fault Diagnosis of Industrial Sensor Streams Based on Self-Growing Frequent-Pattern Evidence: Anytime Threshold-Free Mining with LLM Grounding.” Entropy 28 (12): 1410. https://doi.org/10.3390/e28121410.
```

### IEEE

```text
X. Zhang, W. Yu, J. Yang, and Y. Zhang, “Fault diagnosis of industrial sensor streams based on self-growing frequent-pattern evidence: Anytime threshold-free mining with LLM grounding,” Entropy, vol. 28, no. 12, Art. no. 1410, Dec. 2026, doi: 10.3390/e28121410.
```

### GB/T 7714—2015

```text
ZHANG Xinjiang, YU Wei, YANG Jun, et al. Fault diagnosis of industrial sensor streams based on self-growing frequent-pattern evidence: Anytime threshold-free mining with LLM grounding[J]. Entropy, 2026, 28(12): 1410. DOI: 10.3390/e28121410.
```

### BibTeX

```bibtex
@article{zhang2026fault,
  author  = {Zhang, Xinjiang and Yu, Wei and Yang, Jun and Zhang, Yalong},
  title   = {Fault Diagnosis of Industrial Sensor Streams Based on Self-Growing Frequent-Pattern Evidence: Anytime Threshold-Free Mining with LLM Grounding},
  journal = {Entropy},
  year    = {2026},
  volume  = {28},
  number  = {12},
  pages   = {1410},
  doi     = {10.3390/e28121410},
  url     = {https://doi.org/10.3390/e28121410}
}
```
