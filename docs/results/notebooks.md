# Notebooks

The notebooks are in the [repository](https://github.com/EOCoreINT/pyunwrap/tree/main/notebooks). Several need a GPU, the trained
model or data that is not in the repository. Read them on GitHub, or download and adapt them.

| Notebook | Content |
|---|---|
| [01 Train the released model](https://github.com/EOCoreINT/pyunwrap/blob/main/notebooks/01_train_v1_advanced.ipynb) | Calibration, training, simulated and real tests, trust levels |
| [02 Learn from real data](https://github.com/EOCoreINT/pyunwrap/blob/main/notebooks/02_train_v2_advanced.ipynb) | A second network that also uses real noise and closure. Not released |
| [03 Sites never seen](https://github.com/EOCoreINT/pyunwrap/blob/main/notebooks/03_out_of_domain_testbench.ipynb) | A test bench for other Sentinel-1 sites |
| [04 Closure correction](https://github.com/EOCoreINT/pyunwrap/blob/main/notebooks/04_closure_correction.ipynb) | Correcting cycles that closure proves wrong |
| [05 Upper Silesia](https://github.com/EOCoreINT/pyunwrap/blob/main/notebooks/05_case_study_silesia.ipynb) | The case study on this site |

To run them, install the package with its notebook tools:

```bash
pip install -e ".[hf,snaphu,notebooks]"
```

If you only want to see the method at work, the [Quick start](../getting-started/quickstart.md) is shorter and runs on a CPU.
