# Testing

```bash
git clone https://github.com/EOCoreINT/pyunwrap.git
cd pyunwrap
pip install -e ".[dev]"
pytest -m "not slow"
```

Without `-m "not slow"` the full suite also trains a small network from end to end.

| File | Tests |
|---|---|
| `test_tile_joining.py` | Joining of tiles, empty corners and separate parts |
| `test_model.py`, `test_losses.py` | The network and the losses |
| `test_synthetic.py`, `test_real_injection.py` | The first simulator and deformation added to real data |
| `test_physics.py` | Residues, gradients and explanations |
| `test_hybrid.py`, `test_hybrid_cli.py` | The first hybrid and its command |
| `test_trainer.py`, `test_curriculum.py` | The first trainer |
| `test_benchmark.py`, `test_snaphu_integration.py` | The benchmark and SNAPHU. Parts are skipped if SNAPHU is not installed |
| `test_pipeline.py` | The whole chain of the first generation |
| `test_pypi_readme.py` | The README for PyPI matches the main one |

The tests use fixed random seeds and need no downloads of data. On GitHub they run on Python 3.10, 3.11 and 3.12 for every change.

## Test the documentation

The examples with printed output on this site are run by a script, which compares what they print with the page:

```bash
pip install -e ".[hf,snaphu]" matplotlib
python docs/tools/run_examples.py
```

It needs access to the model for the pages that use it. Build the site with:

```bash
pip install -r docs/requirements.txt
sphinx-build -W -b html docs docs/_build/html
```
