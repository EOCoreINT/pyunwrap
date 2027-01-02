# Analytics and reports

Tools to look inside a result: residues, gradients, errors, charts, maps and a report.

## Statistics of a scene

```{code-block} python
:class: gf-in

from pyunwrap.analytics.phase_stats import analyze_scene
from pyunwrap.synthetic.generator import InSARSyntheticGenerator

sample = InSARSyntheticGenerator(size=128, pixel_spacing_m=40.0, seed=0).generate_sample("gaussian_bowl")
report = analyze_scene(sample.wrapped_phase, sample.unwrapped_phase, sample.unwrapped_phase)

print("steps above half a cycle: %.1f %% of pixels" % report["gradient_analysis"]["pct_nyquist_violations"])
print("residues added by the unwrapping:", report["residues"]["spurious_residue_pixels"])
```

```{code-block} text
:class: gf-print

steps above half a cycle: 13.1 % of pixels
residues added by the unwrapping: 0
```

| Function | Tells you |
|---|---|
| `detect_residues` | Where the phase does not add up around a small loop. Classical unwrapping fails near such points |
| `nyquist_violation_map` | Where the phase changes by more than half a cycle per pixel |
| `compute_error_distribution` | The error against a known truth |
| `analyze_scene` | All of these in one dictionary |

Adding whole cycles can never add a residue, so that number stays at 0 for any method that keeps the measured phase.

## Charts

The functions in `pyunwrap.visualization` return Plotly figures that you can turn and zoom:

```python
from pyunwrap.visualization.phase_plots import plot_heatmap, plot_phase_surface_3d

plot_phase_surface_3d(unwrapped, title="Unwrapped phase").show()
plot_heatmap(p_err[0], title="Error probability", zmin=0, zmax=1).write_html("error.html")
```

`visualization.maps.build_phase_comparison_map` puts the wrapped and the unwrapped phase on a web map with a slider between them. It
needs `pip install "pyunwrap-insar[maps]"` and a raster with a coordinate system.

## What the network looks at

```python
from pyunwrap.analytics.explainability import grad_cam, integrated_gradients

saliency = grad_cam(model, tile)                      # tile: a tensor of shape (1, 3, rows, columns)
share = integrated_gradients(model, tile).channel_importance
```

`grad_cam` shows which areas influence the prediction. `integrated_gradients` shares the influence between phase, coherence and
amplitude. Both describe the network. They do not prove that a prediction is right.

(html-report)=
## HTML report

`PhaseUnwrapper` can write a report with statistics, charts and a map:

```python
result = unwrapper.unwrap(
    "wrapped_phase.tif", "coherence.tif", "amplitude.tif", tile_size=256,
    generate_report=True, report_out_dir="report/",
)
```

Open `report/report.html` in a browser. If a part cannot be made, the report leaves it out and the unwrapping itself is not
affected.

## Compare methods on simple scenes

`analytics.benchmark` compares a network, SNAPHU and the first hybrid on a few synthetic scenes, from easy to hard. It belongs to the
first generation and has no result for *no unwrapping*. For a fair test use the calls in
[Train your own model](training.md#test).
