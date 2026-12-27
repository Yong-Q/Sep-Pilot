# Sep-Pilot scientific figures

The planner passes the user's visual brief, source steps and a fresh output directory to `generate_result_figures`. The analyst sees the actual data and the project style before writing Python. It chooses the chart and may override every visual default. A follow-up brief such as “use grayscale, distinguish the gases with circles and triangles, and use a single column” takes priority. Preserve those choices when repairing an attempt.

## Sep-Pilot v1

| Element | Default |
|---|---|
| Parent and candidate | Slate `#91A7B5` and teal `#007469`. Pair color with a label, marker or line pattern. Use the darker axis color for small parent markers. |
| Adsorption and transport | Rose `#AF265F` and violet `#6348A0`. Use these in headings if the series already encode structures. |
| Other series | Blue `#245579` first. Keep identical meanings across panels. |
| Canvas and axes | White background, ink `#162735`, axes `#415565`, optional light grid `#DDE5EA`. |
| Typography | Available sans serif, with Arial preferred. Axis labels 9 pt, ticks and legends 8 pt, titles and bold lowercase panel letters 10 pt. Use mathtext for formulas. |
| Line widths | Axes 0.75 pt, data 1.5 pt. |
| Size | Single column 89 mm or wide 180 mm. A wide panel is about 7.09 inches. |
| PNG | Aim for 500 dpi. The plot worker scales the default for wide canvases to fit the 4096-pixel limit. Explicit export DPI takes priority. |
| Editable exports | SVG with text and PDF with TrueType fonts through the general analysis sandbox. Keep the exact script and input data. |

Use one visual encoding per variable. For example, place paired parent and edited structures on the same scale and separate model predictions into labeled panels. Keep a physical reference such as a ratio of one visible where meaningful. Distinguish missing data from zero and predictions from measurements. Linear bars start at zero. Label the units, methods, conditions and uncertainty relevant to the comparison. Long explanations belong in the caption.

## Using the style

[The Python profile](../agents/figure_style.py) supplies both the author request and the read-only file `/inputs/figure_style.json`. Every attempt records its profile hash and implementation hashes. Those identify the initial settings. The retained script and actual image show what was rendered.

The dedicated plot sandbox applies Matplotlib defaults automatically and publishes PNGs. For PDF or SVG, assign `run_analysis_sandbox` to an analyst or communicator with the requested filenames declared as file outputs. Load the same defaults explicitly in that script.

```python
import json
import runpy
from pathlib import Path

style = json.loads(Path("/inputs/figure_style.json").read_text())
runpy.run_path("/code/figure_style.py")["apply_style"](style)
# Read the declared inputs, then create and save the requested figure.
```

The general data sandbox loads no plotting libraries unless the script requests them. Both paths retain the inputs, script, logs and manifest. Use a new directory for each attempt.

## Review and recovery

The plot worker accepts one to eight regular PNG files in `/output`, up to 4096 pixels per side and 16 MiB per image. Read `/inputs/output_contract.json` for runtime limits. The analyst receives the previous code and concrete diagnostics when a correction is needed.

The visual reviewer compares actual PNGs to source evidence when the provider supports image input. A clipped observation, unreadable overlap or explicit contradiction needs correction. A preference for another color or layout is advisory. The report can reuse the exact reviewed PNG bytes. Visual approval does not establish physical convergence or scientific validity. An unavailable sandbox or reviewer remains visible in the receipt.
