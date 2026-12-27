"""Shared Sep-Pilot visual defaults. No plotting packages in the API process."""


def figure_style():
    """Return private, JSON-native values for every author, retry and sandbox."""
    return {
        "name": "Sep-Pilot v1",
        "policy": "Defaults only. Explicit user style takes priority. Never reject a figure solely for style.",
        "colors": {
            "ink": "#162735", "axis": "#415565", "reference": "#91A7B5",
            "candidate": "#007469", "adsorption": "#AF265F", "diffusion": "#6348A0",
            "general": "#245579", "grid": "#DDE5EA", "background": "#FFFFFF",
        },
        "width_mm": {"single": 89, "wide": 180},
        "png_dpi": 500,
        "type_pt": {"tick": 8, "legend": 8, "label": 9, "title": 10, "panel": 10},
        "line_pt": {"axis": 0.75, "data": 1.5},
        "guide": (
            "Matplotlib defaults are preloaded. Read /inputs/figure_style.json for the same values. "
            "Use one color meaning throughout: for parent vs edit use reference vs candidate, "
            "or for mechanisms use adsorption vs diffusion. Pair colors with labels, markers or dashes. "
            "White canvas, uncluttered axes, short units, shared legend, bold lowercase panel letters. "
            "Align comparable axes. Show zero for linear bars. Keep missing distinct from zero. "
            "Use mathtext for chemical subscripts. Choose installed sans fonts with glyph coverage. "
            "Use constrained layout and check exported bounds for every label. Move long formulas to captions. Use 500 dpi when dimensions fit, otherwise resize or split. "
            "Follow the sandbox output contract and the user's requested chart type."
        ),
    }


def apply_style(style):
    """Run in a plot child only. Scripts remain free to override rcParams."""
    import matplotlib as mpl
    from matplotlib import font_manager

    colors, sizes, lines = style["colors"], style["type_pt"], style["line_pt"]
    installed = {font.name for font in font_manager.fontManager.ttflist}
    fonts = ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans",
             "PingFang SC", "Noto Sans CJK SC", "Source Han Sans SC", "Noto Sans CJK JP"]
    mpl.rcParams.update({
        "font.family": [font for font in fonts if font in installed] or ["sans-serif"],
        "font.size": sizes["tick"], "axes.labelsize": sizes["label"],
        "axes.titlesize": sizes["title"], "legend.fontsize": sizes["legend"],
        "xtick.labelsize": sizes["tick"], "ytick.labelsize": sizes["tick"],
        "text.color": colors["ink"], "axes.labelcolor": colors["ink"],
        "axes.edgecolor": colors["axis"], "axes.linewidth": lines["axis"],
        "xtick.color": colors["axis"], "ytick.color": colors["axis"],
        "lines.linewidth": lines["data"], "lines.markersize": 4,
        "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "axes.grid": False, "grid.color": colors["grid"],
        "figure.facecolor": colors["background"], "axes.facecolor": colors["background"],
        "axes.prop_cycle": mpl.cycler(color=[colors[k] for k in
            ("general", "candidate", "adsorption", "diffusion", "reference")]),
        "figure.figsize": (style["width_mm"]["wide"] / 25.4, 4.35),
        "svg.fonttype": "none", "pdf.fonttype": 42,
    })
