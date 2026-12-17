"""One matplotlib style for every plot of the thesis.

Problem: each generator set its own rcParams, so math came out in Computer Modern in four
figures and in DejaVu Sans in the others, next to body text that is always Computer Modern.
Every generator calls ``apply()`` once, before drawing; the palette below is the one of
``chapters/data/visualStyle.tex`` (Okabe & Ito 2008), with the same RGB values.
"""

import matplotlib

# Okabe-Ito, RGB 0-255 exactly as in chapters/data/visualStyle.tex
OKABE_RGB = {
    "orange": (230, 159, 0),
    "skyblue": (86, 180, 233),
    "green": (0, 158, 115),
    "yellow": (240, 228, 66),
    "blue": (0, 114, 178),
    "vermillion": (213, 94, 0),
    "purple": (204, 121, 167),
    "grey": (166, 166, 166),
}
OKABE = {k: tuple(c / 255 for c in v) for k, v in OKABE_RGB.items()}

# order of the automatic colour cycle: the most CVD-robust pair first
CYCLE = ["blue", "orange", "green", "vermillion", "skyblue", "purple", "yellow", "grey"]


def apply():
    """Set the shared rcParams: embedded TrueType fonts, DejaVu Sans text, Computer Modern
    math (the body's math font), the Okabe-Ito cycle. Titles stay normal weight:
    bold panel titles collided in the three-panel figures."""
    rc = matplotlib.rcParams
    rc["pdf.fonttype"] = 42
    rc["ps.fonttype"] = 42
    rc["font.family"] = "DejaVu Sans"
    rc["mathtext.fontset"] = "cm"
    rc["axes.prop_cycle"] = matplotlib.cycler(color=[OKABE[k] for k in CYCLE])
