# Rebuild the figures

Run `python reproduce.py --full --figures` in the repository root to verify the saved measurements, recompute plot coordinates and build the nine vector PDFs in `build/figures/`.

To compile one plot directly from its checked-in TikZ sources, run `pdflatex -halt-on-error fig3.tex` in this directory. Replace `3` with any number from 1 to 9. Use a TeX installation with the standalone class and PGFPlots.

| Figure | Subject | Source |
| --- | --- | --- |
| 1 | Prediction loss, bit exchange and recovery | [overview_plot.tex](overview_plot.tex) |
| 2 | Endpoint interventions and repair | [extremeplot.tex](extremeplot.tex) |
| 3 | Layer prediction and held-out sensitivity | [profile.tex](profile.tex) |
| 4 | Centering by head and checkpoint | [centering_plot.tex](centering_plot.tex) |
| 5 | Label reassignment on a fixed grid | [intervene.tex](intervene.tex) |
| 6 | A common offset across a block | [origin_demo.tex](origin_demo.tex) |
| 7 | Grid collapse and block mass | [caseplot.tex](caseplot.tex) |
| 8 | Moving inner and outer levels independently | [sweepplot.tex](sweepplot.tex) |
| 9 | Changing reader distance | [layerplot.tex](layerplot.tex) |

[coordinates.py](coordinates.py) rebuilds additional coordinates and [main_panels.py](main_panels.py) regenerates the three main plots and the numeric inputs for Tables 4 and 6. The [reproduction guide](../docs/reproduction.md) explains the archived measurements.
