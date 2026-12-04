# CS 1840 mini-project presentation draft

Compile `main.tex` with pdfLaTeX or upload the ZIP to Overleaf. The `figures/` directory contains the vector charts used in the presentation. Add the group members' names to the title slide before presenting. The first ten slides are the talk; slides 11–13 are backups.

The charts use the supplied analysis-improvements snapshot (11ef97a), with 80 V1 and 40 V2 completed runs. The figure script accepts the reorganized repository's `results` directory: `python regenerate_figures.py /path/to/results`. Requires numpy, pandas, matplotlib. It uses evaluation-return AUC over 20k–1M (not the original training-return AUC); V1 and V2 are kept separate. No alias results were present in the supplied snapshot.

Suggested timing (9:30 total): slides 1–2, 1:00; slide 3, 1:15; slide 4, 1:00; slide 5, 1:00; slide 6, 1:00; slide 7, 1:15; slide 8, 1:15; slide 9, 1:00; slide 10, 0:45. Rehearse and adjust.
