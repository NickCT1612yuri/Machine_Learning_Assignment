# Banking77 report

`main.tex` compiles `main.pdf` and includes the cover from `titlepage.tex`
and the manuscript from `sections/`. `hcmut.sty` sets the A4 margins, ruled
header and footer, and booktabs table style of the supplied `main (6).pdf`.
`Images/` holds the HCMUT logo. `generated/` holds the tables and figures
that `make_tables.py` builds from the saved experiment records.
[Reference branch](https://github.com/NickCT1612yuri/Machine_Learning_Assignment/tree/nick/banking77-latex-report/reports/report).

Section 5.4 and Table 9 contain the official-test comparison for Banking77,
AG News and Rotten Tomatoes. Appendix A contains the Banking77 validation
tables, epoch history, test diagnostics and all 77 intent-level results.
The full validation grid and per-model results are in `reports/results/`.

## Build

Install Times New Roman and XeLaTeX, then run `make` from `reports/report/`.
The command regenerates tables and figures and runs XeLaTeX twice to resolve
the contents and cross-references. In PowerShell, the equivalent commands are

~~~powershell
python make_tables.py
xelatex -no-shell-escape -halt-on-error -interaction=nonstopmode main.tex
xelatex -no-shell-escape -halt-on-error -interaction=nonstopmode main.tex
~~~

With Tectonic and Times New Roman installed, run `python make_tables.py`
followed by `tectonic --untrusted main.tex` from the same folder.

## Submission fields

Fill in the confirmed instructor and student details in `titlepage.tex`. Add
the confirmed contributions and collaboration evidence in `sections/08_team.tex`.
