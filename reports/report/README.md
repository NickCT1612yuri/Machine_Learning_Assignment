# Report (LaTeX, HCMUT template)

The layout follows **main (6).pdf** and the
[reference branch](https://github.com/NickCT1612yuri/Machine_Learning_Assignment/tree/nick/banking77-latex-report/reports/report).

| Path | Purpose |
| --- | --- |
| main.tex | XeLaTeX entry point with Times New Roman and automatic contents |
| hcmut.sty | A4 margins, logo header, ruled footer and table style |
| titlepage.tex | Double blue cover frame and blank instructor and student fields |
| sections/ | Named sections in the order used by the reference branch |
| Images/ | HCMUT logo and group images |
| generated/ | Tables and figures derived from measured results |
| make_tables.py | Regenerate report assets from local results |
| Makefile | Build main.pdf with XeLaTeX |

Keep Images/, sections/ and generated/ next to main.tex. Fill the cover
fields in titlepage.tex and the contribution table and evidence box in
sections/08_team.tex. Compile with XeLaTeX and Times New Roman.
Run make from the report folder, or run the following with XeLaTeX installed.

~~~powershell
python make_tables.py
xelatex -no-shell-escape -halt-on-error -interaction=nonstopmode main.tex
xelatex -no-shell-escape -halt-on-error -interaction=nonstopmode main.tex
~~~

The external table contains measured hybrid TF-IDF scores for NB, Logistic
Regression and Linear SVM on AG News and Rotten Tomatoes. Banking77 results
include all model families. External frozen and fine-tuned BGE scores are pending.
