PYTHON ?= python
LATEX ?= xelatex

.PHONY: report
report: main.pdf

main.pdf: main.tex titlepage.tex hcmut.sty sections/*.tex make_tables.py ../results/test_results.csv ../results/cross_dataset/comparison.csv
	$(PYTHON) make_tables.py
	$(LATEX) -no-shell-escape -interaction=nonstopmode -halt-on-error main.tex
	$(LATEX) -no-shell-escape -interaction=nonstopmode -halt-on-error main.tex
