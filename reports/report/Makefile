PYTHON ?= python
LATEX ?= xelatex

.PHONY: report tables
report: main.pdf

tables:
	$(PYTHON) make_tables.py

main.pdf: tables
	$(LATEX) -no-shell-escape -interaction=nonstopmode -halt-on-error main.tex
	$(LATEX) -no-shell-escape -interaction=nonstopmode -halt-on-error main.tex
