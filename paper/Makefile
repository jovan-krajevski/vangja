# Build the two manuscripts. Run `python paper/generate_tables.py` first.
LATEXMK ?= latexmk -pdf -interaction=nonstopmode -halt-on-error

.PHONY: all main jss clean

all: main jss

main:
	cd main && $(LATEXMK) paper.tex

jss:
	cd jss && $(LATEXMK) paper.tex

clean:
	cd main && $(LATEXMK) -C paper.tex || true
	cd jss && $(LATEXMK) -C paper.tex || true
