.PHONY: all lean pdf html fig clean

all: lean pdf

lean:
	lake build

fig: docs/figs/fig-channels.pdf docs/figs/fig-channels.svg

docs/figs/fig-channels.pdf: docs/figs/fig-channels.tex
	pdflatex -interaction=nonstopmode -halt-on-error -output-directory=docs/figs docs/figs/fig-channels.tex

docs/figs/fig-channels.svg: docs/figs/fig-channels.pdf
	dvisvgm --pdf --no-fonts -o $@ $<

pdf: docs/figs/fig-channels.pdf
	quarto render docs/essay.qmd --to pdf
	cp docs/essay.pdf grounding-necessity.pdf

html: docs/figs/fig-channels.svg
	quarto render docs/essay.qmd --to html

clean:
	rm -f docs/figs/fig-channels.aux docs/figs/fig-channels.log docs/figs/fig-channels.pdf docs/figs/fig-channels.svg
	rm -f docs/essay.pdf docs/essay.html grounding-necessity.pdf
	rm -rf docs/essay_files
