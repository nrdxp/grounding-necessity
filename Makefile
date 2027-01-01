.PHONY: all lean pdf paper2 pdfs html fig clean

all: lean pdfs

lean:
	lake build

fig: docs/figs/fig-channels.pdf docs/figs/fig-channels.svg docs/figs/fig-routing.pdf docs/figs/fig-experiments.pdf docs/figs/fig-paper3-experiments.pdf

docs/figs/fig-channels.pdf: docs/figs/fig-channels.tex
	pdflatex -interaction=nonstopmode -halt-on-error -output-directory=docs/figs docs/figs/fig-channels.tex

docs/figs/fig-channels.svg: docs/figs/fig-channels.pdf
	dvisvgm --pdf --no-fonts -o $@ $<

docs/figs/fig-routing.pdf: docs/figs/fig-routing.tex
	pdflatex -interaction=nonstopmode -halt-on-error -output-directory=docs/figs docs/figs/fig-routing.tex

docs/figs/fig-experiments.pdf: docs/figs/fig-experiments.tex
	pdflatex -interaction=nonstopmode -halt-on-error -output-directory=docs/figs docs/figs/fig-experiments.tex

docs/figs/fig-paper3-experiments.pdf: docs/figs/fig-paper3-experiments.tex
	pdflatex -interaction=nonstopmode -halt-on-error -output-directory=docs/figs docs/figs/fig-paper3-experiments.tex

pdf: docs/figs/fig-channels.pdf
	quarto render docs/paper.qmd --to pdf
	cp docs/paper.pdf grounding-necessity.pdf

paper2: docs/figs/fig-routing.pdf docs/figs/fig-experiments.pdf
	cd docs && \
		TEXINPUTS=.:./tmlr: BSTINPUTS=.:./tmlr: pdflatex -interaction=nonstopmode -halt-on-error routing-compression.tex && \
		TEXINPUTS=.:./tmlr: BSTINPUTS=.:./tmlr: bibtex routing-compression && \
		TEXINPUTS=.:./tmlr: BSTINPUTS=.:./tmlr: pdflatex -interaction=nonstopmode -halt-on-error routing-compression.tex && \
		TEXINPUTS=.:./tmlr: BSTINPUTS=.:./tmlr: pdflatex -interaction=nonstopmode -halt-on-error routing-compression.tex
	cp docs/routing-compression.pdf routing-compression.pdf

pdfs: pdf paper2

html: docs/figs/fig-channels.svg
	quarto render docs/paper.qmd --to html

clean:
	rm -f docs/figs/fig-channels.aux docs/figs/fig-channels.log docs/figs/fig-channels.pdf docs/figs/fig-channels.svg
	rm -f docs/figs/fig-routing.aux docs/figs/fig-routing.log docs/figs/fig-routing.pdf
	rm -f docs/figs/fig-experiments.aux docs/figs/fig-experiments.log docs/figs/fig-experiments.pdf
	rm -f docs/figs/fig-paper3-experiments.aux docs/figs/fig-paper3-experiments.log docs/figs/fig-paper3-experiments.pdf
	rm -f docs/paper.pdf docs/paper.html grounding-necessity.pdf
	rm -f docs/routing-compression.aux docs/routing-compression.bbl docs/routing-compression.blg \
		docs/routing-compression.log docs/routing-compression.out docs/routing-compression.pdf routing-compression.pdf
	rm -rf docs/paper_files
