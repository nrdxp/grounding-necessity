.PHONY: all lean pdf paper2 paper3 pdfs html fig clean

all: lean pdfs

lean:
	lake build

fig: docs/figs/fig-channels.pdf docs/figs/fig-channels.svg docs/figs/fig-routing.pdf docs/figs/fig-experiments.pdf docs/figs/fig-aggregation.pdf docs/figs/fig-paper3-experiments.pdf

docs/figs/fig-channels.pdf: docs/figs/fig-channels.tex
	pdflatex -interaction=nonstopmode -halt-on-error -output-directory=docs/figs docs/figs/fig-channels.tex

docs/figs/fig-channels.svg: docs/figs/fig-channels.pdf
	dvisvgm --pdf --no-fonts -o $@ $<

docs/figs/fig-routing.pdf: docs/figs/fig-routing.tex
	pdflatex -interaction=nonstopmode -halt-on-error -output-directory=docs/figs docs/figs/fig-routing.tex

docs/figs/fig-experiments.pdf: docs/figs/fig-experiments.tex
	pdflatex -interaction=nonstopmode -halt-on-error -output-directory=docs/figs docs/figs/fig-experiments.tex

docs/figs/fig-aggregation.pdf: docs/figs/fig-aggregation.tex
	pdflatex -interaction=nonstopmode -halt-on-error -output-directory=docs/figs docs/figs/fig-aggregation.tex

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

paper3: docs/figs/fig-aggregation.pdf docs/figs/fig-paper3-experiments.pdf
	cd docs && \
		TEXINPUTS=.:./tmlr: BSTINPUTS=.:./tmlr: pdflatex -interaction=nonstopmode -halt-on-error witnessing-consensus.tex && \
		TEXINPUTS=.:./tmlr: BSTINPUTS=.:./tmlr: bibtex witnessing-consensus && \
		TEXINPUTS=.:./tmlr: BSTINPUTS=.:./tmlr: pdflatex -interaction=nonstopmode -halt-on-error witnessing-consensus.tex && \
		TEXINPUTS=.:./tmlr: BSTINPUTS=.:./tmlr: pdflatex -interaction=nonstopmode -halt-on-error witnessing-consensus.tex
	cp docs/witnessing-consensus.pdf witnessing-consensus.pdf

pdfs: pdf paper2 paper3

html: docs/figs/fig-channels.svg
	quarto render docs/paper.qmd --to html

clean:
	rm -f docs/figs/fig-channels.aux docs/figs/fig-channels.log docs/figs/fig-channels.pdf docs/figs/fig-channels.svg
	rm -f docs/figs/fig-routing.aux docs/figs/fig-routing.log docs/figs/fig-routing.pdf
	rm -f docs/figs/fig-experiments.aux docs/figs/fig-experiments.log docs/figs/fig-experiments.pdf
	rm -f docs/figs/fig-aggregation.aux docs/figs/fig-aggregation.log docs/figs/fig-aggregation.pdf
	rm -f docs/figs/fig-paper3-experiments.aux docs/figs/fig-paper3-experiments.log docs/figs/fig-paper3-experiments.pdf
	rm -f docs/paper.pdf docs/paper.html grounding-necessity.pdf
	rm -f docs/routing-compression.aux docs/routing-compression.bbl docs/routing-compression.blg \
		docs/routing-compression.log docs/routing-compression.out docs/routing-compression.pdf routing-compression.pdf
	rm -f docs/witnessing-consensus.aux docs/witnessing-consensus.bbl docs/witnessing-consensus.blg \
		docs/witnessing-consensus.log docs/witnessing-consensus.out docs/witnessing-consensus.pdf witnessing-consensus.pdf
	rm -rf docs/paper_files
