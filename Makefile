.PHONY: sync test figs pdf pdf-ja pdf-all clean-tex

sync:
	uv sync

test:
	uv run python -m unittest discover -s tests -v

figs:
	uv run python generate_figures.py

pdf:
	cd paper && latexmk -pdf -bibtex -interaction=nonstopmode M2026N.tex

pdf-ja:
	cd paper && latexmk -lualatex -bibtex -interaction=nonstopmode M2026N-ja.tex

pdf-all: pdf pdf-ja

clean-tex:
	cd paper && latexmk -c M2026N.tex M2026N-ja.tex
