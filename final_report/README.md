# Final report

The five-page report and all three vector main figures are included.
Open `final_report.tex` as the main document in Overleaf, or compile with
TeX Live including `acmart`:

```sh
cd final_report
latexmk -pdf final_report.tex
```

The checked-in figure PDFs make Python, CUDA and model access unnecessary for
compiling. The rendered report is [`../docs/final_report.pdf`](../docs/final_report.pdf).
The local bibliography style preserves the upstream public-domain notice.

To regenerate the main result and trajectory figures with Matplotlib, choose
a new output directory:

```sh
python figures/make_main_figures.py --data figures/main_figures_data.json --out-dir regenerated
python make_shared_loop.py --out regenerated-loop
```

Historical plotting scripts are retained because the CPU regression tests
exercise them. Recomputing historical figures needs the original result archives;
those archives are separate from this source repository.
