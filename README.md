# PSTAT131-Notesheet

Midterm/final note sheet for PSTAT 131/231 (Fall 2026), built from `main.tex` + `cheatsheet.sty`.

**Build:** `latexmk main.tex` (runs pdflatex and makeindex with `ixgrid.ist`; see `latexmkrc`).

**Index:** every indexed term records its page and its cell on an invisible 8×11 grid (columns A–H,
rows 1–11, marked in the page margins), recomputed from the final layout on every compile.
Terms with many locations (≥ `\ixsubthreshold`, set in `main.tex`) are split into 1–2-word context
groups, so you can skip the irrelevant ones. Each mention of a frequent term carries a semantic label,
written as `\ix<label>{term}` (also `\ixh`, `\ixc`, `\ixch`), chosen by reading that mention in context:
main section, definition, formula, example, interpretation, comparison, choosing, when to use,
dealing with, pitfall, in R, R output, exam question, mention (a passing reference you can skip).
The vocabulary and rules are in `work/LABEL_GUIDE.md`. `python3 tools/ixmentions.py --check` lists any
frequent-term mention that still lacks a label, and `python3 tools/ixmentions.py FILE` lists a file's
mentions. An unlabelled mention falls back to a label based on its box or source file (explained, code,
practice exam, slides, ...). The split uses the term counts saved by the previous run (`main.ixc`), so
latexmk may need an extra pass after large edits; it does this automatically.
