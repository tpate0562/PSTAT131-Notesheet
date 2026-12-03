# PSTAT131-Notesheet

Midterm/final note sheet for PSTAT 131/231 (Fall 2026), built from `main.tex` + `cheatsheet.sty`.

**Build:** `latexmk main.tex` (runs pdflatex and makeindex with `ixgrid.ist`; see `latexmkrc`).

**Index:** every indexed term records its page and its cell on an invisible 8×11 grid (columns A–H,
rows 1–11, marked in the page margins), recomputed from the final layout on every compile.
Terms with many locations (≥ `\ixsubthreshold`, set in `main.tex`) are split into 1–2-word context
groups (definition, explained, example, dealing with, comparison, interpreting, code, pitfall,
practice exam, past midterm, homework, lab, slides, ...). Labels are assigned automatically from the
enclosing box type/title or from the source file (`\inputsection[label]{file}`); `\ixctx{label}`
overrides one box. The split uses the term counts saved by the previous run (`main.ixc`), so
latexmk may need an extra pass after large edits; it does this automatically.
