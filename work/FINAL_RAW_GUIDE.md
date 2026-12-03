# Part IV (raw final material) — guide for raw-section agents

Read `work/FINAL_SHEET_GUIDE.md` first (it points to AGENT_GUIDE.md and LABEL_GUIDE.md). Everything there
applies, including: label EVERY index call; edit only your files; check with
`tools/check_fragment.sh sections/<file>.tex raw`.

## What Part IV is
The midterm sheet's Part II = raw transcription of the sources, trimmed to ONLY what the distilled part
does not cover, then compressed (see `work/DEDUPE_GUIDE.md` and `work/COMPRESS_GUIDE.md`, which
describe those two passes; read both). Part IV does the same for the final material, written directly in
the trimmed + compressed form. Look at the midterm's raw sections for the target look:
`sections/raw_s1a.tex`, `raw_s3a.tex`, `raw_lab2.tex`, `raw_hw.tex`.

## How
1. Read ALL of Part III first: `sections/f1_resampling.tex f2_regularization.tex f3_trees.tex
   f4_unsupervised.tex f5_rcode.tex f6_exam.tex f7_practice_final.tex`, plus the figure-atlas captions
   in `sections/figs_{resampling,regularization,trees,unsupervised}.tex`.
2. Go through your source slide by slide / section by section (the detailed notes in `final/notes/` are a
   near-transcription; check the slide images `work/render/slides{4..7}/pNNN.png` when anything is unclear).
   For each fact, number, example, table, code line, output value or figure detail ask: "Is this already
   in Part III (any wording)?" Covered -> drop. Partly covered -> keep only the uncovered part. Not
   covered -> keep, faithful to the source, in terse compressed form.
3. Structure: `\section{Slide Set 4 --- Resampling, tuning, model comparison}` etc.; under it
   `\slide{4}{12}{title}` headers (merge consecutive slides: `\slide{4}{12--14}{...}`); `\fig{}` only for
   figure details not stated in Part III or the atlas. Labs/HW: `\subsection` per lab section, kept code
   in `rcode`, kept output in `routput`. First line under each `\section`:
   `{\color{figgray}\itshape [Covered in Part III, omitted: S4.1--3, S4.7, ...]}` listing what you dropped entirely.
4. No proofs/derivation algebra, no filler, no pleasantries, no package-loading boilerplate, no RStudio
   UI instructions. Keep every distinct number, definition, answer choice, prompt, code line with distinct
   behaviour and output value that Part III lacks. When unsure whether something is covered, KEEP it.
5. Homework: prompts compressed but unambiguous, with each question's key answer/number from
   `final/solutions/homework/hw{4,5}_solutions.md` where Part III (f6) does not already give it.
6. Index the kept material (labels on every call). Typical density: 2-6 terms per slide/chunk.

Target sizes are in your task. Final report: per file, the check's page count and the list of slides /
sections omitted as covered; anything uncertain.
