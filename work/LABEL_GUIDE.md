# Semantic index labels — guide for labelling agents

Project root: the repository root (the folder holding `main.tex`; quote paths, they may contain spaces).

The index lists every place a term is mentioned (page + grid cell). Frequent terms are split into
groups by a 1–2 word **context label** saying what *that particular mention* does with the term,
so the reader can skip irrelevant locations. Your job: read each listed mention IN CONTEXT and
give it the right label.

## How to label
Add the label in angle brackets right after the macro name — change NOTHING else:

    \ix{overfitting}                 ->  \ix<definition>{overfitting}
    \ixh{target leakage}             ->  \ixh<pitfall>{target leakage}
    \ixc{step\_dummy()}              ->  \ixc<in R>{step\_dummy()}
    \ixch[key]{recipe()}             ->  \ixch<in R>[key]{recipe()}      (label goes BEFORE [sort])
    (*@\ixch{predict()}@*)           ->  (*@\ixch<in R>{predict()}@*)    (inside code listings)

Do not edit any text, move macros, add/remove index entries, or add sort keys. Only your own files.

Find your mentions (file:line, canonical term, current label, the call):

    python3 tools/ixmentions.py sections/<file>.tex
    python3 tools/ixmentions.py sections/<file>.tex | awk -F'\t' '$3==""'     # still unlabelled

Label EVERY mention that command lists. (Labelling other \ix calls in your files is optional.)
Read enough surrounding text (the sentence, the bullet, the box and its title, the question) to
judge what the mention is doing for THAT term, not what the box is about overall.

## Label vocabulary (use exactly these spellings, no others)
| label | use when this mention ... |
|---|---|
| `main section` | is a hidden tag at the start of a section/subsection/box devoted to the term (the place to go first) |
| `definition` | says what the term is / means / how it works / its properties or assumptions |
| `formula` | gives an equation or calculation rule for it |
| `example` | shows a concrete instance: specific data, numbers, a worked computation, a demo |
| `interpretation` | explains how to read/interpret it or its value (coefficients, tables, plots, curves) |
| `comparison` | contrasts it with another method/term/setting |
| `choosing` | is about selecting or tuning it (choosing k, a threshold, a model, which variables) |
| `when to use` | gives conditions where it applies, helps, or fails |
| `dealing with` | says how to handle, fix, prevent, or reduce it (missing data, overfitting, leakage, collinearity, imbalance) |
| `pitfall` | describes a common mistake or misconception involving it |
| `in R` | is R code (or a sentence about R syntax) that uses it: function calls, arguments, packages |
| `R output` | the term appears in printed R output that is being shown/read |
| `exam question` | is in the PROMPT of an exam / practice-exam / homework / lab-activity question asking about it |
| `mention` | is a passing reference — the location says nothing substantive about the term |

Guidance:
- In practice-exam, past-midterm and homework material: mentions in the question prompt →
  `exam question`; mentions in the answer/solution/rubric → the label for what the answer does with
  the term (`pitfall`, `interpretation`, `dealing with`, `example`, ...).
- Code terms (`\ixc`/`\ixch`): in a listing or describing syntax → `in R`; in printed output →
  `R output`; in prose explaining what the function/argument does → `definition`; in a bug /
  mistake discussion → `pitfall` or `dealing with`.
- Be honest with `mention`: if a reader looking up the term would learn nothing new there, it is a
  `mention`. This label is what lets the reader skip locations, so use it whenever it fits.
- When two labels fit, pick the one a student looking up the term would care about most.

## Check before you finish
For each file you edited:

    tools/check_fragment.sh sections/<file>.tex distilled     # d*.tex and figs_atlas.tex
    tools/check_fragment.sh sections/<file>.tex raw           # raw_*.tex

Zero LaTeX errors required. Then confirm nothing is left unlabelled (awk command above prints
nothing). Delete the `work/tmp/chk.*` dirs you created. Do NOT run latexmk on main.tex and do not
commit — the coordinator builds and commits.

Final report: per file, mentions labelled and the count per label; anything you were unsure of.
