#!/usr/bin/env python3
"""List every mention (\\ix, \\ixh, \\ixc, \\ixch call) of the frequent index terms,
so each one can be given a semantic context label: \\ix<definition>{term}.

  python3 tools/ixmentions.py            # summary: frequent terms, unlabeled counts per file
  python3 tools/ixmentions.py FILE...    # every frequent-term mention in those files
  python3 tools/ixmentions.py --check    # exit 1 if any frequent-term mention lacks a label

"Frequent" = at least MIN_COUNT mentions in the sections main.tex includes (a little
below \\ixsubthreshold, so terms near the cut-off are labelled too)."""
import re, sys, collections, pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
MIN_COUNT = 8
CALL = re.compile(r'\\(ixch|ixc|ixh|ix)(?![A-Za-z])')


def balanced(s, i, open_c, close_c):
    """s[i] == open_c; return index just past the matching close_c."""
    depth = 0
    for j in range(i, len(s)):
        if s[j] == open_c:
            depth += 1
        elif s[j] == close_c:
            depth -= 1
            if depth == 0:
                return j + 1
    return -1


def parse_calls(text):
    for m in CALL.finditer(text):
        i = m.end()
        label = sort = None
        if i < len(text) and text[i] == '<':
            j = text.index('>', i)
            label, i = text[i + 1:j], j + 1
        if i < len(text) and text[i] == '[':
            j = balanced(text, i, '[', ']')
            sort, i = text[i + 1:j - 1], j
        if i >= len(text) or text[i] != '{':
            continue
        j = balanced(text, i, '{', '}')
        if j < 0:
            continue
        yield m.start(), j, m.group(1), label, text[i + 1:j - 1]


def aliases():
    amap = {}
    for line in open(ROOT / 'index_aliases.tex', encoding='utf-8'):
        if line.lstrip().startswith('%'):
            continue
        for m in re.finditer(r'\\ixalias\{', line):
            i = m.end() - 1
            j = balanced(line, i, '{', '}')
            k = balanced(line, j, '{', '}')
            amap[line[i + 1:j - 1]] = line[j + 1:k - 1]
    return amap


def included_sections():
    main = open(ROOT / 'main.tex', encoding='utf-8').read()
    main = '\n'.join(l.split('%')[0] for l in main.splitlines())
    return [ROOT / 'sections' / (n + '.tex') for n in re.findall(r'\\inputsection(?:\[[^\]]*\])?\{([^}]*)\}', main)]


def mentions():
    amap = aliases()
    out = []
    for path in included_sections():
        if not path.exists():
            continue
        text = path.read_text(encoding='utf-8')
        starts = [0] + [m.end() for m in re.finditer('\n', text)]
        for a, b, kind, label, term in parse_calls(text):
            canon = amap.get(term, term)
            key = ('code: ' if kind in ('ixc', 'ixch') else '') + canon
            line = next(n for n in range(len(starts), 0, -1) if starts[n - 1] <= a)
            out.append(dict(file=path.relative_to(ROOT).as_posix(), line=line, kind=kind,
                            label=label, term=term, key=key, call=text[a:b]))
    return out


def main():
    ms = mentions()
    counts = collections.Counter(m['key'] for m in ms)
    freq = {k for k, c in counts.items() if c >= MIN_COUNT}
    fm = [m for m in ms if m['key'] in freq]
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    if '--check' in sys.argv:
        missing = [m for m in fm if not m['label']]
        for m in missing:
            print(f"{m['file']}:{m['line']}: {m['call']}")
        print(f'{len(missing)} of {len(fm)} frequent-term mentions lack a label')
        sys.exit(1 if missing else 0)
    if args:
        want = {pathlib.Path(a).as_posix().split('sections/')[-1] for a in args}
        for m in fm:
            if m['file'].split('sections/')[-1] in want:
                lab = f"<{m['label']}>" if m['label'] else ''
                print(f"{m['file']}:{m['line']}\t{m['key']}\t{lab}\t{m['call']}")
        return
    print(f'{len(freq)} frequent terms (>= {MIN_COUNT} mentions), {len(fm)} mentions')
    for k in sorted(freq, key=lambda k: -counts[k]):
        print(f'  {counts[k]:3d}  {k}')
    per_file = collections.Counter(m['file'] for m in fm if not m['label'])
    print('\nunlabeled frequent-term mentions per file:')
    for f, c in sorted(per_file.items()):
        print(f'  {c:4d}  {f}')


if __name__ == '__main__':
    main()
