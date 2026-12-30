#!/usr/bin/env python3
"""Verify Markdown math/header hygiene, zero leaked local paths/emails/PDFs, and PYC_COUNT=0."""
import os
import re
import sys

if __debug__ is False:
    sys.stderr.write("ERROR: Optimization flags (-O / PYTHONOPTIMIZE) are forbidden.\n")
    sys.exit(2)


def check_balanced_math(path):
    txt = open(path, encoding='utf-8').read()
    # Strip fenced code blocks
    cleaned = re.sub(r'```.*?```', '', txt, flags=re.S)
    # Strip inline code spans
    cleaned = re.sub(r'`[^`\n]*`', '', cleaned)
    # Count $$ first
    dd = cleaned.count('$$')
    assert dd % 2 == 0, f'{path}: unbalanced $$ ({dd})'
    # Remove $$ blocks and count unescaped $
    no_dd = re.sub(r'\$\$.*?\$\$', '', cleaned, flags=re.S)
    no_esc = re.sub(r'\\\$', '', no_dd)
    sd = no_esc.count('$')
    assert sd % 2 == 0, f'{path}: unbalanced $ ({sd})'
    # Ensure no nested '### ' or '#### ' or '> ```math'
    assert not re.search(r'^[ \t]+### ', txt, flags=re.M), f'{path}: indented ### header'
    assert not re.search(r'^#### ', txt, flags=re.M), f'{path}: #### header'
    assert '> ```math' not in txt, f'{path}: forbidden blockquote math fence'


def main():
    leak_patterns = [
        re.compile(r'/' + r'pscratch' + r'/'),
        re.compile(r'/' + r'global' + r'/' + r'homes' + r'/'),
        re.compile(r'ghp' + r'_[A-Za-z0-9]{20,}'),
        re.compile(r'github_pat' + r'_[A-Za-z0-9_]{20,}'),
        re.compile(r'xhuang6' + r'@(?!users\.noreply\.github\.com)[A-Za-z0-9.-]+'),
    ]
    forbidden_ext = ('.pdf', '.tex', '.pyc', '.pyo', '.xml')
    pyc_count = 0
    leak_hits = 0
    bad_files = []

    for root, dirs, files in os.walk('.'):
        dirs[:] = [d for d in dirs if d != '.git']
        for fn in files:
            p = os.path.join(root, fn)
            if fn.endswith(('.pyc', '.pyo')):
                pyc_count += 1
            if fn.lower().endswith(forbidden_ext):
                bad_files.append(p)
            if fn.endswith(('.md', '.py', '.cpp', '.sh', '.json', '.jsonl')):
                try:
                    txt = open(p, encoding='utf-8').read()
                except Exception:
                    continue
                for pat in leak_patterns:
                    if pat.search(txt):
                        leak_hits += 1
                        print(f'LEAK HIT in {p}: {pat.pattern}')

    for md in ['README.md', 'proof.md', 'log.md']:
        if os.path.exists(md):
            check_balanced_math(md)

    if bad_files:
        print(f'FORBIDDEN FILES: {bad_files}')
        sys.exit(1)
    if pyc_count != 0 or leak_hits != 0:
        print(f'HYGIENE FAIL: PYC_COUNT={pyc_count} LEAK_HITS={leak_hits}')
        sys.exit(1)
    print(f'HYGIENE OK: PYC_COUNT={pyc_count} LEAK_HITS={leak_hits}')


if __name__ == '__main__':
    main()
