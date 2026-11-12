"""Check the delivered source tree without claiming MATLAB execution.

Usage: python check_source.py BASELINE CANDIDATE OUTPUT_JSON
Requires Pygments for lexical delimiter/block checks, not a MATLAB parser.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path

from pygments import lex
from pygments.lexers import MatlabLexer
from pygments.token import Comment, Error, Keyword, String


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def structure(path: Path) -> list[str]:
    delimiters: list[tuple[str, int]] = []
    blocks: list[tuple[str, int]] = []
    issues = []
    line = 1
    matching = {')': '(', ']': '[', '}': '{'}
    openers = {'function', 'if', 'for', 'parfor', 'while', 'try', 'switch',
               'classdef', 'properties', 'arguments', 'spmd'}
    for token, text in lex(path.read_text(), MatlabLexer()):
        if token in Comment or token in String:
            line += text.count('\n')
            continue
        if token in Error:
            issues.append(f'Lexer error at line {line}: {text!r}')
        if token in Keyword and not delimiters:
            word = text.strip()
            if word in openers:
                blocks.append((word, line))
            elif word == 'end':
                if blocks:
                    blocks.pop()
                else:
                    issues.append(f'Unmatched block end at line {line}')
        for char in text:
            if char in '([{':
                delimiters.append((char, line))
            elif char in ')]}':
                if not delimiters or delimiters[-1][0] != matching[char]:
                    issues.append(f'Unmatched {char} at line {line}')
                else:
                    delimiters.pop()
            elif char == '\n':
                line += 1
    issues.extend(f'Unclosed {char} from line {number}' for char, number in delimiters)
    issues.extend(f'Unclosed {word} from line {number}' for word, number in blocks)
    return issues


def local_links(path: Path) -> list[str]:
    text = re.sub(r'```.*?```', '', path.read_text(), flags=re.S)
    broken = []
    for target in re.findall(r'\[[^\]]+\]\(([^)]+)\)', text):
        target = target.strip('<>')
        if re.match(r'^[a-zA-Z]+:', target) or target.startswith('#'):
            continue
        filename = target.split('#', 1)[0]
        if filename and not (path.parent / filename).exists():
            broken.append(target)
    return broken


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('candidate', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    old = args.baseline.resolve()
    new = args.candidate.resolve()
    changed = sorted(p.relative_to(new) for p in new.rglob('*') if p.is_file()
                     and (not (old / p.relative_to(new)).is_file()
                          or digest(p) != digest(old / p.relative_to(new))))
    deleted = sorted(str(p.relative_to(old)) for p in old.rglob('*')
                     if p.is_file() and not (new / p.relative_to(old)).is_file())
    matlab = [p for p in changed if p.suffix == '.m']
    structure_issues = {str(p): issues for p in matlab if (issues := structure(new / p))}
    name_issues = []
    for p in matlab:
        first = (new / p).read_text().splitlines()[0]
        match = re.match(r'function\s+(?:(?:\[[^\]]+\]|\w+)\s*=\s*)?(\w+)', first)
        if not match or match.group(1) != p.stem:
            name_issues.append(str(p))
    critical = []
    for package in ('+embedding', '+diagnostics', '+metrics', '+performance', '+datareader'):
        for p in (old / package).rglob('*'):
            if p.is_file():
                rel = p.relative_to(old)
                critical.append({'path': str(rel), 'unchanged': (new / rel).is_file()
                                 and digest(p) == digest(new / rel)})
    new_broken = {}
    prior_broken = {}
    for p in changed:
        if p.suffix != '.md':
            continue
        before = set(local_links(old / p)) if (old / p).is_file() else set()
        after = set(local_links(new / p))
        if after - before:
            new_broken[str(p)] = sorted(after - before)
        if after & before:
            prior_broken[str(p)] = sorted(after & before)
    diff = subprocess.run(['git', '-c', 'core.whitespace=cr-at-eol', 'diff',
                           '--no-index', '--check', str(old), str(new)],
                          capture_output=True, text=True)
    report = {'scope': 'source-only; no MATLAB, Code Analyzer or graphics execution',
              'changed_matlab_files': [str(p) for p in matlab],
              'deleted_original_files': deleted, 'lexical_structure_issues': structure_issues,
              'declaration_name_issues': name_issues, 'new_broken_links': new_broken,
              'preexisting_broken_links': prior_broken, 'numerical_source_preservation': critical,
              'whitespace_findings': diff.stdout + diff.stderr, 'matlab_tests_run': False,
              'gramm_tests_run': False}
    report['passed'] = not any((deleted, structure_issues, name_issues, new_broken,
                                diff.stdout, diff.stderr)) and all(p['unchanged'] for p in critical)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    (args.output.parent / 'changed_matlab_files.txt').write_text(
        ''.join(str(p).replace('\\', '/') + '\n' for p in matlab))
    print(json.dumps({'passed': report['passed'], 'changed_matlab_files': len(matlab),
                      'preserved_numerical_files': len(critical),
                      'lexical_structure_issues': structure_issues, 'new_broken_links': new_broken,
                      'whitespace_findings': report['whitespace_findings']}, indent=2))
    raise SystemExit(0 if report['passed'] else 1)


if __name__ == '__main__':
    main()
