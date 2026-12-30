#!/usr/bin/env python3
"""Build or verify deterministic SHA-256 manifest.json."""
import hashlib
import json
import os
import sys

if __debug__ is False:
    sys.stderr.write("ERROR: Optimization flags (-O / PYTHONOPTIMIZE) are forbidden.\n")
    sys.exit(2)


def collect_files():
    out = []
    for root, dirs, files in os.walk('.'):
        dirs[:] = sorted(d for d in dirs if d not in ('.git', '__pycache__'))
        for fn in sorted(files):
            rel = os.path.relpath(os.path.join(root, fn), '.').replace('\\', '/')
            if rel == 'manifest.json' or rel.endswith(('.pyc', '.pyo')):
                continue
            out.append(rel)
    return sorted(out)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(65536), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else 'verify'
    if mode == 'build':
        files = collect_files()
        entries = {rel: {'bytes': os.path.getsize(rel), 'sha256': sha256_file(rel)} for rel in files}
        doc = {'problem': 'PC-1709', 'schema': 'sha256-manifest/1', 'file_count': len(entries), 'files': entries}
        with open('manifest.json', 'w') as fh:
            json.dump(doc, fh, indent=2, sort_keys=True)
            fh.write('\n')
        print(f'MANIFEST BUILT: {len(entries)} files')
    else:
        doc = json.load(open('manifest.json'))
        expected = doc['files']
        actual_files = collect_files()
        if actual_files != sorted(expected.keys()):
            missing = sorted(set(expected.keys()) - set(actual_files))
            extra = sorted(set(actual_files) - set(expected.keys()))
            raise AssertionError(f'Manifest file set mismatch: missing={missing} extra={extra}')
        for rel, meta in sorted(expected.items()):
            h = sha256_file(rel)
            if h != meta['sha256']:
                raise AssertionError(f'SHA-256 mismatch on {rel}: {h} != {meta["sha256"]}')
        print(f'MANIFEST OK: {len(expected)} files verified')


if __name__ == '__main__':
    main()
