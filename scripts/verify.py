"""Verify release integrity and archived numerical evidence."""
from pathlib import Path
import hashlib
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]

def main():
    entries = (ROOT / 'SHA256SUMS.txt').read_text().splitlines()
    for entry in entries:
        digest, name = entry.split('  ', 1)
        path = ROOT / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f'Integrity mismatch: {name}')
    print(f'PASS: {len(entries)} release file hashes', flush=True)
    for name in ('verify.py', 'transfer_checks.py', 'verify_matched_size.py'):
        subprocess.run([sys.executable, str(ROOT / 'Analysis' / name)], cwd=ROOT, check=True)

if __name__ == '__main__':
    main()
