"""Compare every installed file with its wheel RECORD hash (PEP 376/627).

Usage: record_check.py <site-packages>
Prints MOD <dist> <file> for a changed file, MISSING <dist> <file>, and
EXTRA <file> for .py/.so files that no RECORD lists. A file listed by more
than one package counts as unchanged if it matches any of them. Bytecode
caches are ignored.
"""
import base64, csv, hashlib, os, sys

sp = sys.argv[1]

def h(algo, data):
    return base64.urlsafe_b64encode(hashlib.new(algo, data).digest()).rstrip(b"=").decode()

entries, owners = [], {}
for d in sorted(os.listdir(sp)):
    if not d.endswith(".dist-info"):
        continue
    rec = os.path.join(sp, d, "RECORD")
    if not os.path.exists(rec):
        print("NORECORD", d); continue
    for parts in csv.reader(open(rec, encoding="utf-8", newline="")):
        if len(parts) != 3:
            continue
        path, hv, _ = parts
        full = os.path.normpath(os.path.join(sp, path))
        owners.setdefault(full, [])
        if hv and "__pycache__" not in path:
            owners[full].append(hv)
            entries.append((d, path, full))
for d, path, full in entries:
    try:
        data = open(full, "rb").read()
    except FileNotFoundError:
        print("MISSING", d, path); continue
    if not any(h(x.split("=", 1)[0], data) == x.split("=", 1)[1] for x in owners[full]):
        print("MOD", d, path)
for root, dirs, files in os.walk(sp):
    dirs[:] = [x for x in dirs if x != "__pycache__"]
    for f in files:
        full = os.path.normpath(os.path.join(root, f))
        if f.endswith((".py", ".so")) and full not in owners:
            print("EXTRA", os.path.relpath(full, sp))
