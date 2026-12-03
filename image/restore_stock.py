"""Put a venv's installed packages back to their wheels' exact bytes.

Usage: restore_stock.py <site-packages> <wheel dir>

Every wheel used must be listed in <wheel dir>/SHA256SUMS (the digest its
index publishes). For every file whose bytes differ from its package's RECORD
hash, the file is taken from the package's wheel. Normally the wheel's bytes
match the RECORD hash. Some upstream wheels are internally inconsistent: a
repair tool (auditwheel) rewrote a library after RECORD was written, so the
wheel's own RECORD carries the same stale hash. Those files are taken from the
wheel as published and reported as UPSTREAM-STALE; any other difference stops
the run. Python and native files that no RECORD
lists are removed, except the venv's own _virtualenv.py/.pth. Every
__pycache__ directory is removed. Exits non-zero on any mismatch it cannot
fix.
"""
import base64, csv, glob, hashlib, os, shutil, sys, zipfile

sp, wd = sys.argv[1], sys.argv[2]

def h(algo, data):
    return base64.urlsafe_b64encode(hashlib.new(algo, data).digest()).rstrip(b"=").decode()

sums = {}
for line in open(os.path.join(wd, "SHA256SUMS")):
    if line.strip():
        dg, fn = line.split()
        sums[fn] = dg
checked = {}

def pinned(w):
    if w not in checked:
        got = hashlib.sha256(open(w, "rb").read()).hexdigest()
        checked[w] = sums.get(os.path.basename(w)) == got
        if not checked[w]:
            print("WHEEL NOT PINNED", os.path.basename(w), got)
    return checked[w]

def wheel_record(z):
    rec = [n for n in z.namelist() if n.endswith(".dist-info/RECORD")]
    out = {}
    for parts in csv.reader(z.read(rec[0]).decode().splitlines()):
        if len(parts) == 3:
            out[parts[0]] = parts[1]
    return out

def wheel_for(dist):
    name, ver = dist[: -len(".dist-info")].rsplit("-", 1)
    norm = name.replace("-", "_").lower()
    for w in glob.glob(os.path.join(wd, "*.whl")):
        b = os.path.basename(w).lower()
        if b.startswith(norm + "-" + ver.lower() + "-"):
            return w
    return None

# A path can be listed by more than one package (two wheels that both ship a
# top-level build_backend.py): the last install wins, and the file is stock if
# it matches any package that lists it.
owners = {}
for d in sorted(os.listdir(sp)):
    rec = os.path.join(sp, d, "RECORD")
    if d.endswith(".dist-info") and os.path.exists(rec):
        for parts in csv.reader(open(rec, encoding="utf-8", newline="")):
            if len(parts) == 3 and parts[1]:
                owners.setdefault(os.path.normpath(os.path.join(sp, parts[0])), []).append(parts[1])

def stock(full):
    try:
        data = open(full, "rb").read()
    except FileNotFoundError:
        return False
    return any(h(x.split("=", 1)[0], data) == x.split("=", 1)[1] for x in owners.get(full, []))

listed, bad = set(), 0
for d in sorted(os.listdir(sp)):
    if not d.endswith(".dist-info"):
        continue
    rec = os.path.join(sp, d, "RECORD")
    if not os.path.exists(rec):
        continue
    for parts in csv.reader(open(rec, encoding="utf-8", newline="")):
        if len(parts) != 3:
            continue
        path, hv, _ = parts
        full = os.path.normpath(os.path.join(sp, path))
        listed.add(full)
        if not hv or "__pycache__" in path:
            continue
        algo, want = hv.split("=", 1)
        if stock(full):
            if len(owners.get(full, [])) > 1 and h(algo, open(full, "rb").read()) != want:
                print("SHARED (matches another package that lists it)", d, path)
            continue
        w = wheel_for(d)
        if not w:
            print("NO WHEEL for", d, path); bad += 1; continue
        if not pinned(w):
            bad += 1; continue
        with zipfile.ZipFile(w) as z:
            data = z.read(path)
            stale = h(algo, data) != want and wheel_record(z).get(path) == hv
        if h(algo, data) != want and not stale:
            print("WHEEL DIFFERS", d, path); bad += 1; continue
        if stale and os.path.exists(full) and open(full, "rb").read() == data:
            print("UPSTREAM-STALE (on disk = published wheel)", d, path); continue
        mode = os.stat(full).st_mode if os.path.exists(full) else 0o644
        os.makedirs(os.path.dirname(full), exist_ok=True)
        tmp = full + ".restore"
        with open(tmp, "wb") as f:
            f.write(data)
        os.chmod(tmp, mode & 0o7777)
        os.replace(tmp, full)
        print("RESTORED" + (" UPSTREAM-STALE" if stale else ""), d, path)
for root, dirs, files in os.walk(sp):
    for x in list(dirs):
        if x == "__pycache__":
            shutil.rmtree(os.path.join(root, x)); dirs.remove(x)
    for f in files:
        full = os.path.normpath(os.path.join(root, f))
        if f.endswith((".py", ".so")) and full not in listed and f not in ("_virtualenv.py",):
            os.remove(full); print("REMOVED", os.path.relpath(full, sp))
sys.exit(1 if bad else 0)
