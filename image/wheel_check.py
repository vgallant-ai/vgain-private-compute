"""Check a replica image's Python packages against the published wheels.

record_check.py compares installed files with the RECORD files installed next
to them, and those came from our own install. This compares every file a
published wheel contains with the file in the image, byte for byte, so it
needs nothing from us but the image (docs/REPRODUCE.md).

  wheel_check.py list  <site-packages>              name==version of each package
  wheel_check.py check <site-packages> <wheel dir>  compare with the wheels

check prints:
  MOD <package> <file>      the image's file differs from the wheel's
  MISSING <package> <file>  a file of the wheel is not in the image
  NOWHEEL <name>==<version> no wheel for an installed package in <wheel dir>
  EXTRA <file>              a .py or .so file in the image that no wheel has
and exits 1 if it printed anything. Bytecode caches, the packages' own
.dist-info directories (the installer rewrites them) and the venv's
_virtualenv.py/.pth are not compared. Files a wheel installs outside
site-packages (its .data directory) are not compared either.

Two wheels can carry the same path (flashinfer-python and torch_c_dlpack_ext
both ship a top-level build_backend.py), and the one installed last wins: a
file passes when it matches any wheel that carries it. When a MOD file is also
listed by another installed package whose wheel is not in <wheel dir>, the
line names that package; download its wheel too.
"""
import hashlib, os, re, sys, zipfile


def norm(name):
    return re.sub(r"[-_.]+", "_", name).lower()


def installed(sp):
    pkgs = {}
    for d in sorted(os.listdir(sp)):
        if not d.endswith(".dist-info"):
            continue
        meta = open(os.path.join(sp, d, "METADATA"), encoding="utf-8", errors="replace").read()
        name = re.search(r"^Name: *(.+)$", meta, re.M).group(1).strip()
        version = re.search(r"^Version: *(.+)$", meta, re.M).group(1).strip()
        pkgs[d] = (name, version)
    return pkgs


def sha256(path):
    d = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            d.update(b)
    return d.hexdigest()


def main():
    mode, sp = sys.argv[1], sys.argv[2]
    pkgs = installed(sp)
    if mode == "list":
        for name, version in sorted(set(pkgs.values())):
            print(f"{name}=={version}")
        return 0
    wheels = {}
    for f in os.listdir(sys.argv[3]):
        if f.endswith(".whl"):
            parts = f[:-4].split("-")
            wheels[(norm(parts[0]), parts[1])] = os.path.join(sys.argv[3], f)
    # Who else lists each path, from the installed RECORDs: used only to
    # explain a MOD line, never to pass a file.
    listed = {}
    for d, (name, _) in pkgs.items():
        rec = os.path.join(sp, d, "RECORD")
        if os.path.isfile(rec):
            for line in open(rec, encoding="utf-8", errors="replace"):
                path = line.rsplit(",", 2)[0]
                listed.setdefault(os.path.normpath(os.path.join(sp, path)), set()).add(name)
    found, want, have = [], {}, set()
    for name, version in sorted(set(pkgs.values())):
        w = wheels.get((norm(name), version))
        if w is None:
            found.append(f"NOWHEEL {name}=={version}")
            continue
        have.add(name)
        with zipfile.ZipFile(w) as z:
            for info in z.infolist():
                p = info.filename
                top = p.split("/", 1)[0]
                if info.is_dir() or top.endswith(".dist-info") or top.endswith(".data"):
                    continue
                with z.open(info) as f:
                    h = hashlib.sha256(f.read()).hexdigest()
                full = os.path.normpath(os.path.join(sp, p))
                want.setdefault(full, []).append((name, p, h))
    for full, carriers in sorted(want.items()):
        name, p, _ = carriers[0]
        if not os.path.isfile(full):
            found.append(f"MISSING {name} {p}")
            continue
        if sha256(full) not in {h for _, _, h in carriers}:
            others = sorted(listed.get(full, set()) - have)
            note = f" (also installed by {', '.join(others)}, whose wheel is not here)" if others else ""
            found.append(f"MOD {' '.join(sorted({n for n, _, _ in carriers}))} {p}{note}")
    covered = set(want)
    for root, dirs, files in os.walk(sp):
        dirs[:] = [d for d in dirs if d != "__pycache__" and not d.endswith(".dist-info")]
        for f in files:
            full = os.path.normpath(os.path.join(root, f))
            if (f.endswith(".py") or ".so" in f) and full not in covered and f != "_virtualenv.py":
                found.append(f"EXTRA {os.path.relpath(full, sp)}")
    for line in found:
        print(line)
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
