"""Compare an installed tree with a published tar archive, byte for byte.
  tar_check.py <archive.tar.gz> <member prefix> <dir>
Prints MOD/MISSING/EXTRA per regular file (symlinks compared by target) and a
summary; exit 1 if anything differs."""
import hashlib, os, sys, tarfile

arc, prefix, root = sys.argv[1], sys.argv[2].rstrip("/") + "/", sys.argv[3]
seen, out = set(), []
with tarfile.open(arc) as t:
    for m in t:
        if not m.name.startswith(prefix) or m.isdir():
            continue
        rel = m.name[len(prefix):]
        p = os.path.join(root, rel)
        seen.add(rel)
        if m.issym():
            if not os.path.islink(p) or os.readlink(p) != m.linkname:
                out.append(f"MOD {rel} (symlink)")
            continue
        if not m.isfile():
            continue
        if not os.path.isfile(p):
            out.append(f"MISSING {rel}")
            continue
        if hashlib.sha256(t.extractfile(m).read()).hexdigest() != hashlib.sha256(open(p, "rb").read()).hexdigest():
            out.append(f"MOD {rel}")
for d, dirs, files in os.walk(root):
    dirs[:] = [x for x in dirs if x != "__pycache__"]
    for f in files:
        rel = os.path.relpath(os.path.join(d, f), root)
        if rel not in seen and "site-packages/" not in rel:
            out.append(f"EXTRA {rel}")
for line in out:
    print(line)
print(f"{len(seen)} archive files, {len(out)} differences")
sys.exit(1 if out else 0)
