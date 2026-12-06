"""Compare the replica image's files with the vLLM image's, file by file.

  docker export $(docker create BASE true) > base.tar
  docker export $(docker create IMAGE true) > image.tar
  layer_check.py base.tar image.tar

Each file is compared by type, mode, owner, size, content (SHA-256) and link
target; times are counted, not compared. Prints a summary and, for every
difference outside /usr/local, one line:
  ADDED <path>     only in the image
  CHANGED <path>   in both, different
  REMOVED <path>   only in the vLLM image
and marks each as expected or not:
  - /usr/local is emptied (its files come from the software disk);
  - /opt/vpc is ours;
  - files of the Ubuntu packages the image adds or upgrades (from dpkg's own
    file lists in the image, with /bin, /sbin and /lib read through the
    image's merged-/usr links), the directories their own tmpfiles.d rules
    create at install, and the records and caches of dpkg, apt and ldconfig;
  - the empty files Docker creates in every container (/.dockerenv,
    /etc/hostname, /etc/hosts, /etc/resolv.conf), if the export has them.
Exits 1 if any difference is unexpected.
"""
import hashlib, re, sys, tarfile

DOCKER = {".dockerenv", "etc/hostname", "etc/hosts", "etc/resolv.conf"}
PKG_RECORDS = re.compile(r"^(var/lib/dpkg/|var/lib/apt/|var/cache/apt(/|$)|var/cache/debconf/|var/cache/ldconfig/|var/log/|etc/ld\.so\.cache$)")


def scan(path):
    files, texts = {}, {}
    with tarfile.open(path) as t:
        for m in t:
            name = m.name.lstrip("./").rstrip("/")
            if not name:
                continue
            digest = None
            if m.isfile():
                f = t.extractfile(m)
                data = f.read()
                digest = hashlib.sha256(data).hexdigest()
                if name == "var/lib/dpkg/status" or (name.startswith("var/lib/dpkg/info/") and name.endswith(".list")) \
                        or (name.startswith("usr/lib/tmpfiles.d/") and name.endswith(".conf")):
                    texts[name] = data.decode("utf-8", "replace")
            kind = "f" if m.isfile() else "d" if m.isdir() else "l" if m.issym() else "h" if m.islnk() else "o"
            if m.issym() and "/" not in name:
                texts["link:" + name] = m.linkname
            files[name] = (kind, m.mode, m.uid, m.gid, m.size if m.isfile() else 0, digest, m.linkname, int(m.mtime))
    return files, texts


def packages(status):
    out = {}
    for block in status.split("\n\n"):
        f = dict(re.findall(r"^([A-Za-z-]+): (.*)$", block, re.M))
        if "Package" in f and "installed" in f.get("Status", ""):
            out[f["Package"] + (":" + f["Architecture"] if f.get("Multi-Arch") == "same" else "")] = f.get("Version")
    return out


def main():
    base, bt = scan(sys.argv[1])
    img, it = scan(sys.argv[2])
    bp, ip = packages(bt.get("var/lib/dpkg/status", "")), packages(it.get("var/lib/dpkg/status", ""))
    new = sorted(p for p in ip if bp.get(p) != ip[p])
    owned = set()
    for p in new:
        lst = it.get(f"var/lib/dpkg/info/{p}.list") or it.get(f"var/lib/dpkg/info/{p.split(':')[0]}.list", "")
        owned |= {l.lstrip("/").rstrip("/") for l in lst.splitlines() if l.strip()}
    # Merged /usr: a package may list /sbin/x for the file at usr/sbin/x.
    for top in ("bin", "sbin", "lib", "lib32", "lib64", "libx32"):
        if it.get("link:" + top) == "usr/" + top:
            owned |= {"usr/" + n for n in owned if n == top or n.startswith(top + "/")}
    # Directories the packages' own tmpfiles.d rules create at install ("d").
    for n in [n for n in owned if n.startswith("usr/lib/tmpfiles.d/")]:
        for l in it.get(n, "").splitlines():
            f = l.split()
            if len(f) >= 2 and f[0] in ("d", "D"):
                owned.add(f[1].lstrip("/").rstrip("/"))
    print("packages added or upgraded:", " ".join(f"{p}={ip[p]}" for p in new) or "none")

    def expected(kind, name):
        if name.startswith("opt/vpc/") or name == "opt/vpc":
            return True
        if name in DOCKER or name in owned or PKG_RECORDS.match(name):
            return True
        if kind == "REMOVED" and name.startswith("usr/local/"):
            return True
        if kind == "CHANGED" and name in ("opt", "usr/local"):  # directories whose contents changed
            return True
        return False

    bad = removed_local = same = mtime = 0
    for name in sorted(set(base) | set(img)):
        b, i = base.get(name), img.get(name)
        if b and i:
            if b[:7] == i[:7]:
                same += 1
                mtime += b[7] != i[7]
                continue
            kind = "CHANGED"
        else:
            kind = "ADDED" if i else "REMOVED"
        ok = expected(kind, name)
        if kind == "REMOVED" and name.startswith("usr/local/"):
            removed_local += 1
            continue
        bad += not ok
        print(kind, name, "" if ok else "  <-- UNEXPECTED")
    left = [n for n in img if n.startswith("usr/local/")]
    if left:
        bad += 1
        print("NOT EMPTY usr/local:", *left[:5])
    print(f"same {same} (times differ on {mtime}), removed from /usr/local {removed_local}, unexpected {bad}")
    sys.exit(1 if bad else 0)


main()
