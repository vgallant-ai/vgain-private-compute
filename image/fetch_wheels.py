"""Fetch the published wheel of every package installed in a replica image.

  fetch_wheels.py <site-packages> <out dir> [--extra-index URL ...] [--index NAME=URL ...]

Each package's .dist-info names its version and, in its WHEEL file, the tags
of the wheel it was installed from. This finds the published file with those
tags, downloads it into <out dir>, checks it against the digest the index
publishes, and prints one line per package (the replica's wheel list,
image/wheels.lock):

  <name> <version> <file> <sha256> <url> <how>

<how> is "exact" (the file's tags equal the WHEEL tags), "retagged" (one file
for the same Python and ABI whose platform tag was rewritten after the build,
as vLLM's are), and "nodigest" is added when the index publishes no digest.

Indexes: PyPI's JSON API, and each --extra-index (a PEP 503 simple index, as
the venv's installer was given: https://download.pytorch.org/whl/cu132/). A
"+cuXXX" version is looked up on the PyTorch index of that CUDA version only;
NAME=URL gives a package its own simple page (vLLM's per-commit wheels).
Two indexes can publish different files under one name (triton 3.8.0 on PyPI
and on the PyTorch index). Then each is downloaded and the one whose own
RECORD agrees with the installed RECORD is kept ("+record"): the installed
RECORD only chooses which published wheel to compare; wheel_check.py then
compares that wheel's bytes with the image's.
Failures print "FAIL <name> <version> <reason>" and set exit status 1.
"""
import concurrent.futures, hashlib, html, json, os, re, sys, urllib.error, urllib.parse, urllib.request, zipfile

UA = {"User-Agent": "vpc-wheel-fetch"}


def norm(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def tags_of(filename):
    parts = filename[:-4].split("-")
    py, abi, plat = parts[-3:]
    return {f"{p}-{a}-{q}" for p in py.split(".") for a in abi.split(".") for q in plat.split(".")}


def installed(sp):
    out = []  # (name, version, WHEEL tags, dist-info path)
    for d in sorted(os.listdir(sp)):
        if not d.endswith(".dist-info"):
            continue
        meta = open(os.path.join(sp, d, "METADATA"), encoding="utf-8", errors="replace").read()
        name = re.search(r"^Name: *(.+)$", meta, re.M).group(1).strip()
        version = re.search(r"^Version: *(.+)$", meta, re.M).group(1).strip()
        wheel = open(os.path.join(sp, d, "WHEEL"), encoding="utf-8").read()
        out.append((name, version, set(re.findall(r"^Tag: *(\S+)", wheel, re.M)), os.path.join(sp, d)))
    return out


def fetch(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
        return r.read()


def candidates(name, version, indexes, extra):
    """[(filename, url, sha256 or None)] the indexes publish for name==version."""
    if norm(name) in indexes:
        return simple_page(indexes[norm(name)], name, version)
    if "+cu" in version:
        return simple_page(f"https://download.pytorch.org/whl/{version.split('+')[1]}/{norm(name)}/", name, version)
    out = []
    try:
        d = json.loads(fetch(f"https://pypi.org/pypi/{urllib.parse.quote(name)}/{urllib.parse.quote(version)}/json"))
        out += [(u["filename"], u["url"], u["digests"]["sha256"]) for u in d["urls"] if u["filename"].endswith(".whl")]
    except urllib.error.HTTPError as e:
        if e.code != 404:
            raise
    for base in extra:
        try:
            out += simple_page(f"{base}{norm(name)}/", name, version)
        except urllib.error.HTTPError as e:
            if e.code not in (403, 404):
                raise
    return out


def simple_page(simple, name, version):
    page = fetch(simple).decode("utf-8", "replace")
    out = []
    for href in re.findall(r'href="([^"]+)"', page):
        href = html.unescape(href)
        url, _, frag = urllib.parse.urljoin(simple, href).partition("#")
        fn = urllib.parse.unquote(url.rsplit("/", 1)[1])
        if not fn.endswith(".whl"):
            continue
        parts = fn[:-4].split("-")
        if norm(parts[0]) == norm(name) and parts[1] == version:
            out.append((fn, url, frag[7:] if frag.startswith("sha256=") else None))
    return out


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def download(url, path, want):
    if os.path.isfile(path) and (want is None or sha256(path) == want):
        return sha256(path)
    tmp = path + ".part"
    h = hashlib.sha256()
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=600) as r, open(tmp, "wb") as f:
        for b in iter(lambda: r.read(1 << 20), b""):
            f.write(b)
            h.update(b)
    if want and h.hexdigest() != want:
        os.remove(tmp)
        raise ValueError(f"{url}: digest {h.hexdigest()} is not the published {want}")
    os.replace(tmp, path)
    return h.hexdigest()


def record(lines):
    """path -> hash of a RECORD's entries outside .dist-info."""
    out = {}
    for line in lines:
        parts = line.strip().rsplit(",", 2)
        if len(parts) == 3 and parts[1] and ".dist-info/" not in parts[0]:
            out[parts[0]] = parts[1]
    return out


def fits(whl, distinfo):
    """The wheel's own RECORD if it agrees with the installed RECORD, else None."""
    mine = record(open(os.path.join(distinfo, "RECORD"), encoding="utf-8", errors="replace"))
    with zipfile.ZipFile(whl) as z:
        rec = [m for m in z.namelist() if m.endswith(".dist-info/RECORD") and m.count("/") == 1]
        theirs = record(z.read(rec[0]).decode("utf-8", "replace").splitlines())
    return theirs if theirs and all(mine.get(p) == h for p, h in theirs.items()) else None


def one(name, version, tags, distinfo, out, indexes, extra):
    try:
        cs = candidates(name, version, indexes, extra)
        how = "exact"
        pick = [c for c in cs if tags_of(c[0]) == tags]
        if not pick:
            # Same Python and ABI, platform tag rewritten in the file name only.
            pyabi = {t.rsplit("-", 1)[0] for t in tags}
            pick = [c for c in cs if {t.rsplit("-", 1)[0] for t in tags_of(c[0])} == pyabi and "x86_64" in c[0]]
            how = "retagged"
        distinct = {}
        for c in pick:  # PyPI first: the same file on two indexes is one candidate
            distinct.setdefault(c[2] or c[1], c)
        pick = list(distinct.values())
        if not pick:
            return f"FAIL {name} {version} no published file has tags {sorted(tags)} (of {[c[0] for c in cs]})", False
        if len(pick) == 1:
            fn, url, want = pick[0]
            got = download(url, os.path.join(out, fn), want)
        else:
            cand = os.path.join(out, ".candidates")
            os.makedirs(cand, exist_ok=True)
            good = []
            for i, (fn, url, want) in enumerate(pick):
                d = os.path.join(cand, str(i) + "-" + norm(name))
                os.makedirs(d, exist_ok=True)
                p = os.path.join(d, fn)
                got = download(url, p, want)
                rec = fits(p, distinfo)
                if rec is not None:
                    good.append((fn, url, want, p, got, rec))
            # Two fitting files with the same contents (one re-zipped by an
            # index) are the same wheel: keep the first, PyPI's.
            if not good or any(g[5] != good[0][5] for g in good):
                return f"FAIL {name} {version} {len(good)} of {len(pick)} published files agree with the installed RECORD", False
            fn, url, want, p, got, _ = good[0]
            os.replace(p, os.path.join(out, fn))
            how += "+record"
        if not want:
            how += ",nodigest"
        return f"{name} {version} {fn} {got} {url} {how}", True
    except Exception as e:  # noqa: BLE001 -- reported per package
        return f"FAIL {name} {version} {e}", False


def main():
    sp, out = sys.argv[1], sys.argv[2]
    indexes, extra = {}, []
    args = sys.argv[3:]
    while args:
        if args[0] not in ("--index", "--extra-index") or len(args) < 2:
            sys.exit("usage: fetch_wheels.py <site-packages> <out dir> [--extra-index URL ...] [--index NAME=URL ...]")
        if args[0] == "--extra-index":
            extra.append(args[1] if args[1].endswith("/") else args[1] + "/")
        else:
            k, _, v = args[1].partition("=")
            indexes[norm(k)] = v if v.endswith("/") else v + "/"
        args = args[2:]
    os.makedirs(out, exist_ok=True)
    ok = True
    with concurrent.futures.ThreadPoolExecutor(8) as ex:
        for line, good in ex.map(lambda p: one(*p, out, indexes, extra), installed(sp)):
            print(line, flush=True)
            ok &= good
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
