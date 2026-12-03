"""Check that every bytecode file in a tree is compiled from the source beside it.

  pyc_check.py <dir> ...

Python imports __pycache__/<name>.cpython-312[.opt-N].pyc instead of compiling
<name>.py when the pyc's header says it is current (source hash or source
time). The header does not prove the code inside came from that source, so
this compiles each source again and compares the code objects (code equality
covers the bytecode, constants, names and line tables; not the file name the
build recorded). Run it with the interpreter the image runs (CPython 3.12.14).

Prints:
  DIFF <pyc>      its code is not the compiled source
  NOSOURCE <pyc>  a __pycache__ pyc with no source (never imported)
  LEGACY <pyc>    a pyc outside __pycache__ (importable without a source)
  BAD <pyc> ...   unreadable
and a summary; exits 1 if it printed DIFF, LEGACY or BAD.
"""
import marshal, os, re, sys

TAG = sys.implementation.cache_tag  # cpython-312
NAME = re.compile(r"^(?P<mod>.+)\." + re.escape(TAG) + r"(?:\.opt-(?P<opt>[12]))?\.pyc$")


def main():
    bad = n = 0
    for top in sys.argv[1:]:
        for root, dirs, files in os.walk(top):
            for f in files:
                if not f.endswith(".pyc"):
                    continue
                p = os.path.join(root, f)
                if os.path.basename(root) != "__pycache__":
                    print("LEGACY", p)
                    bad += 1
                    continue
                m = NAME.match(f)
                if not m:
                    continue  # another interpreter's cache: never loaded by this one
                src = os.path.join(os.path.dirname(root), m["mod"] + ".py")
                if not os.path.isfile(src):
                    print("NOSOURCE", p)
                    continue
                n += 1
                try:
                    data = open(p, "rb").read()
                    code = marshal.loads(data[16:])
                    again = compile(open(src, "rb").read(), code.co_filename, "exec",
                                    dont_inherit=True, optimize=int(m["opt"] or 0))
                except Exception as e:  # noqa: BLE001 -- reported per file
                    print("BAD", p, e)
                    bad += 1
                    continue
                if code != again or not same(code, again):
                    print("DIFF", p)
                    bad += 1
    print(f"{n} bytecode files checked, {bad} problems")
    return 1 if bad else 0


def same(a, b):
    """Code equality, also for nested code objects' names (== skips co_qualname)."""
    if a.co_qualname != b.co_qualname:
        return False
    ca = [c for c in a.co_consts if hasattr(c, "co_code")]
    cb = [c for c in b.co_consts if hasattr(c, "co_code")]
    return len(ca) == len(cb) and all(same(x, y) for x, y in zip(ca, cb))


if __name__ == "__main__":
    sys.exit(main())
