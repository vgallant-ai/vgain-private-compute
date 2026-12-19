"""Live tests, run on the host against each replica's pod IP.

Every connection is pinned to the key the replica proved in its quote: the
test fetches /v1/attestation with a fresh nonce over a TLS connection, checks
that the quote's REPORTDATA binds that connection's public key to the nonce
(attest-v1) and that MRCONFIGID is the deployed policy's, and only then trusts
that certificate for the rest of the run. (vgain-attest adds the
Intel and NVIDIA signature chains; this test checks binding and measurement.)

  live_tests.py --slots r00=IP,r01=IP --mrconfigid HEX --signer KEY
                --keylist-bin PATH --valkey HOST:PORT
  env VPC_VALKEY_PASSWORD, and VPC_CONSOLE_UNIT (the console's systemd user
      unit, which must be stopped: it signs the key list too)

Tests:
  attest   quote binds each replica's TLS key; MRCONFIGID = deployed policy
  sdk      OpenAI SDK chat (plain + streamed) with qwen4-35b-a3b, TLS ending in each enclave
  pages    New Key and Playground pages load from each enclave
  home     a request sent to the wrong GPU is answered by its home (the test sets
           the homes, as the operator's scheduler does in production)
  keylist  a new list revokes a key; an old list is refused (post and Valkey replay);
           expired and foreign-signed lists are refused
  salt     a client cache_salt is ignored (salt is per key)
  context  over 256K live context waits, then 429 with Retry-After
  effort   no setting = xhigh (thinks); reasoning_effort none / model-card "off" answer
           in content (plain + streamed); low thinks; unknown levels and
           conflicting settings are refused with 400
  cors     preflight answered without a key, no credentials; answers carry
           Access-Control-Allow-Origin and expose the receipt headers
  tls12    TLS 1.2 with ECDHE-ECDSA AES-GCM reaches the attested key;
           TLS 1.2 CBC is refused (older versions: the Go unit test)
"""
import argparse, base64, hashlib, json, os, secrets, socket, ssl, subprocess, sys, tempfile, threading, time

import httpx
import openai
from cryptography import x509
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

DOMAIN = "api.private.vgallant.ai"
MODEL = "qwen4-35b-a3b"
PORT = 8443
LABEL = b"attest-v1"
HDR, OFF_CFG, OFF_RD = 48, 184, 520
# the model's two end tokens (generation_config.json): banned so the holder keeps holding
NO_EOS = {"248046": -100, "248044": -100}

results = []


def step(name, ok, detail=""):
    results.append((name, ok, detail))
    print(("PASS " if ok else "FAIL ") + name + (": " + detail if detail else ""), flush=True)
    return ok


def spki_of(der):
    return x509.load_der_x509_certificate(der).public_key().public_bytes(Encoding.DER, PublicFormat.SubjectPublicKeyInfo)


def peer_cert(ip):
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    import socket
    with socket.create_connection((ip, PORT), timeout=10) as s, ctx.wrap_socket(s, server_hostname=DOMAIN) as t:
        return t.getpeercert(binary_form=True)


class Pinned(httpx.HTTPTransport):
    """Sends https://DOMAIN:PORT/... to one replica's IP, SNI = DOMAIN, trusting
    only the certificate that replica attested; every response is checked again
    against the attested key."""

    def __init__(self, ip, der):
        self.ip, self.spki = ip, hashlib.sha256(spki_of(der)).digest()
        cert = x509.load_der_x509_certificate(der)
        if cert.issuer == cert.subject:
            # Self-signed: the replica's own certificate is the trust anchor.
            ctx = ssl.create_default_context(cadata=ssl.DER_cert_to_PEM_cert(der))
        else:
            # Otherwise a public CA (Let's Encrypt, GTS) issued it through the brokers.
            ctx = ssl.create_default_context()
        super().__init__(verify=ctx, http2=False)

    def handle_request(self, req):
        req.extensions = {**req.extensions, "sni_hostname": DOMAIN}
        req.url = req.url.copy_with(host=self.ip)
        resp = super().handle_request(req)
        so = resp.extensions["network_stream"].get_extra_info("ssl_object")
        if hashlib.sha256(spki_of(so.getpeercert(True))).digest() != self.spki:
            raise RuntimeError("TLS key differs from the attested key")
        return resp


def client(slot, timeout=600):
    return httpx.Client(base_url=f"https://{DOMAIN}:{PORT}", transport=Pinned(slot["ip"], slot["der"]),
                        headers={"Host": DOMAIN}, timeout=timeout)


def sdk(slot, key, timeout=600):
    return openai.OpenAI(base_url=f"https://{DOMAIN}:{PORT}/v1", api_key=key, max_retries=0,
                         http_client=client(slot, timeout))


def attest(name, slot, want_cfg):
    der = peer_cert(slot["ip"])
    nonce = secrets.token_bytes(32)
    slot["der"] = der
    with client(slot, 120) as c:
        r = c.get("/v1/attestation", params={"nonce": nonce.hex()})
    if not step(f"attest {name}: evidence served", r.status_code == 200, f"HTTP {r.status_code}"):
        return False
    ev = r.json()["evidence"]
    q = base64.urlsafe_b64decode(ev["tdx"][1] + "==")
    k = hashlib.sha256(spki_of(der)).digest()
    d = hashlib.sha256(LABEL + b"\x00" + k + nonce).hexdigest().encode()
    rd = q[HDR + OFF_RD:HDR + OFF_RD + 64]
    cfg = q[HDR + OFF_CFG:HDR + OFF_CFG + 48].hex()
    ok = step(f"attest {name}: quote REPORTDATA binds this TLS key + nonce", rd == d)
    ok &= step(f"attest {name}: MRCONFIGID = deployed policy", cfg == want_cfg, cfg[:16] + "…")
    ok &= step(f"attest {name}: GPU evidence present", "gpu" in ev, ",".join(sorted(k for k in ev if not k.startswith("__"))))
    return ok


def keylist(args, *a, stdin=None):
    env = dict(os.environ)
    return subprocess.run([args.keylist_bin, *a], capture_output=True, text=True, env=env, input=stdin)


def signed(args, entries, signer=None, ttl="1h", version=None):
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(entries, f)
    a = ["sign", signer or args.signer, f.name, ttl] + ([str(version)] if version else [])
    p = keylist(args, *a)
    os.unlink(f.name)
    if p.returncode:
        raise RuntimeError(p.stderr)
    return p.stdout


def push(args, lst):
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        f.write(lst)
    p = keylist(args, "push", args.valkey, f.name)
    os.unlink(f.name)
    if p.returncode:
        raise RuntimeError(p.stderr)


def valkey(addr, *cmd):
    """One Valkey command over plain RESP, authenticated with VPC_VALKEY_PASSWORD."""
    import socket
    host, port = addr.rsplit(":", 1)
    with socket.create_connection((host, int(port)), timeout=10) as s:
        f = s.makefile("rb")

        def send(*a):
            parts = [str(v).encode() for v in a]
            s.sendall(b"*%d\r\n" % len(parts) + b"".join(b"$%d\r\n%s\r\n" % (len(x), x) for x in parts))
            line = f.readline()
            if line[:1] == b"-":
                raise RuntimeError(line[1:].strip().decode())
            if line[:1] == b"$":
                n = int(line[1:])
                return None if n < 0 else f.read(n + 2)[:-2]
            return line[1:].strip()

        send("AUTH", os.environ["VPC_VALKEY_PASSWORD"])
        return send(*cmd)


HOMES = []  # (valkey address, subscription) set by this run, removed by finish()


def set_home(args, sub, slot):
    valkey(args.valkey, "HSET", "vpc:home", sub, slot)
    HOMES.append((args.valkey, sub))


def version_of(lst):
    return json.loads(base64.b64decode(json.loads(lst)["payload"]))["version"]


def wait_installed(slots, ver, within=30):
    end = time.time() + within
    while time.time() < end:
        got = {}
        for n, s in slots.items():
            with client(s, 10) as c:
                got[n] = c.get("/healthz").json().get("keylist_version")
        if all(v == ver for v in got.values()):
            return True, got
        time.sleep(1)
    return False, got


def chat(slot, key, text, max_tokens=16, **extra):
    r = sdk(slot, key).chat.completions.with_raw_response.create(
        model=MODEL, messages=[{"role": "user", "content": text}], max_tokens=max_tokens, temperature=0,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}, **extra})
    return r.headers.get("x-vpc-slot"), r.parse()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slots", required=True)
    ap.add_argument("--mrconfigid", required=True)
    ap.add_argument("--signer", required=True)
    ap.add_argument("--keylist-bin", required=True)
    ap.add_argument("--valkey", required=True)
    ap.add_argument("--skip", default="")
    args = ap.parse_args()
    # The production console signs the fleet's key list with the same key.
    # Running beside it makes the lists flap, and after go-live this run's
    # list (test keys only) stops every customer key until the console signs
    # again. The homes it sets for its t-* subscriptions are removed at the end.
    unit = os.environ.get("VPC_CONSOLE_UNIT", "")
    if not unit:
        print("set VPC_CONSOLE_UNIT to the console's systemd user unit (the test checks it is stopped)", file=sys.stderr)
        return 2
    if subprocess.run(["systemctl", "--user", "-q", "is-active", unit]).returncode == 0:
        print(f"the production console ({unit}) is running and signs the key list too: stop it first, "
              "and once customers exist run this only in an announced maintenance window", file=sys.stderr)
        return 2
    skip = set(args.skip.split(",")) - {""}
    slots = {n: {"ip": ip} for n, ip in (x.split("=") for x in args.slots.split(","))}
    names = sorted(slots)

    # attest + pin
    if not all(attest(n, slots[n], args.mrconfigid.lower()) for n in names):
        return finish()

    # keys: A (home = first slot), B and D (home = second slot), R (revoked later)
    def nk():
        p = keylist(args, "newkey").stdout.split()
        return p[0], p[1]
    run = secrets.token_hex(3)
    keys = {n: nk() for n in "ABDR"}
    entries = [{"sha256": keys[n][1], "sub": f"t-{run}-{n.lower()}", "plan": "standard", "paid": True} for n in "ABDR"]
    v1 = signed(args, entries)
    push(args, v1)
    ok, got = wait_installed(slots, version_of(v1))
    if not step("keylist: signed list installed from Valkey on every replica", ok, json.dumps(got)):
        return finish()
    A, B, D, R = (keys[n][0] for n in "ABDR")
    first, second = names[0], names[-1]
    # homes are the operator's: the console's scheduler sets them in production
    for n, h in (("a", first), ("b", second), ("d", second)):
        set_home(args, f"t-{run}-{n}", h)

    # sdk: one chat per enclave, each on its own home
    for key, sn in ((A, first), (B, second)):
        try:
            served, r = chat(slots[sn], key, "Reply with the single word: ready")
            step(f"sdk {sn}: chat.completions", served == sn and r.model == MODEL and bool(r.choices[0].message.content),
                 f"served by {served}, model {r.model}, {r.choices[0].message.content!r}")
        except Exception as e:
            step(f"sdk {sn}: chat.completions", False, repr(e))
        try:
            st = sdk(slots[sn], key).chat.completions.create(
                model=MODEL, messages=[{"role": "user", "content": "Count from 1 to 5."}], max_tokens=32, stream=True,
                stream_options={"include_usage": True}, extra_body={"chat_template_kwargs": {"enable_thinking": False}})
            text, usage = "", None
            for ch in st:
                if ch.choices and ch.choices[0].delta.content:
                    text += ch.choices[0].delta.content
                usage = ch.usage or usage
            step(f"sdk {sn}: streamed chat.completions", bool(text) and usage is not None, f"{text!r}, usage {usage and usage.total_tokens}")
        except Exception as e:
            step(f"sdk {sn}: streamed chat.completions", False, repr(e))
    step("sdk: D served on its home " + second, chat(slots[second], D, "ok")[0] == second)

    # effort: what the request chooses reaches the model; the default is xhigh
    def ask(slot, key, body, stream=False):
        body = {"model": MODEL, "messages": [{"role": "user", "content": "Reply with the single word: ready"}],
                "max_tokens": 96, "temperature": 0, **body}
        with client(slot, 300) as c:
            if not stream:
                r = c.post("/v1/chat/completions", json=body, headers={"Authorization": f"Bearer {key}"})
                if r.status_code != 200:
                    return r.status_code, "", "", r.text[:160]
                m = r.json()["choices"][0]["message"]
                return 200, m.get("content") or "", m.get("reasoning") or m.get("reasoning_content") or "", ""
            text, think = "", ""
            with c.stream("POST", "/v1/chat/completions", json={**body, "stream": True},
                          headers={"Authorization": f"Bearer {key}"}) as r:
                if r.status_code != 200:
                    return r.status_code, "", "", r.read()[:160]
                for line in r.iter_lines():
                    if not line.startswith("data: ") or line == "data: [DONE]":
                        continue
                    for ch in json.loads(line[6:]).get("choices") or []:
                        d = ch.get("delta") or {}
                        text += d.get("content") or ""
                        think += d.get("reasoning") or d.get("reasoning_content") or ""
            return 200, text, think, ""

    if "effort" not in skip:
        for key, sn in ((A, first), (B, second)):
            try:
                code, text, think, err = ask(slots[sn], key, {})
                step(f"effort {sn}: no setting thinks (the default level, xhigh, is unit-tested)", code == 200 and bool(think), f"HTTP {code}, reasoning {len(think)} chars {err}")
                code, text, think, err = ask(slots[sn], key, {"reasoning_effort": "none"})
                step(f"effort {sn}: reasoning_effort none answers in content", code == 200 and bool(text.strip()) and not think,
                     f"HTTP {code}, {text!r}, reasoning {len(think)} chars {err}")
            except Exception as e:
                step(f"effort {sn}", False, repr(e))
        try:
            code, text, think, err = ask(slots[first], A, {"chat_template_kwargs": {"reasoning_effort": "off"}}, stream=True)
            step("effort: model-card off, streamed, answers in content", code == 200 and bool(text.strip()) and not think,
                 f"HTTP {code}, {text!r}, reasoning {len(think)} chars {err}")
            code, text, think, err = ask(slots[first], A, {"chat_template_kwargs": {"enable_thinking": False}}, stream=True)
            step("effort: enable_thinking false, streamed, answers in content", code == 200 and bool(text.strip()) and not think,
                 f"HTTP {code}, {text!r}, reasoning {len(think)} chars {err}")
            code, text, think, err = ask(slots[first], A, {"reasoning_effort": "low"})
            step("effort: reasoning_effort low thinks", code == 200 and bool(think), f"HTTP {code}, reasoning {len(think)} chars {err}")
            code = ask(slots[first], A, {"reasoning_effort": "bogus"})[0]
            step("effort: unknown level refused", code == 400, f"HTTP {code}")
            code = ask(slots[first], A, {"reasoning_effort": "high", "chat_template_kwargs": {"enable_thinking": False}})[0]
            step("effort: thinking off with a level refused", code == 400, f"HTTP {code}")
        except Exception as e:
            step("effort", False, repr(e))

    # cors: browser clients (any origin, never credentials)
    if "cors" not in skip:
        for sn in names:
            try:
                with client(slots[sn], 60) as c:
                    r = c.options("/v1/chat/completions", headers={"Origin": "https://app.example",
                                  "Access-Control-Request-Method": "POST", "Access-Control-Request-Headers": "authorization, content-type"})
                h = r.headers
                step(f"cors {sn}: preflight without a key", r.status_code == 204 and h.get_list("access-control-allow-origin") == ["*"]
                     and "POST" in h.get("access-control-allow-methods", "") and "access-control-allow-credentials" not in h,
                     f"HTTP {r.status_code}, {dict((k, v) for k, v in h.items() if k.startswith('access-control'))}")
            except Exception as e:
                step(f"cors {sn}: preflight without a key", False, repr(e))
        # A on its home; D sent to the slot that is not its home (the answer comes back through the forward)
        for key, sn, what in ((A, first, "on its home"), (D, first, "forwarded to its home " + second)):
            try:
                with client(slots[sn], 120) as c:
                    r = c.post("/v1/chat/completions", headers={"Origin": "https://app.example", "Authorization": f"Bearer {key}"},
                               json={"model": MODEL, "messages": [{"role": "user", "content": "ok"}], "max_tokens": 8, "reasoning_effort": "none"})
                exp = r.headers.get("access-control-expose-headers", "").lower()
                acao = r.headers.get_list("access-control-allow-origin")
                step(f"cors: answer {what} has one origin and exposes its receipt", r.status_code == 200 and acao == ["*"]
                     and "air-receipt" in exp and "x-request-id" in exp and bool(r.headers.get("air-receipt")),
                     f"HTTP {r.status_code}, origin {acao}, receipt {bool(r.headers.get('air-receipt'))}, served by {r.headers.get('x-vpc-slot')}")
            except Exception as e:
                step(f"cors: answer {what} has one origin and exposes its receipt", False, repr(e))

    # tls12: platform TLS stacks that stop at 1.2 (desktop apps) still reach the attested key
    if "tls12" not in skip:
        def hello(ip, maxv, ciphers=None):
            ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
            ctx.check_hostname, ctx.verify_mode = False, ssl.CERT_NONE
            ctx.maximum_version = maxv
            if ciphers:
                ctx.set_ciphers(ciphers)
            with socket.create_connection((ip, PORT), timeout=10) as raw, ctx.wrap_socket(raw, server_hostname=DOMAIN) as t:
                return t.version(), t.cipher()[0], t.getpeercert(binary_form=True)
        for sn in names:
            try:
                v, c, der = hello(slots[sn]["ip"], ssl.TLSVersion.TLSv1_2)
                step(f"tls12 {sn}: TLS 1.2 to the attested key", v == "TLSv1.2" and ("GCM" in c or "CHACHA20" in c) and der == slots[sn]["der"],
                     f"{v} {c}, same key {der == slots[sn]['der']}")
            except Exception as e:
                step(f"tls12 {sn}: TLS 1.2 to the attested key", False, repr(e))
            cbc = "ECDHE-ECDSA-AES128-SHA:ECDHE-ECDSA-AES256-SHA"
            try:
                ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT).set_ciphers(cbc)
            except ssl.SSLError as e:
                step(f"tls12 {sn}: CBC refused", False, f"this client cannot offer CBC ({e}); the check proves nothing here")
                continue
            try:
                hello(slots[sn]["ip"], ssl.TLSVersion.TLSv1_2, cbc)
                step(f"tls12 {sn}: CBC refused", False, "handshake succeeded")
            except ssl.SSLError as e:
                # the server's handshake_failure alert, not a local error
                step(f"tls12 {sn}: CBC refused", "ALERT_HANDSHAKE_FAILURE" in (e.reason or ""), e.reason or str(e))
            except OSError as e:
                step(f"tls12 {sn}: CBC refused", False, repr(e))

    # pages
    if "pages" not in skip:
        for sn in names:
            with client(slots[sn], 20) as c:
                for path in ("/keys/new", "/playground", "/static/site.css"):
                    r = c.get(path)
                    step(f"pages {sn}: {path}", r.status_code == 200 and len(r.content) > 200,
                         f"HTTP {r.status_code}, {r.headers.get('content-type')}, csp={'content-security-policy' in r.headers}")

    # home: A sent to the second GPU is served by its home (first); B sent to first → second
    for key, wrong, want in ((A, second, first), (B, first, second)):
        try:
            served, r = chat(slots[wrong], key, "Reply with the single word: home")
            step(f"home: request sent to {wrong} answered by home {want}", served == want, f"X-Vpc-Slot {served}")
        except Exception as e:
            step(f"home: request sent to {wrong} answered by home {want}", False, repr(e))

    # keylist: revoke, rollback (post + Valkey replay), expired, foreign signer
    if "keylist" not in skip:
        try:
            step("keylist: R accepted under v1", chat(slots[first], R, "ok")[1] is not None)
        except Exception as e:
            step("keylist: R accepted under v1", False, repr(e))
        v2 = signed(args, [e for e in entries if not e["sub"].endswith("-r")])
        push(args, v2)
        ok, got = wait_installed(slots, version_of(v2))
        step("keylist: v2 (R removed) installed everywhere", ok, json.dumps(got))

        def refused(sn, key):
            try:
                chat(slots[sn], key, "ok")
                return False
            except openai.AuthenticationError:
                return True
        for sn in names:
            step(f"keylist {sn}: revoked key refused (401)", refused(sn, R))
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            f.write(v1)
        for sn in names:
            with client(slots[sn], 20) as c:
                r = c.post("/v1/internal/keylist", content=v1, headers={"Content-Type": "application/json"})
            step(f"keylist {sn}: old list posted → refused", r.status_code == 409, f"HTTP {r.status_code} {r.text[:120]}")
        push(args, v1)  # whoever controls Valkey replays the old list
        time.sleep(12)
        ok, got = wait_installed(slots, version_of(v2), within=5)
        step("keylist: old list replayed through Valkey → ignored", ok, json.dumps(got))
        for sn in names:
            step(f"keylist {sn}: revoked key still refused after replay", refused(sn, R))
        push(args, v2)
        exp = signed(args, entries, ttl="-1m")
        with tempfile.TemporaryDirectory() as td:
            fk = os.path.join(td, "foreign.key")
            keylist(args, "genkey", fk)
            forged = signed(args, entries, signer=fk)
        for sn in names:
            with client(slots[sn], 20) as c:
                r1 = c.post("/v1/internal/keylist", content=exp, headers={"Content-Type": "application/json"})
                r2 = c.post("/v1/internal/keylist", content=forged, headers={"Content-Type": "application/json"})
            step(f"keylist {sn}: expired list refused", r1.status_code == 400 and "expired" in r1.text, f"HTTP {r1.status_code}")
            step(f"keylist {sn}: foreign-signed list refused", r2.status_code == 400, f"HTTP {r2.status_code} {r2.text[:100]}")

    # salt: B and D share the second GPU; P is new to this run
    if "salt" not in skip:
        P = f"[{run}] " + " ".join(f"Line {i}: the quick brown fox jumps over the lazy dog." for i in range(400))
        P += "\nHow many lines are above? Answer with a number."

        def cached(key, salt):
            _, r = chat(slots[second], key, P, max_tokens=4, cache_salt=salt)
            d = r.usage.prompt_tokens_details
            return r.usage.prompt_tokens, (d.cached_tokens if d else None)
        pt, c1 = cached(B, "shared-salt")
        _, c2 = cached(B, "another-salt")
        _, c3 = cached(D, "shared-salt")
        step("salt: usage reports cached tokens", c1 is not None, f"prompt {pt} tokens")
        step("salt: B's repeat hits B's cache although B changed cache_salt", (c2 or 0) > pt // 2, f"first {c1}, repeat {c2}")
        step("salt: D sending B's cache_salt gets no hit on B's prompt", (c3 or 0) < 64, f"D cached {c3}")

    # context: hold > budget on A, then a second request waits ~60 s and gets 429
    if "context" not in skip:
        big = f"[{run}-ctx] " + "lorem ipsum dolor sit amet " * 24000  # ~140K tokens
        hold = {"err": None}

        def holder():
            try:
                st = sdk(slots[first], A, 900).chat.completions.create(
                    model=MODEL, messages=[{"role": "user", "content": big + "\nWrite a very long story."}],
                    max_tokens=30000, stream=True, logit_bias=NO_EOS,
                    extra_body={"chat_template_kwargs": {"enable_thinking": False}})
                for _ in st:
                    if hold.get("stop"):
                        st.close()
                        break
            except Exception as e:
                hold["err"] = repr(e)
        th = threading.Thread(target=holder, daemon=True)
        th.start()
        time.sleep(20)
        t0 = time.time()
        try:
            chat(slots[first], A, "lorem ipsum " * 50000)
            step("context: request over 256K waits then 429", False, "served")
        except openai.RateLimitError as e:
            waited = time.time() - t0
            ra = e.response.headers.get("retry-after")
            step("context: request over 256K waits then 429", 50 <= waited <= 75 and ra is not None,
                 f"waited {waited:.0f} s, Retry-After {ra}, {e.message[:140]}")
        except Exception as e:
            step("context: request over 256K waits then 429", False, repr(e))
        hold["stop"] = True
        th.join(30)
        step("context: holder ran without error", hold["err"] is None, hold["err"] or "")
    return finish()


def finish():
    for addr, sub in HOMES:
        try:
            valkey(addr, "HDEL", "vpc:home", sub)
        except Exception as e:
            print(f"home of {sub} not removed: {e}", file=sys.stderr)
    bad = [r for r in results if not r[1]]
    print(f"\n{len(results) - len(bad)}/{len(results)} passed")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
