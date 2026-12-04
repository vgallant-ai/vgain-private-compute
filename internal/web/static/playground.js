// Playground. The key lives only in this closure's memory (never storage).
// Requests go to /v1/chat/completions on this same origin (CSP connect-src
// 'self'). Output is written as text, never as HTML.
//
// Every answer carries a signed AIR v1 receipt (docs/RECEIPTS.md); on a
// stream it is the comment line ": air-receipt <base64url>" before [DONE],
// followed by its ML-DSA-65 countersignature ": air-receipt-pq <base64url>".
// The page asks for the enclave's attestation document in the stream too
// (AIR-Attestation: include), so a saved answer holds everything a check
// needs. The page keeps the exact request and stream bytes of each answer,
// because the receipt's hashes are over those bytes.
"use strict";
(() => {
  const $ = (id) => document.getElementById(id);
  // Name the host this page came from (text only: Trusted Types).
  if ($("host") && location.host) $("host").textContent = location.host;
  const msgs = [];
  let ctl = null;
  // The browser verifier, built from github.com/vgallant-ai/vgain-attest.
  // The receipt goes after "#", which a browser never sends to a server.
  const VERIFIER = "https://vgallant-ai.github.io/vgain-attest/";
  const MARK = ": air-receipt ";
  const MARK_PQ = ": air-receipt-pq ";
  const B64URL = /^[A-Za-z0-9_-]+$/;

  function bubble(role) {
    const d = document.createElement("div");
    d.className = "msg " + role;
    const w = document.createElement("div");
    w.className = "who";
    w.textContent = role === "user" ? "You" : "Model";
    d.append(w);
    $("log").append(d);
    return d;
  }
  function addText(d, text) { const t = document.createElement("div"); t.textContent = text; d.append(t); return t; }
  function fail(msg) { const e = $("error"); e.textContent = msg; e.hidden = !msg; }
  function busy(on) { $("send").disabled = on; $("stop").hidden = !on; }
  // Screen readers hear one line when an answer ends, not every token:
  // the log is not a live region.
  function say(msg) { $("said").textContent = msg; }

  function save(name, parts, type) {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob(parts, { type }));
    a.download = name;
    document.body.append(a);
    a.click();
    setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 1000);
  }
  // The receipt line under an answer: check it, or save what a dispute needs.
  function receiptRow(out, rcpt, pq, reqText, raw) {
    const stamp = new Date().toISOString().slice(0, 19).replace(/[-:]/g, "").replace("T", "-");
    const row = document.createElement("div");
    row.className = "receipt";
    const lab = document.createElement("span");
    lab.textContent = "Signed Receipt";
    const chk = document.createElement("a");
    chk.href = VERIFIER + "#answer?receipt=" + rcpt + (B64URL.test(pq) ? "&pq=" + pq : "");
    chk.target = "_blank";
    chk.rel = "noopener noreferrer";
    chk.textContent = "Check This Answer";
    const sr = document.createElement("span");
    sr.className = "sr";
    sr.textContent = " (opens in a new tab)";
    chk.append(sr);
    const b1 = document.createElement("button");
    b1.type = "button"; b1.className = "lnkbtn"; b1.textContent = "Save Request";
    b1.addEventListener("click", () => save("request-" + stamp + ".json", [reqText], "application/json"));
    const b2 = document.createElement("button");
    b2.type = "button"; b2.className = "lnkbtn"; b2.textContent = "Save Answer";
    b2.title = "The answer exactly as received, with its receipts and the enclave's attestation";
    b2.addEventListener("click", () => save("answer-" + stamp + ".sse", raw, "text/event-stream"));
    row.append(lab, chk, b1, b2);
    out.append(row);
  }

  async function send() {
    const key = $("key").value.trim();
    const text = $("input").value.trim();
    fail(""); say("");
    if (!key) { fail("Paste your API key first."); return; }
    if (!text) return;
    $("input").value = "";
    msgs.push({ role: "user", content: text });
    addText(bubble("user"), text);

    const body = {
      model: $("model").textContent.trim(),
      stream: true,
      stream_options: { include_usage: true },
      max_tokens: Math.max(16, Math.min(32768, parseInt($("maxtok").value, 10) || 2048)),
      temperature: Math.max(0, Math.min(2, parseFloat($("temp").value) || 0)),
      chat_template_kwargs: { enable_thinking: $("think").checked },
      messages: ($("system").value.trim() ? [{ role: "system", content: $("system").value.trim() }] : []).concat(msgs),
    };
    const reqText = JSON.stringify(body);
    const out = bubble("assistant");
    let reasonBox = null, reasonText = null;
    const answer = addText(out, "");
    let full = "";
    ctl = new AbortController();
    busy(true);
    const t0 = performance.now();
    try {
      const r = await fetch("/v1/chat/completions", {
        method: "POST", signal: ctl.signal, cache: "no-store", credentials: "omit",
        headers: { "Content-Type": "application/json", "Authorization": "Bearer " + key, "AIR-Attestation": "include" },
        body: reqText,
      });
      const slot = r.headers.get("X-Vpc-Slot");
      if (!r.ok) {
        let m = "Request failed (" + r.status + ").";
        try { m = (await r.json()).error.message || m; } catch {}
        throw new Error(m);
      }
      const rd = r.body.getReader();
      const dec = new TextDecoder();
      let buf = "", usage = null, rcpt = "", pq = "";
      const raw = [];
      for (;;) {
        const { value, done } = await rd.read();
        if (done) break;
        raw.push(value);
        buf += dec.decode(value, { stream: true });
        let i;
        while ((i = buf.indexOf("\n\n")) >= 0) {
          const ev = buf.slice(0, i); buf = buf.slice(i + 2);
          for (const line of ev.split("\n")) {
            if (line.startsWith(MARK_PQ)) { pq = line.slice(MARK_PQ.length).trim(); continue; }
            if (line.startsWith(MARK)) { rcpt = line.slice(MARK.length).trim(); continue; }
            if (!line.startsWith("data:")) continue;
            const data = line.slice(5).trim();
            if (data === "[DONE]") continue;
            let j; try { j = JSON.parse(data); } catch { continue; }
            if (j.error) throw new Error(j.error.message || "The answer stopped with an error.");
            if (j.usage) usage = j.usage;
            const dlt = j.choices && j.choices[0] && j.choices[0].delta;
            if (!dlt) continue;
            const rc = dlt.reasoning_content || dlt.reasoning;
            if (rc) {
              if (!reasonBox) {
                reasonBox = document.createElement("details");
                const s = document.createElement("summary"); s.textContent = "Thinking";
                reasonText = document.createElement("div");
                reasonBox.append(s, reasonText);
                out.insertBefore(reasonBox, answer);
              }
              reasonText.textContent += rc;
            }
            if (dlt.content) { full += dlt.content; answer.textContent = full; }
          }
        }
      }
      msgs.push({ role: "assistant", content: full });
      if (B64URL.test(rcpt)) receiptRow(out, rcpt, pq, reqText, raw);
      const secs = ((performance.now() - t0) / 1000).toFixed(1);
      say("Answer ready.");
      $("meta").textContent = (usage ? usage.prompt_tokens + " in · " + usage.completion_tokens + " out · " : "") + secs + " s" + (slot ? " · GPU " + slot : "");
    } catch (e) {
      if (e.name === "AbortError") { msgs.push({ role: "assistant", content: full }); $("meta").textContent = "Stopped."; say("Stopped."); }
      else { msgs.pop(); out.remove(); fail(e.message); }
    } finally {
      ctl = null;
      busy(false);
    }
  }

  $("send").addEventListener("click", send);
  $("stop").addEventListener("click", () => ctl && ctl.abort());
  $("clear").addEventListener("click", () => { msgs.length = 0; $("log").replaceChildren(); $("meta").textContent = ""; fail(""); });
  $("input").addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); if (!ctl) send(); } });
})();
