// Playground. The key lives only in this closure's memory (never storage).
// Requests go to /v1/chat/completions on this same origin (CSP connect-src
// 'self'). Output is written as text, never as HTML.
"use strict";
(() => {
  const $ = (id) => document.getElementById(id);
  // Name the host this page came from (text only: Trusted Types).
  if ($("host") && location.host) $("host").textContent = location.host;
  const msgs = [];
  let ctl = null;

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
        headers: { "Content-Type": "application/json", "Authorization": "Bearer " + key },
        body: JSON.stringify(body),
      });
      const slot = r.headers.get("X-Vpc-Slot");
      if (!r.ok) {
        let m = "Request failed (" + r.status + ").";
        try { m = (await r.json()).error.message || m; } catch {}
        throw new Error(m);
      }
      const rd = r.body.getReader();
      const dec = new TextDecoder();
      let buf = "", usage = null;
      for (;;) {
        const { value, done } = await rd.read();
        if (done) break;
        buf += dec.decode(value, { stream: true });
        let i;
        while ((i = buf.indexOf("\n\n")) >= 0) {
          const ev = buf.slice(0, i); buf = buf.slice(i + 2);
          for (const line of ev.split("\n")) {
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
