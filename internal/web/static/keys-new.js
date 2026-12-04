// New Key page. Makes "sk-ci-" + base64url(32 random bytes) with WebCrypto,
// shows it once, and posts only {sha256} to the console window. The
// page's Content-Security-Policy has connect-src 'none': no fetch, XHR,
// WebSocket or beacon can leave it.
"use strict";
(() => {
  const CONSOLE = "https://console.vgallant.ai";
  const $ = (id) => document.getElementById(id);
  // Name the host this page came from (text only: Trusted Types).
  if ($("host") && location.host) $("host").textContent = location.host;
  const b64url = (u8) => btoa(String.fromCharCode(...u8)).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
  const hex = (buf) => Array.from(new Uint8Array(buf), (b) => b.toString(16).padStart(2, "0")).join("");
  let key = "", fp = "";

  function fail(msg) { const e = $("error"); e.textContent = msg; e.hidden = false; }

  async function make() {
    if (!window.crypto || !crypto.subtle) { fail("This browser can't make keys safely (no WebCrypto). Use a current browser over HTTPS."); return; }
    const raw = new Uint8Array(32);
    crypto.getRandomValues(raw);
    key = "sk-ci-" + b64url(raw);
    raw.fill(0);
    fp = hex(await crypto.subtle.digest("SHA-256", new TextEncoder().encode(key)));
    $("key").textContent = key;
    $("copy").disabled = false;
  }

  $("copy").addEventListener("click", async () => {
    try { await navigator.clipboard.writeText(key); $("copied").textContent = "Copied."; }
    catch { $("copied").textContent = "Select the key and copy it by hand."; }
  });
  $("saved").addEventListener("change", (e) => { $("register").disabled = !e.target.checked || !key; });
  function manual() {
    $("fp").textContent = fp;
    $("manual").hidden = false;
  }
  // The console answers {type:"vpc-key-ack", sha256} once it has stored the
  // fingerprint. Only an answer from the console's origin counts.
  window.addEventListener("message", (e) => {
    if (e.origin !== CONSOLE || !e.data || e.data.type !== "vpc-key-ack" || e.data.sha256 !== fp) return;
    clearTimeout(waiting);
    key = "";
    $("key").textContent = "Hidden. The key was shown once.";
    $("make").hidden = true;
    $("manual").hidden = true;
    $("done").hidden = false;
  });
  let waiting = 0;
  $("register").addEventListener("click", () => {
    const opener = window.opener;
    if (!opener || opener.closed) { manual(); return; }
    // targetOrigin pins delivery: the browser drops the message unless the
    // opener is the console.
    opener.postMessage({ type: "vpc-key-registered", sha256: fp }, CONSOLE);
    $("register").disabled = true;
    clearTimeout(waiting);
    waiting = setTimeout(() => { $("register").disabled = false; manual(); }, 8000);
  });
  make().catch((e) => fail("The key could not be made: " + e.message));
})();
