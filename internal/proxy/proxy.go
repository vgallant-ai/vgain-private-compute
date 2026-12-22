// Package proxy serves the OpenAI-compatible inference API inside the
// enclave: admit (live-context budget, GPU waiting line) → forward to the
// engine on loopback → count. It never logs or stores prompt or answer
// content; only subscription ID, request ID and token counts leave the
// enclave (to Valkey, for the shared budget, billing and the GPU line).
//
// The caller comes from the signed key list; the cache salt is derived from
// the caller's key; there are no metrics and no request log, only one usage
// record per request; /v1/models is written here.
package proxy

import (
	"context"
	"crypto/rand"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"strconv"
	"strings"
	"sync/atomic"
	"time"

	"github.com/vgallant-ai/vgain-private-compute/internal/air"

	"github.com/vgallant-ai/vgain-private-compute/internal/gpuline"
	"github.com/vgallant-ai/vgain-private-compute/internal/httpx"
	"github.com/vgallant-ai/vgain-private-compute/internal/limits"
	"github.com/vgallant-ai/vgain-private-compute/internal/upstream"
)

// Caller is an authenticated request's identity.
type Caller struct {
	Sub     string // subscription ID
	Plan    string
	Salt    string    // vLLM cache_salt for this key (CacheSalt)
	Arrived time.Time // when the request reached this enclave; zero = now
	Hop     bool      // passed on by a peer enclave, which serves it if we can't
}

// CacheSalt derives the per-key prefix-cache salt. vLLM reuses KV blocks only
// between requests with the same cache_salt, so without the key nobody (the
// operator included) can reach a customer's saved context. A domain prefix
// keeps it distinct from the key-list hash.
func CacheSalt(key string) string {
	h := sha256.Sum256([]byte("vpc-cache-salt-v1\x00" + key))
	return hex.EncodeToString(h[:])
}

// Row is one request's usage record (no content).
type Row struct {
	At               time.Time `json:"at"`
	RequestID        string    `json:"request_id"`
	Sub              string    `json:"sub"`
	Slot             string    `json:"slot"`
	Status           int       `json:"status"`
	Reason           string    `json:"reason,omitempty"`
	Stream           bool      `json:"stream"`
	PromptTokens     int       `json:"prompt_tokens"`
	CachedTokens     int       `json:"cached_tokens"`
	CompletionTokens int       `json:"completion_tokens"`
	WaitMs           int       `json:"wait_ms"`
	DurationMs       int       `json:"duration_ms"`
	// LiveContext is the subscription's live context with this request at
	// its final size: the total held when it was admitted, with its estimate
	// replaced by its prompt + answer (never less than either). Only counts.
	LiveContext int `json:"live_context,omitempty"`
}

type Proxy struct {
	Eng          *upstream.Engine
	Lim          *limits.Limiter
	Line         *gpuline.Line // this GPU's waiting line; nil = none
	Report       func(Row)     // usage sink; nil = none
	Slot         string
	PublicModel  string
	Aliases      map[string]bool
	OwnedBy      string // /v1/models owned_by: the weights' publisher
	ModelCreated int64
	MaxBody      int64
	Budget       int           // live-context budget per subscription (524288)
	MaxOutput    int           // answer cap (65536)
	QueueWait    time.Duration // how long a request waits for room in its subscription's budget (60 s)
	GPUWait      time.Duration // how long a request waits in the GPU line, counted from arrival (5 min)
	HopGPUWait   time.Duration // the same for a request a peer passed on (60 s): the peer then serves it with the time left
	ImageTokens  int           // prompt estimate per image until the engine reports
	// KeepAlive is how long a stream may stay silent, once the engine has
	// taken the request, before the enclave sends an SSE comment line, so that
	// clients and proxies with idle timeouts keep the connection; 0 = never.
	// Nothing is sent during QueueWait and GPUWait (the status is still open),
	// nor for an answer that is not streamed.
	KeepAlive time.Duration
	// Effort is the reasoning effort a request gets when it chooses none
	// (xhigh, high, medium or low); "" passes only the thinking switch.
	Effort string
	Log    *slog.Logger
	// Receipts signs an AIR receipt for every completed answer; nil = none.
	Receipts atomic.Pointer[Receipts]
}

// Receipts is the enclave's receipt signer and the attestation document
// that binds its keys (GET /v1/air/attestation), which an answer carries
// when the caller asks for it.
type Receipts struct {
	Issuer *air.Issuer
	Doc    json.RawMessage // compact JSON, one line
}

// receiptIn is what a request contributes to its AIR receipt.
type receiptIn struct {
	nonce   []byte   // the caller's AIR-Nonce header, if any
	request [32]byte // SHA-256 of the request body bytes as received
	withDoc bool     // AIR-Attestation: include
}

// receipt is one signed answer, encoded for transport (base64url).
type receipt struct {
	cose, pq, id string // pq: the ML-DSA-65 countersignature, "" if none
}

// issue signs the receipt for one finished answer. The zero receipt when
// receipts are off or signing failed.
func (p *Proxy) issue(rs *Receipts, in receiptIn, response [32]byte, started time.Time) receipt {
	if rs == nil {
		return receipt{}
	}
	r, id, err := rs.Issuer.Issue(air.Answer{RequestHash: in.request, ResponseHash: response, Nonce: in.nonce, Started: started})
	if err != nil {
		p.Log.Warn("air receipt not issued", "err", err)
		return receipt{}
	}
	out := receipt{cose: air.Encode(r), id: id}
	cs, err := rs.Issuer.Countersign(r)
	if err != nil {
		p.Log.Warn("air receipt not countersigned", "err", err)
		return receipt{} // never hand out a receipt the document says must be countersigned without it
	}
	if cs != nil {
		out.pq = air.Encode(cs)
	}
	return out
}

func newRequestID() string {
	b := make([]byte, 12)
	_, _ = rand.Read(b)
	return "req_" + hex.EncodeToString(b)
}

// Models serves GET /v1/models. The terminator writes this answer itself:
// vLLM's own says owned_by "vllm" and names the weight repo.
func (p *Proxy) Models(w http.ResponseWriter, r *http.Request) {
	httpx.JSON(w, 200, map[string]any{"object": "list", "data": []any{p.model()}})
}

// Model serves GET /v1/models/{model...}; the aliases resolve to the product.
func (p *Proxy) Model(w http.ResponseWriter, r *http.Request) {
	m := r.PathValue("model")
	if m != p.PublicModel && !p.Aliases[m] {
		httpx.Error(w, 404, "invalid_request_error", "model_not_found", "The model does not exist or you do not have access to it.")
		return
	}
	httpx.JSON(w, 200, p.model())
}

func (p *Proxy) model() map[string]any {
	return map[string]any{"id": p.PublicModel, "object": "model", "created": p.ModelCreated, "owned_by": p.OwnedBy}
}

// ChatCompletions serves POST /v1/chat/completions for an authenticated
// caller:
//
//  1. request shape (normalize);
//  2. the subscription's live-context budget (package limits): wait up to
//     QueueWait for room, then 429. A full budget is the customer's own
//     load, so the answer comes quickly;
//  3. this GPU's waiting line (package gpuline): wait until GPUWait after
//     arrival, then 503 with Retry-After. A full GPU is our load, so the
//     request waits longer (OpenAI-style 503 server_overloaded when it
//     can't). A request a peer passed on waits only HopGPUWait, so a busy
//     home answers 503 early and the peer serves it with the time left;
//  4. forward, always streamed upstream, while the live context follows
//     the engine's running usage;
//  5. count.
func (p *Proxy) ChatCompletions(w http.ResponseWriter, r *http.Request, c Caller) {
	start := time.Now()
	reqID := newRequestID()
	w.Header().Set("x-request-id", reqID)
	row := Row{At: start, RequestID: reqID, Sub: c.Sub, Slot: p.Slot}
	admitted := time.Time{}
	finish := func() {
		row.DurationMs = int(time.Since(start).Milliseconds())
		if admitted.IsZero() {
			row.WaitMs = row.DurationMs
		}
		if p.Report != nil {
			p.Report(row)
		}
	}
	reject := func(status int, reason, typ, code, msg string) {
		row.Status, row.Reason = status, reason
		finish()
		httpx.Error(w, status, typ, code, msg)
	}
	clientGone := func() {
		row.Status, row.Reason = 499, "client_closed"
		finish()
	}

	// 1. request shape
	raw, err := io.ReadAll(http.MaxBytesReader(w, r.Body, p.MaxBody))
	if err != nil {
		reject(413, "body_too_large", "invalid_request_error", "request_too_large", "Request body is too large.")
		return
	}
	ar := receiptIn{request: sha256.Sum256(raw)}
	if v := r.Header.Get("AIR-Nonce"); v != "" {
		b, err := hex.DecodeString(v)
		if err != nil || len(b) < 8 || len(b) > 64 {
			reject(400, "invalid_request", "invalid_request_error", "invalid_air_nonce",
				"The AIR-Nonce header must be 8 to 64 bytes written as hex (16 to 128 hex characters).")
			return
		}
		ar.nonce = b
	}
	switch v := r.Header.Get("AIR-Attestation"); {
	case v == "":
	case strings.EqualFold(v, "include"):
		ar.withDoc = true
	default:
		reject(400, "invalid_request", "invalid_request_error", "invalid_air_attestation",
			"The AIR-Attestation header must be \"include\" (to get the attestation document with the answer) or absent.")
		return
	}
	n, rerr := normalize(raw, p.PublicModel, p.Aliases, p.MaxOutput, p.ImageTokens, p.Effort)
	if rerr != nil {
		row.Status, row.Reason = rerr.status, "invalid_request"
		finish()
		var param *string
		if rerr.param != "" {
			param = &rerr.param
		}
		httpx.JSON(w, rerr.status, map[string]httpx.APIError{"error": {Message: rerr.msg, Type: "invalid_request_error", Param: param, Code: rerr.code}})
		return
	}
	n.body = upstream.SetTopLevelString(n.body, "cache_salt", c.Salt)
	row.Stream = n.stream

	// 2. the subscription's live-context budget. The prompt is estimated until
	// the engine reports it (capped at the budget, so a lone request always
	// fits). Limiter errors fail open: a Valkey blip must not take inference
	// down; the GPU line below still protects the engine.
	ctx := r.Context()
	budget := p.Budget
	est := min(n.promptEst, budget)
	wctx, cancelWait := context.WithDeadline(ctx, start.Add(p.QueueWait))
	defer cancelWait()
	member := reqID
	ok, st, err := p.Lim.Acquire(wctx, c.Sub, budget, est, member)
	if err != nil {
		p.Log.Warn("limiter unavailable, failing open", "err", err)
		ok, member, st = true, "", limits.State{}
	}
	if !ok {
		if ctx.Err() != nil {
			clientGone()
			return
		}
		httpx.RetryAfter(w, 2*time.Second)
		reject(429, "live_context", "tokens", "rate_limit_exceeded", fmt.Sprintf(
			"Your subscription's live context is full: %s in progress hold %s of %s tokens, and this request needs about %s. "+
				"We waited %s for room. Retry when a request finishes, or contact us to add a subscription.",
			plural(st.Requests, "request", "requests"), commas(st.InUse), commas(budget), commas(est), fmtDur(p.QueueWait)))
		return
	}
	released := false
	release := func() {
		if member != "" && !released {
			released = true
			rctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
			_ = p.Lim.Release(rctx, c.Sub, member)
			cancel()
		}
	}
	defer release()

	cancelWait()

	// keep the budget lease alive while the request waits in the GPU line
	// (up to GPUWait, longer than the lease) and while the answer runs
	stopRefresh := make(chan struct{})
	refreshDone := make(chan struct{})
	if member != "" {
		go func() {
			defer close(refreshDone)
			t := time.NewTicker(limits.LeaseTTL / 3)
			defer t.Stop()
			for {
				select {
				case <-stopRefresh:
					return
				case <-t.C:
					rctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
					_ = p.Lim.Update(rctx, c.Sub, member, -1)
					cancel()
				}
			}
		}()
	} else {
		close(refreshDone)
	}
	defer func() { close(stopRefresh); <-refreshDone }() // runs before release (LIFO)

	// 3. this GPU's waiting line
	var ticket *gpuline.Ticket
	if p.Line != nil {
		arrived := c.Arrived
		if arrived.IsZero() {
			arrived = start
		}
		deadline := arrived.Add(p.GPUWait)
		if c.Hop {
			deadline = time.Now().Add(p.HopGPUWait)
		}
		gctx, cancelGPU := context.WithDeadline(ctx, deadline)
		ticket, err = p.Line.Acquire(gctx, c.Sub, int64(est))
		cancelGPU()
		if err != nil {
			if ctx.Err() != nil {
				clientGone()
				return
			}
			httpx.RetryAfter(w, 5*time.Second)
			reject(503, "gpu_busy", "server_error", "server_overloaded",
				"The service is busy right now and your request waited "+fmtDur(time.Since(arrived).Round(time.Second))+" without room. Please retry shortly.")
			return
		}
		defer ticket.Release()
	}
	admitted = time.Now()
	row.WaitMs = int(admitted.Sub(start).Milliseconds())

	// 4. forward + 5. count
	tr := &tracker{p: p, sub: c.Sub, member: member, ticket: ticket, pushed: est, pushedAt: time.Now()}
	u := p.forward(w, r, n, &row, tr, ar)
	if u != nil {
		row.PromptTokens, row.CachedTokens, row.CompletionTokens = u.PromptTokens, u.Cached(), u.CompletionTokens
	}
	row.LiveContext = liveContext(st.InUse, est, row.PromptTokens+row.CompletionTokens)
	finish()
}

// tracker follows the engine's running usage (prompt + answer so far) into
// the subscription's lease and the GPU ticket. Valkey writes are batched: a
// push happens when the live context moved by 256+ tokens or 1+ s passed.
type tracker struct {
	p        *Proxy
	sub      string
	member   string
	ticket   *gpuline.Ticket
	pushed   int
	pushedAt time.Time
}

func (t *tracker) observe(u *upstream.Usage) {
	if u == nil {
		return
	}
	live := u.PromptTokens + u.CompletionTokens
	d := live - t.pushed
	if d == 0 || (d < 256 && d > -256 && time.Since(t.pushedAt) < time.Second) {
		return
	}
	t.pushed, t.pushedAt = live, time.Now()
	if t.ticket != nil {
		t.ticket.Grow(int64(live))
	}
	if t.member != "" {
		ctx, cancel := context.WithTimeout(context.Background(), time.Second)
		if err := t.p.Lim.Update(ctx, t.sub, t.member, live); err != nil {
			t.p.Log.Warn("live-context update failed", "err", err)
		}
		cancel()
	}
}

var errClientGone = errors.New("proxy: the client closed the stream")

type chunkView struct {
	Choices []json.RawMessage `json:"choices"`
	Usage   *upstream.Usage   `json:"usage"`
	Error   json.RawMessage   `json:"error"`
}

// forward runs the request on the engine (always a stream with running usage)
// and answers the client as a stream or, if it asked for one, a single
// chat.completion assembled from the chunks.
//
// A completed answer carries an AIR receipt over the request bytes and the
// answer bytes: in the AIR-Receipt header (with AIR-Receipt-Id) for a
// single answer, whose body is the hashed bytes; for a stream, as the SSE
// comment line ": air-receipt <base64url>" just before "data: [DONE]", over
// every byte of the stream before that line. SSE clients skip comment lines.
// While the engine is silent the stream carries ": keep-alive" lines, which
// the receipt covers like any other byte. Its ML-DSA-65 countersignature
// follows in AIR-Receipt-PQ or the line ": air-receipt-pq <base64url>".
//
// With "AIR-Attestation: include" the answer also carries the attestation
// document (the same bytes as GET /v1/air/attestation), inside what
// response_hash covers: the top-level "air_attestation" field of a single
// answer, or the line ": air-attestation <JSON>" just before the receipt.
func (p *Proxy) forward(w http.ResponseWriter, r *http.Request, n *normalized, row *Row, tr *tracker, ar receiptIn) *upstream.Usage {
	started := time.Now()
	sent := sha256.New() // every answer byte written, for response_hash
	write := func(b []byte) error {
		sent.Write(b)
		_, err := w.Write(b)
		return err
	}
	s, err := p.Eng.ChatStream(r.Context(), n.body)
	if err != nil {
		if r.Context().Err() != nil {
			row.Status, row.Reason = 499, "client_closed"
			return nil
		}
		p.engineError(w, err, row)
		return nil
	}
	defer s.Close()

	var rc *http.ResponseController
	if n.stream {
		rc = http.NewResponseController(w)
		h := w.Header()
		h.Set("Content-Type", "text/event-stream")
		h.Set("Cache-Control", "no-cache")
		h.Set("X-Accel-Buffering", "no")
		w.WriteHeader(200)
		_ = rc.Flush()
	}
	row.Status = 200
	var asm assembler
	var usage *upstream.Usage
	fail := func(status int, reason, code, msg string) *upstream.Usage {
		row.Status, row.Reason = status, reason
		if n.stream {
			b, _ := json.Marshal(map[string]any{"error": map[string]any{"message": msg, "type": "server_error", "param": nil, "code": code}})
			_ = write(append(append([]byte("data: "), b...), '\n', '\n'))
			_ = rc.Flush()
		} else {
			httpx.Error(w, status, "server_error", code, msg)
		}
		return usage
	}
	// next returns the engine's next chunk; while a stream waits for it, a
	// comment line goes out every KeepAlive. A write error means the client left.
	type result struct {
		chunk []byte
		err   error
	}
	next := s.Next
	if n.stream && p.KeepAlive > 0 {
		tick := time.NewTicker(p.KeepAlive)
		defer tick.Stop()
		next = func() ([]byte, error) {
			got := make(chan result, 1) // buffered: the read ends on its own after an early return
			go func() {
				chunk, err := s.Next()
				got <- result{chunk, err}
			}()
			tick.Reset(p.KeepAlive)
			for {
				select {
				case g := <-got:
					return g.chunk, g.err
				case <-tick.C:
					if err := write([]byte(": keep-alive\n\n")); err != nil {
						return nil, errClientGone
					}
					if err := rc.Flush(); err != nil {
						return nil, errClientGone
					}
				}
			}
		}
	}
	for {
		chunk, err := next()
		if err == io.EOF {
			break
		}
		if err != nil {
			if errors.Is(err, errClientGone) || r.Context().Err() != nil {
				row.Status, row.Reason = 499, "client_closed"
				return usage
			}
			p.Log.Warn("engine stream error", "err", err)
			return fail(502, "engine_stream_error", "stream_interrupted", "The inference stream was interrupted.")
		}
		var cv chunkView
		_ = json.Unmarshal(chunk, &cv)
		if len(cv.Error) > 0 && string(cv.Error) != "null" {
			p.Log.Warn("engine error mid-stream")
			return fail(502, "engine_stream_error", "stream_interrupted", "The model stopped with an error while answering. Please retry.")
		}
		if cv.Usage != nil {
			usage = cv.Usage
			tr.observe(cv.Usage)
		}
		if !n.stream {
			asm.add(chunk)
			continue
		}
		if len(cv.Choices) == 0 && cv.Usage != nil {
			if !n.clientUsage {
				continue // the usage chunk we asked for to count
			}
		} else if cv.Usage != nil {
			// running usage is ours; OpenAI streams carry usage only on the
			// final chunk (null before it when include_usage is on)
			if n.clientUsage {
				chunk = upstream.SetTopLevelRaw(chunk, "usage", json.RawMessage("null"))
			} else {
				chunk = upstream.SetTopLevelRaw(chunk, "usage", nil)
			}
		}
		chunk = p.publicModel(chunk)
		if err := write(append(append([]byte("data: "), chunk...), '\n', '\n')); err != nil {
			row.Status, row.Reason = 499, "client_closed"
			return usage
		}
		_ = rc.Flush()
	}
	rs := p.Receipts.Load()
	if n.stream {
		if rs != nil && ar.withDoc {
			_ = write([]byte(": air-attestation " + string(rs.Doc) + "\n\n"))
		}
		var sum [32]byte
		sent.Sum(sum[:0])
		if rcpt := p.issue(rs, ar, sum, started); rcpt.cose != "" {
			_, _ = w.Write([]byte(": air-receipt " + rcpt.cose + "\n\n"))
			if rcpt.pq != "" {
				_, _ = w.Write([]byte(": air-receipt-pq " + rcpt.pq + "\n\n"))
			}
		}
		_, _ = w.Write([]byte("data: [DONE]\n\n"))
		_ = rc.Flush()
		return usage
	}
	body := p.publicModel(asm.body())
	if rs != nil && ar.withDoc {
		body = upstream.SetTopLevelRaw(body, "air_attestation", rs.Doc)
	}
	w.Header().Set("Content-Type", "application/json")
	if rcpt := p.issue(rs, ar, sha256.Sum256(body), started); rcpt.cose != "" {
		w.Header().Set("AIR-Receipt", rcpt.cose)
		w.Header().Set("AIR-Receipt-Id", rcpt.id)
		if rcpt.pq != "" {
			w.Header().Set("AIR-Receipt-PQ", rcpt.pq)
		}
	}
	w.WriteHeader(200)
	_, _ = w.Write(body)
	return usage
}

// publicModel makes a response body customer-safe: "model" is always the
// product name (vLLM answers with its first served name), and vLLM's
// "system_fingerprint" (engine build and layout) becomes an opaque
// "fp_<10 hex>", OpenAI's format.
func (p *Proxy) publicModel(b []byte) []byte {
	var m map[string]json.RawMessage
	if json.Unmarshal(b, &m) != nil {
		return b
	}
	m["model"], _ = json.Marshal(p.PublicModel)
	if fp, ok := m["system_fingerprint"]; ok && string(fp) != "null" {
		sum := sha256.Sum256(fp)
		m["system_fingerprint"], _ = json.Marshal("fp_" + hex.EncodeToString(sum[:5]))
	}
	out, err := json.Marshal(m)
	if err != nil {
		return b
	}
	return out
}

func (p *Proxy) engineError(w http.ResponseWriter, err error, row *Row) {
	var se *upstream.StatusError
	switch {
	case errors.As(err, &se) && se.Status >= 400 && se.Status < 500 && se.Status != 429:
		// The engine rejected the request itself (e.g. context length).
		row.Status, row.Reason = se.Status, "engine_rejected"
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(se.Status)
		_, _ = w.Write(sanitizeEngineError(se.Body))
	case errors.As(err, &se) && (se.Status == 429 || se.Status == 503):
		row.Status, row.Reason = 503, "engine_busy"
		httpx.RetryAfter(w, 2*time.Second)
		httpx.Error(w, 503, "server_error", "server_overloaded", "The service is temporarily at capacity. Please retry shortly.")
	default:
		row.Status, row.Reason = 502, "engine_error"
		p.Log.Warn("engine failure", "err", err)
		httpx.Error(w, 502, "server_error", "upstream_error", "The model failed to respond. Please retry.")
	}
}

// sanitizeEngineError keeps the engine's message (useful: "maximum context
// length is 131072 tokens…") but normalises it to the OpenAI error shape.
func sanitizeEngineError(b []byte) []byte {
	var v struct {
		Message string `json:"message"`
		Error   *struct {
			Message string `json:"message"`
		} `json:"error"`
	}
	_ = json.Unmarshal(b, &v)
	msg := v.Message
	if v.Error != nil && v.Error.Message != "" {
		msg = v.Error.Message
	}
	if msg == "" {
		msg = "The request was rejected by the model."
	}
	out, _ := json.Marshal(map[string]any{"error": map[string]any{"message": msg, "type": "invalid_request_error", "param": nil, "code": "invalid_request_error"}})
	return out
}

func fmtDur(d time.Duration) string {
	if d <= 0 {
		return "0s"
	}
	if d < time.Second {
		return strconv.FormatInt(d.Milliseconds(), 10) + "ms"
	}
	if d%time.Second == 0 {
		return strconv.FormatInt(int64(d/time.Second), 10) + "s"
	}
	return strconv.FormatFloat(d.Seconds(), 'f', 1, 64) + "s"
}

// commas renders 131072 as "131,072".
func commas(n int) string {
	if n < 0 {
		return "-" + commas(-n)
	}
	s := strconv.Itoa(n)
	for i := len(s) - 3; i > 0; i -= 3 {
		s = s[:i] + "," + s[i:]
	}
	return s
}

func plural(n int, one, many string) string {
	if n == 1 {
		return "1 " + one
	}
	return strconv.Itoa(n) + " " + many
}

// liveContext is the admitted total with this request's estimate replaced by
// its final size, never less than either.
func liveContext(admitted, est, final int) int {
	return max(admitted, admitted-est+final, final)
}
