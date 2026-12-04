package proxy

import (
	"bytes"
	"crypto/ed25519"
	"crypto/sha256"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/redis/go-redis/v9"

	"github.com/vgallant-ai/vgain-private-compute/internal/air"
	"github.com/vgallant-ai/vgain-private-compute/internal/limits"
	"github.com/vgallant-ai/vgain-private-compute/internal/upstream"
)

// fakeEngine streams a two-chunk answer with running usage, as vLLM does.
func fakeEngine(t *testing.T) *httptest.Server {
	return httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		u := `"usage":{"prompt_tokens":3,"completion_tokens":%d,"total_tokens":%d}`
		for i, part := range []string{"Hel", "lo"} {
			fin := "null"
			if i == 1 {
				fin = `"stop"`
			}
			fmt.Fprintf(w, `data: {"id":"c1","object":"chat.completion.chunk","created":1,"model":"engine","choices":[{"index":0,"delta":{"content":%q},"finish_reason":%s}],`+u+"}\n\n", part, fin, i+1, i+4)
		}
		fmt.Fprintf(w, `data: {"id":"c1","object":"chat.completion.chunk","created":1,"model":"engine","choices":[],`+u+"}\n\n", 2, 5)
		fmt.Fprint(w, "data: [DONE]\n\n")
	}))
}

func receiptProxy(t *testing.T, eng string) (*Proxy, ed25519.PublicKey) {
	pub, key, _ := ed25519.GenerateKey(nil)
	m := make([]byte, 48)
	iss, err := air.NewIssuer(key, air.Claims{Issuer: "api.test", ModelID: "vgain/test", ModelVersion: "1",
		ModelHash: [32]byte{7}, AttestationDocHash: [32]byte{8}, Measurements: air.TDX(m, [4][]byte{m, m, m, m}),
		PolicyVersion: "rel", SecurityMode: air.ModeProduction})
	if err != nil {
		t.Fatal(err)
	}
	p := &Proxy{
		Eng:  &upstream.Engine{BaseURL: eng, HC: http.DefaultClient},
		Lim:  limits.New(redis.NewClient(&redis.Options{Addr: "127.0.0.1:1", MaxRetries: -1})),
		Slot: "r00", PublicModel: "vgain/test", MaxBody: 1 << 20,
		Budget: 131072, MaxOutput: 32768, ImageTokens: 1500, QueueWait: time.Second,
		Log: slog.New(slog.NewTextHandler(io.Discard, nil)),
	}
	p.Receipts.Store(iss)
	return p, pub
}

func call(p *Proxy, body, nonce string) *httptest.ResponseRecorder {
	r := httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(body))
	if nonce != "" {
		r.Header.Set("AIR-Nonce", nonce)
	}
	w := httptest.NewRecorder()
	p.ChatCompletions(w, r, Caller{Sub: "sub_1"})
	return w
}

// A single answer carries its receipt in AIR-Receipt; the receipt's hashes
// are of exactly the bytes the caller sent and received.
func TestReceiptSingleAnswer(t *testing.T) {
	eng := fakeEngine(t)
	defer eng.Close()
	p, pub := receiptProxy(t, eng.URL)
	body := `{"model":"vgain/test","messages":[{"role":"user","content":"hi"}]}`
	w := call(p, body, "00112233445566778899")
	if w.Code != 200 {
		t.Fatal(w.Code, w.Body.String())
	}
	rcpt, err := air.Decode(w.Header().Get("AIR-Receipt"))
	if err != nil {
		t.Fatal(err)
	}
	req, resp := sha256.Sum256([]byte(body)), sha256.Sum256(w.Body.Bytes())
	c, err := air.Verify(rcpt, pub, air.Policy{MaxAge: time.Minute, ExpectedRequest: req[:], ExpectedResponse: resp[:],
		ExpectedNonce: []byte{0, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99}})
	if err != nil {
		t.Fatal(err)
	}
	if air.UUID(c.CTI) != w.Header().Get("AIR-Receipt-Id") || !strings.Contains(w.Body.String(), `"Hello"`) {
		t.Fatal(w.Header(), w.Body.String())
	}
}

// A stream carries its receipt as an SSE comment just before [DONE], over
// every byte before that line.
func TestReceiptStream(t *testing.T) {
	eng := fakeEngine(t)
	defer eng.Close()
	p, pub := receiptProxy(t, eng.URL)
	body := `{"model":"vgain/test","stream":true,"messages":[{"role":"user","content":"hi"}]}`
	w := call(p, body, "")
	out := w.Body.Bytes()
	i := bytes.Index(out, []byte(": air-receipt "))
	if w.Code != 200 || i < 0 || !bytes.HasSuffix(out, []byte("data: [DONE]\n\n")) {
		t.Fatal(w.Code, string(out))
	}
	line := out[i+len(": air-receipt "):]
	line = line[:bytes.IndexByte(line, '\n')]
	rcpt, err := air.Decode(string(line))
	if err != nil {
		t.Fatal(err)
	}
	req, resp := sha256.Sum256([]byte(body)), sha256.Sum256(out[:i])
	c, err := air.Verify(rcpt, pub, air.Policy{ExpectedRequest: req[:], ExpectedResponse: resp[:]})
	if err != nil {
		t.Fatal(err)
	}
	if c.Nonce != nil || c.Sequence != 1 || w.Header().Get("AIR-Receipt") != "" {
		t.Fatal(c.Nonce, c.Sequence)
	}
}

func TestReceiptOffAndBadNonce(t *testing.T) {
	eng := fakeEngine(t)
	defer eng.Close()
	p, _ := receiptProxy(t, eng.URL)
	body := `{"model":"vgain/test","messages":[{"role":"user","content":"hi"}]}`
	if w := call(p, body, "abc"); w.Code != 400 || !strings.Contains(w.Body.String(), "invalid_air_nonce") {
		t.Fatal(w.Code, w.Body.String())
	}
	p.Receipts.Store(nil)
	w := call(p, `{"model":"vgain/test","stream":true,"messages":[{"role":"user","content":"hi"}]}`, "")
	if w.Code != 200 || strings.Contains(w.Body.String(), "air-receipt") {
		t.Fatal(w.Body.String())
	}
}
