package proxy

import (
	"bytes"
	"crypto/ed25519"
	"crypto/mldsa"
	"crypto/sha256"
	"encoding/json"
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

const testDoc = `{"format":"air-key-v2","receipt_key":"ab","attestation":{"nonce":"cd"}}`

func receiptProxy(t *testing.T, eng string) (*Proxy, ed25519.PublicKey, *mldsa.PublicKey) {
	pub, key, _ := ed25519.GenerateKey(nil)
	pq, _ := mldsa.GenerateKey(mldsa.MLDSA65())
	m := make([]byte, 48)
	iss, err := air.NewIssuer(key, air.Claims{Issuer: "api.test", ModelID: "vgain/test", ModelVersion: "1",
		ModelHash: [32]byte{7}, AttestationDocHash: [32]byte{8}, Measurements: air.TDX(m, [4][]byte{m, m, m, m}),
		PolicyVersion: "rel", SecurityMode: air.ModeProduction})
	if err != nil {
		t.Fatal(err)
	}
	iss.SetPQ(pq)
	p := &Proxy{
		Eng:  &upstream.Engine{BaseURL: eng, HC: http.DefaultClient},
		Lim:  limits.New(redis.NewClient(&redis.Options{Addr: "127.0.0.1:1", MaxRetries: -1})),
		Slot: "r00", PublicModel: "vgain/test", MaxBody: 1 << 20,
		Budget: 131072, MaxOutput: 32768, ImageTokens: 1500, QueueWait: time.Second,
		Log: slog.New(slog.NewTextHandler(io.Discard, nil)),
	}
	p.Receipts.Store(&Receipts{Issuer: iss, Doc: json.RawMessage(testDoc)})
	return p, pub, pq.PublicKey()
}

func call(p *Proxy, body, nonce string, hdr ...string) *httptest.ResponseRecorder {
	r := httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(body))
	if nonce != "" {
		r.Header.Set("AIR-Nonce", nonce)
	}
	for i := 0; i+1 < len(hdr); i += 2 {
		r.Header.Set(hdr[i], hdr[i+1])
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
	p, pub, pq := receiptProxy(t, eng.URL)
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
	cs, err := air.Decode(w.Header().Get("AIR-Receipt-PQ"))
	if err != nil {
		t.Fatal(err)
	}
	if err := air.VerifyCountersignature(cs, rcpt, pq); err != nil {
		t.Fatal(err)
	}
	if strings.Contains(w.Body.String(), "air_attestation") {
		t.Fatal("document sent unasked")
	}
}

// Asked for, the document rides inside the answer, so response_hash covers it.
func TestReceiptSingleAnswerWithDocument(t *testing.T) {
	eng := fakeEngine(t)
	defer eng.Close()
	p, pub, _ := receiptProxy(t, eng.URL)
	body := `{"model":"vgain/test","messages":[{"role":"user","content":"hi"}]}`
	w := call(p, body, "", "AIR-Attestation", "include")
	var got struct {
		Doc     json.RawMessage `json:"air_attestation"`
		Choices []any           `json:"choices"`
	}
	if err := json.Unmarshal(w.Body.Bytes(), &got); err != nil || string(got.Doc) != testDoc || len(got.Choices) != 1 {
		t.Fatal(err, w.Body.String())
	}
	rcpt, _ := air.Decode(w.Header().Get("AIR-Receipt"))
	resp := sha256.Sum256(w.Body.Bytes())
	if _, err := air.Verify(rcpt, pub, air.Policy{ExpectedResponse: resp[:]}); err != nil {
		t.Fatal(err)
	}
	if w := call(p, body, "", "AIR-Attestation", "yes"); w.Code != 400 || !strings.Contains(w.Body.String(), "invalid_air_attestation") {
		t.Fatal(w.Code, w.Body.String())
	}
}

// A stream carries its receipt as an SSE comment just before [DONE], over
// every byte before that line.
func TestReceiptStream(t *testing.T) {
	eng := fakeEngine(t)
	defer eng.Close()
	p, pub, pq := receiptProxy(t, eng.URL)
	body := `{"model":"vgain/test","stream":true,"messages":[{"role":"user","content":"hi"}]}`
	w := call(p, body, "", "AIR-Attestation", "Include")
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
	// The document line comes just before the receipt, inside what it covers.
	if !bytes.HasSuffix(out[:i], []byte("\n\n: air-attestation "+testDoc+"\n\n")) {
		t.Fatal(string(out))
	}
	// The countersignature line comes just after it.
	rest := out[i+len(": air-receipt ")+len(line)+2:]
	if !bytes.HasPrefix(rest, []byte(": air-receipt-pq ")) {
		t.Fatal(string(rest))
	}
	pl := rest[len(": air-receipt-pq "):]
	cs, err := air.Decode(string(pl[:bytes.IndexByte(pl, '\n')]))
	if err != nil {
		t.Fatal(err)
	}
	if err := air.VerifyCountersignature(cs, rcpt, pq); err != nil {
		t.Fatal(err)
	}
}

func TestReceiptOffAndBadNonce(t *testing.T) {
	eng := fakeEngine(t)
	defer eng.Close()
	p, _, _ := receiptProxy(t, eng.URL)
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
