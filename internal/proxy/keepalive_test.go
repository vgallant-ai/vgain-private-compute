package proxy

import (
	"bufio"
	"bytes"
	"crypto/sha256"
	"errors"
	"net/http"
	"net/http/httptest"
	"runtime"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/vgallant-ai/vgain-private-compute/internal/air"
)

// slowEngine answers like fakeEngine after staying silent for wait.
func slowEngine(t *testing.T, wait time.Duration) *httptest.Server {
	fast := fakeEngine(t)
	t.Cleanup(fast.Close)
	return httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(200)
		_ = http.NewResponseController(w).Flush()
		select {
		case <-time.After(wait):
		case <-r.Context().Done():
			return
		}
		fast.Config.Handler.ServeHTTP(w, r)
	}))
}

const streamBody = `{"model":"vgain/test","stream":true,"messages":[{"role":"user","content":"hi"}]}`

// A silent stream carries comment lines, only before the first chunk here, and
// the receipt covers them.
func TestKeepAliveStream(t *testing.T) {
	eng := slowEngine(t, 300*time.Millisecond)
	defer eng.Close()
	p, pub, _ := receiptProxy(t, eng.URL)
	p.KeepAlive = 50 * time.Millisecond
	out := call(p, streamBody, "").Body.Bytes()
	const ka = ": keep-alive\n\n"
	if n := bytes.Count(out, []byte(ka)); n < 2 || n > 6 {
		t.Fatalf("%d keep-alive lines: %s", n, out)
	}
	rest := out
	for bytes.HasPrefix(rest, []byte(ka)) {
		rest = rest[len(ka):]
	}
	if !bytes.HasPrefix(rest, []byte("data: {")) || bytes.Contains(rest, []byte(ka)) {
		t.Fatal(string(out))
	}
	i := bytes.Index(out, []byte(": air-receipt "))
	if i < 0 || !bytes.HasSuffix(out, []byte("data: [DONE]\n\n")) {
		t.Fatal(string(out))
	}
	line, _, _ := strings.Cut(string(out[i+len(": air-receipt "):]), "\n")
	rcpt, err := air.Decode(line)
	if err != nil {
		t.Fatal(err)
	}
	req, resp := sha256.Sum256([]byte(streamBody)), sha256.Sum256(out[:i])
	if _, err := air.Verify(rcpt, pub, air.Policy{ExpectedRequest: req[:], ExpectedResponse: resp[:]}); err != nil {
		t.Fatal(err)
	}
}

// A single answer is one JSON body: nothing may come before it. With
// KeepAlive 0 a stream carries no comment line either.
func TestKeepAliveOnlyOnStreams(t *testing.T) {
	eng := slowEngine(t, 150*time.Millisecond)
	defer eng.Close()
	p, _, _ := receiptProxy(t, eng.URL)
	p.KeepAlive = 20 * time.Millisecond
	w := call(p, strings.Replace(streamBody, `"stream":true`, `"stream":false`, 1), "")
	if b := w.Body.String(); w.Code != 200 || !strings.HasPrefix(b, "{") || strings.Contains(b, "keep-alive") {
		t.Fatal(w.Code, b)
	}
	p.KeepAlive = 0
	if b := call(p, streamBody, "").Body.String(); strings.Contains(b, "keep-alive") || !strings.HasPrefix(b, "data: {") {
		t.Fatal(b)
	}
}

type goneWriter struct {
	*httptest.ResponseRecorder
	writes atomic.Int32
}

func (g *goneWriter) Write(b []byte) (int, error) {
	g.writes.Add(1)
	return 0, errors.New("broken pipe")
}

// A keep-alive that cannot be written ends the request at once, so the engine
// stops working for a client that left.
func TestKeepAliveClientGone(t *testing.T) {
	eng := slowEngine(t, 30*time.Second)
	defer eng.Close()
	p, _, _ := receiptProxy(t, eng.URL)
	p.KeepAlive = 20 * time.Millisecond
	var row Row
	p.Report = func(r Row) { row = r }
	w := &goneWriter{ResponseRecorder: httptest.NewRecorder()}
	start := time.Now()
	p.ChatCompletions(w, httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(streamBody)), Caller{Sub: "sub_1"})
	if d := time.Since(start); d > 5*time.Second || w.writes.Load() != 1 || row.Status != 499 || row.Reason != "client_closed" {
		t.Fatal(d, w.writes.Load(), row.Status, row.Reason)
	}
	// the read under way when the write failed ends too
	before := runtime.NumGoroutine()
	for i := 0; i < 20; i++ {
		p.ChatCompletions(&goneWriter{ResponseRecorder: httptest.NewRecorder()},
			httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(streamBody)), Caller{Sub: "sub_1"})
	}
	settled(t, before)
}

// settled waits until the goroutines the test's requests started are gone.
func settled(t *testing.T, before int) {
	t.Helper()
	for end := time.Now().Add(10 * time.Second); runtime.NumGoroutine() > before+5; time.Sleep(50 * time.Millisecond) {
		if time.Now().After(end) {
			t.Fatalf("%d goroutines, %d before", runtime.NumGoroutine(), before)
		}
	}
}

// Over a real connection each line reaches the client while the engine is
// still silent (it is flushed, not left in the server's buffer), and the pause
// restarts after every chunk.
func TestKeepAliveReachesClient(t *testing.T) {
	release := make(chan struct{})
	eng := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(200)
		_ = http.NewResponseController(w).Flush()
		select {
		case <-release:
		case <-r.Context().Done():
			return
		}
		// chunks closer together than KeepAlive: no comment line between them
		for i := 0; i < 12; i++ {
			_, _ = w.Write([]byte(`data: {"id":"c1","object":"chat.completion.chunk","created":1,"model":"engine","choices":[{"index":0,"delta":{"content":"x"},"finish_reason":null}]}` + "\n\n"))
			_ = http.NewResponseController(w).Flush()
			time.Sleep(50 * time.Millisecond)
		}
		_, _ = w.Write([]byte("data: [DONE]\n\n"))
	}))
	defer eng.Close()
	p, _, _ := receiptProxy(t, eng.URL)
	p.KeepAlive = 250 * time.Millisecond
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		p.ChatCompletions(w, r, Caller{Sub: "sub_1"})
	}))
	defer srv.Close()
	r, err := (&http.Client{Timeout: 20 * time.Second}).Post(srv.URL, "application/json", strings.NewReader(streamBody))
	if err != nil {
		t.Fatal(err)
	}
	defer r.Body.Close()
	br := bufio.NewReader(r.Body)
	for i := 0; i < 2; i++ { // the engine has sent nothing yet
		for _, want := range []string{": keep-alive\n", "\n"} {
			if got, err := br.ReadString('\n'); err != nil || got != want {
				t.Fatalf("line %q, err %v", got, err)
			}
		}
	}
	close(release)
	var rest bytes.Buffer
	_, _ = rest.ReadFrom(br)
	out := rest.String()
	if i := strings.Index(out, "data: {"); i < 0 || strings.Contains(out[i:], "keep-alive") || !strings.HasSuffix(out, "data: [DONE]\n\n") {
		t.Fatal(out)
	}
}
