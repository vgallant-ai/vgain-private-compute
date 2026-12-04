package main

import (
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/vgallant-ai/vgain-private-compute/internal/evidence"
	"github.com/vgallant-ai/vgain-private-compute/internal/tlsid"
)

// The audit's case: junk requests must not use up the attestation allowance,
// and one source address must not use up another's (the brokers and the peer
// enclave call from their own pod addresses).
func TestAttestationAllowance(t *testing.T) {
	id, err := tlsid.New([]string{"enclave.test"})
	if err != nil {
		t.Fatal(err)
	}
	s := &server{
		id:     id,
		anonRL: &buckets{rate: 0, burst: 1, max: 16},
		src:    &evidence.Source{AAURL: "http://127.0.0.1:1", HC: &http.Client{Timeout: time.Second}},
		log:    slog.New(slog.NewTextHandler(io.Discard, nil)),
	}
	call := func(addr, nonce string) int {
		r := httptest.NewRequest("GET", "/v1/attestation?gpu=0&nonce="+nonce, nil)
		r.RemoteAddr = addr + ":40000"
		w := httptest.NewRecorder()
		s.attestation(w, r)
		return w.Code
	}
	good := strings.Repeat("ab", 32)
	for range 10 {
		if c := call("10.0.0.1", "junk"); c != 400 {
			t.Fatalf("junk nonce: %d", c)
		}
	}
	if c := call("10.0.0.1", good); c == 429 {
		t.Fatal("junk requests used up the allowance")
	}
	if c := call("10.0.0.1", good); c != 429 {
		t.Fatalf("allowance not enforced: %d", c)
	}
	if c := call("10.244.0.7", good); c == 429 {
		t.Fatal("one address used up another's allowance")
	}
}

func TestBucketsStartOver(t *testing.T) {
	bs := &buckets{rate: 0, burst: 1, max: 2}
	bs.get("a").take()
	bs.get("b")
	if !bs.get("c").take() || len(bs.m) != 1 {
		t.Fatal("full map did not start over")
	}
}
