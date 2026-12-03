package appraise

import (
	"context"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"errors"
	"strings"
	"testing"
	"time"

	"github.com/vgallant-ai/vgain-private-compute/internal/evidence"
)

var (
	spki  = [32]byte{1, 2, 3}
	nonce = make([]byte, 32)
)

func b64(b []byte) string { return base64.RawURLEncoding.EncodeToString(b) }

// answer is a GET /v1/attestation body whose (synthetic) quote carries the
// right REPORTDATA; mut changes it.
func answer(t *testing.T, mut func(m map[string]any, ev map[string]any)) []byte {
	d := evidence.DigestFromKeyHash(spki, nonce)
	q := make([]byte, 48+584+64)
	copy(q[48+520:], evidence.ReportData(d))
	ev := map[string]any{"__cmwc_t": evidence.CollectionType, "tdx": []string{evidence.MediaTDXQuote, b64(q)}}
	m := map[string]any{"format": evidence.Label, "nonce": hex.EncodeToString(nonce), "spki_sha256": hex.EncodeToString(spki[:]),
		"binding": hex.EncodeToString(d[:]), "evidence": ev}
	if mut != nil {
		mut(m, ev)
	}
	b, err := json.Marshal(m)
	if err != nil {
		t.Fatal(err)
	}
	return b
}

func TestCheckRefusesEarly(t *testing.T) {
	other := make([]byte, 32)
	other[0] = 9
	cases := []struct {
		name  string
		mut   func(m, ev map[string]any)
		spki  [32]byte
		nonce []byte
		want  string
	}{
		{"answer for another nonce", nil, spki, other, "not for this nonce"},
		{"answer for another TLS key", nil, [32]byte{9}, nonce, "not for this nonce"},
		{"binding not the digest", func(m, _ map[string]any) { m["binding"] = strings.Repeat("00", 32) }, spki, nonce, "not for this nonce"},
		{"another format", func(m, _ map[string]any) { m["format"] = "attest-v0" }, spki, nonce, "not for this nonce"},
		{"not an attest-v1 collection", func(_, ev map[string]any) { ev["__cmwc_t"] = "tag:example.com,2026:other" }, spki, nonce, "not an attest-v1 collection"},
		{"no TDX evidence", func(_, ev map[string]any) { delete(ev, "tdx") }, spki, nonce, "no tdx evidence"},
		{"TDX evidence of another media type", func(_, ev map[string]any) {
			ev["tdx"] = []string{"application/octet-stream", b64([]byte("q"))}
		}, spki, nonce, "media type"},
		{"TDX evidence not base64url", func(_, ev map[string]any) { ev["tdx"] = []string{evidence.MediaTDXQuote, "!!"} }, spki, nonce, "encoding"},
		{"quote that is not a TDX quote", nil, spki, nonce, ""},
		{"not JSON", func(m, _ map[string]any) { m["evidence"] = "x" }, spki, nonce, "attestation answer"},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			_, err := (&Checker{}).Check(context.Background(), answer(t, c.mut), c.spki, c.nonce, true)
			if err == nil || !strings.Contains(err.Error(), c.want) {
				t.Fatalf("err = %v, want %q", err, c.want)
			}
		})
	}
}

func TestRefusedNamesEveryChecker(t *testing.T) {
	_, err := (&Checker{}).Check(context.Background(), answer(t, nil), spki, nonce, true)
	var re *RefusedError
	if !errors.As(err, &re) || re.Disagree() || len(re.Verdicts) != 3 ||
		!strings.HasPrefix(err.Error(), "all checkers refused: intel_dcap: ") {
		t.Fatalf("err = %v", err)
	}
	re = &RefusedError{Verdicts: Verdicts{CheckerIntelDCAP: "pass", CheckerNRAS: "pass", CheckerTrustee: "policy refused"}}
	if !re.Disagree() || !strings.HasPrefix(re.Error(), "checkers disagree: ") {
		t.Fatalf("disagreement: %v", re)
	}
}

func TestBoundQuote(t *testing.T) {
	q, err := BoundQuote(answer(t, nil), spki, nonce)
	if err != nil || len(q) != 48+584+64 {
		t.Fatalf("bound quote: %d bytes, %v", len(q), err)
	}
	other := make([]byte, 32)
	other[31] = 1
	if _, err := BoundQuote(answer(t, nil), spki, other); err == nil || !strings.Contains(err.Error(), "not bound") {
		t.Fatalf("another nonce: %v", err)
	}
	if _, err := BoundQuote(answer(t, nil), [32]byte{7}, nonce); err == nil || !strings.Contains(err.Error(), "not bound") {
		t.Fatalf("another key: %v", err)
	}
	wrong := answer(t, func(_, ev map[string]any) { ev["tdx"] = []string{"text/plain", b64(q)} })
	if _, err := BoundQuote(wrong, spki, nonce); err == nil {
		t.Fatal("wrong media type accepted")
	}
	short := answer(t, func(_, ev map[string]any) { ev["tdx"] = []string{evidence.MediaTDXQuote, b64(q[:100])} })
	if _, err := BoundQuote(short, spki, nonce); err == nil {
		t.Fatal("short quote accepted")
	}
	if err := VerifyQuote(q, &Cache{Inner: &countGetter{}}); err == nil {
		t.Fatal("a synthetic quote passed the Intel chain check")
	}
}

type countGetter struct {
	n   int
	err error
}

func (g *countGetter) Get(string) (map[string][]string, []byte, error) {
	g.n++
	if g.err != nil {
		return nil, nil, g.err
	}
	return map[string][]string{"X": {"1"}}, []byte("body"), nil
}

func TestCache(t *testing.T) {
	g := &countGetter{}
	c := &Cache{Inner: g, TTL: time.Hour}
	for range 3 {
		if _, b, err := c.Get("https://api.trustedservices.intel.com/a"); err != nil || string(b) != "body" {
			t.Fatal(b, err)
		}
	}
	if g.n != 1 {
		t.Fatalf("fetched %d times", g.n)
	}
	c.Get("https://api.trustedservices.intel.com/b")
	if g.n != 2 {
		t.Fatal("another URL served from the cache")
	}
	c.m["https://api.trustedservices.intel.com/a"] = cached{at: time.Now().Add(-2 * time.Hour)}
	c.Get("https://api.trustedservices.intel.com/a")
	if g.n != 3 {
		t.Fatal("an expired entry was served")
	}
	bad := &countGetter{err: errors.New("PCS down")}
	cb := &Cache{Inner: bad}
	cb.Get("u")
	cb.Get("u")
	if bad.n != 2 {
		t.Fatal("a failed fetch was cached")
	}
}
