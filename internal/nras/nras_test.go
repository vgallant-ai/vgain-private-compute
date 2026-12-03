package nras

import (
	"context"
	"crypto/ecdsa"
	"crypto/elliptic"
	"crypto/rand"
	"crypto/sha256"
	"crypto/x509"
	"crypto/x509/pkix"
	"encoding/hex"
	"encoding/json"
	"math/big"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/go-jose/go-jose/v4"
)

func cert(t *testing.T, cn string, pub, signKey any, parent *x509.Certificate, ca bool) *x509.Certificate {
	t.Helper()
	sn, _ := rand.Int(rand.Reader, big.NewInt(1<<62))
	tpl := &x509.Certificate{SerialNumber: sn, Subject: pkix.Name{CommonName: cn},
		NotBefore: time.Now().Add(-time.Hour), NotAfter: time.Now().Add(time.Hour),
		IsCA: ca, BasicConstraintsValid: true, KeyUsage: x509.KeyUsageDigitalSignature | x509.KeyUsageCertSign}
	if parent == nil {
		parent = tpl
	}
	der, err := x509.CreateCertificate(rand.Reader, tpl, parent, pub, signKey)
	if err != nil {
		t.Fatal(err)
	}
	c, err := x509.ParseCertificate(der)
	if err != nil {
		t.Fatal(err)
	}
	return c
}

// scenario is a fake NRAS: one GPU, tokens signed by a leaf under a
// self-signed "intermediate" that the client pins.
type scenario struct {
	nonce          string
	payloadNonce   string
	overall        map[string]any
	detail         map[string]any
	chain          []*x509.Certificate
	pins           []*x509.Certificate
	drivers        []string
	breakSubmodSum bool
	leafKey        *ecdsa.PrivateKey
}

func newScenario(t *testing.T) *scenario {
	ik, _ := ecdsa.GenerateKey(elliptic.P384(), rand.Reader)
	lk, _ := ecdsa.GenerateKey(elliptic.P384(), rand.Reader)
	inter := cert(t, "Test GPU Intermediate", &ik.PublicKey, ik, nil, true)
	leaf := cert(t, "Test GPU Signer", &lk.PublicKey, ik, inter, false)
	nonce := strings.Repeat("ab", 32)
	exp := float64(time.Now().Add(time.Hour).Unix())
	d := map[string]any{"eat_nonce": nonce, "exp": exp, "measres": "success", "secboot": true,
		"dbgstat": "disabled", "x-nvidia-gpu-driver-version": "615.71.09", "x-nvidia-gpu-vbios-version": "98.02.AF.00.01",
		"x-nvidia-attestation-warning": nil}
	for _, k := range mustAffirm {
		d[k] = true
	}
	for _, ch := range mustValidChains {
		d[ch] = map[string]any{"x-nvidia-cert-status": "valid", "x-nvidia-cert-ocsp-status": "good"}
	}
	o := map[string]any{"eat_nonce": nonce, "exp": exp, "x-nvidia-overall-att-result": true}
	return &scenario{nonce: nonce, payloadNonce: nonce, overall: o, detail: d,
		chain: []*x509.Certificate{leaf, inter}, pins: []*x509.Certificate{inter}, leafKey: lk}
}

func (s *scenario) sign(t *testing.T, claims map[string]any) string {
	sg, err := jose.NewSigner(jose.SigningKey{Algorithm: jose.ES384, Key: s.leafKey},
		(&jose.SignerOptions{}).WithHeader("kid", "k1"))
	if err != nil {
		t.Fatal(err)
	}
	b, _ := json.Marshal(claims)
	o, err := sg.Sign(b)
	if err != nil {
		t.Fatal(err)
	}
	c, _ := o.CompactSerialize()
	return c
}

func (s *scenario) run(t *testing.T) (*Result, error) {
	jwks, err := json.Marshal(jose.JSONWebKeySet{Keys: []jose.JSONWebKey{{Key: &s.leafKey.PublicKey,
		KeyID: "k1", Algorithm: "ES384", Use: "sig", Certificates: s.chain}}})
	if err != nil {
		t.Fatal(err)
	}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			w.Write(jwks)
			return
		}
		dt := s.sign(t, s.detail)
		sum := sha256.Sum256([]byte(dt))
		if s.breakSubmodSum {
			sum[0] ^= 1
		}
		s.overall["submods"] = map[string]any{"GPU-0": []any{"DIGEST", []any{"SHA256", hex.EncodeToString(sum[:])}}}
		json.NewEncoder(w).Encode([]any{[]any{"JWT", s.sign(t, s.overall)}, map[string]any{"GPU-0": dt}})
	}))
	defer srv.Close()
	c := &Client{HC: srv.Client(), GPUURLs: []string{srv.URL + "/gpu"}, JWKSURL: srv.URL + "/jwks",
		Pins: s.pins, Drivers: s.drivers}
	payload, _ := json.Marshal(map[string]any{"nonce": s.payloadNonce, "evidence_list": []any{}, "arch": "BLACKWELL"})
	return c.Appraise(context.Background(), payload, s.nonce)
}

func TestAppraiseAccepts(t *testing.T) {
	s := newScenario(t)
	res, err := s.run(t)
	if err != nil {
		t.Fatal(err)
	}
	as := sha256.Sum256(res.Answer)
	if res.GPUs != 1 || res.Signer != "Test GPU Intermediate" || res.Drivers[0] != "615.71.09" ||
		len(res.Answer) == 0 || res.AnswerSHA256 != hex.EncodeToString(as[:]) {
		t.Fatalf("result %+v", res)
	}
}

func TestAppraiseRefuses(t *testing.T) {
	other := func(t *testing.T) *x509.Certificate {
		k, _ := ecdsa.GenerateKey(elliptic.P384(), rand.Reader)
		return cert(t, "Test GPU Intermediate", &k.PublicKey, k, nil, true)
	}
	cases := []struct {
		name string
		mut  func(t *testing.T, s *scenario)
		want string
	}{
		{"evidence for another nonce", func(t *testing.T, s *scenario) { s.payloadNonce = strings.Repeat("cd", 32) }, "expected nonce"},
		{"signer not pinned", func(t *testing.T, s *scenario) { s.pins = []*x509.Certificate{other(t)} }, "not pinned"},
		{"pinned look-alike did not sign the leaf", func(t *testing.T, s *scenario) {
			o := other(t)
			s.chain[1], s.pins = o, []*x509.Certificate{o}
		}, "not signed by the pinned"},
		{"three-certificate chain", func(t *testing.T, s *scenario) { s.chain = append(s.chain, s.chain[1]) }, "two-certificate chain"},
		{"overall result false", func(t *testing.T, s *scenario) { s.overall["x-nvidia-overall-att-result"] = false }, "not affirming"},
		{"overall token for another nonce", func(t *testing.T, s *scenario) { s.overall["eat_nonce"] = strings.Repeat("00", 32) }, "overall token nonce"},
		{"GPU token for another nonce", func(t *testing.T, s *scenario) { s.detail["eat_nonce"] = strings.Repeat("00", 32) }, "GPU token nonce"},
		{"overall does not bind the GPU token", func(t *testing.T, s *scenario) { s.breakSubmodSum = true }, "does not bind"},
		{"GPU debug on", func(t *testing.T, s *scenario) { s.detail["dbgstat"] = "enabled" }, "debug status"},
		{"secure boot off", func(t *testing.T, s *scenario) { s.detail["secboot"] = false }, "secure boot"},
		{"OCSP revoked", func(t *testing.T, s *scenario) {
			s.detail["x-nvidia-gpu-attestation-report-cert-chain"] = map[string]any{"x-nvidia-cert-status": "valid", "x-nvidia-cert-ocsp-status": "revoked"}
		}, "OCSP"},
		{"measurements mismatch", func(t *testing.T, s *scenario) { s.detail["measres"] = "fail" }, "reference values"},
		{"RIM signature not verified", func(t *testing.T, s *scenario) { s.detail["x-nvidia-gpu-driver-rim-signature-verified"] = false }, "not affirming"},
		{"any other claim false", func(t *testing.T, s *scenario) { s.detail["x-nvidia-something-new"] = false }, "failed"},
		{"expired token", func(t *testing.T, s *scenario) { s.detail["exp"] = float64(time.Now().Add(-time.Minute).Unix()) }, "expired"},
		{"driver not accepted", func(t *testing.T, s *scenario) { s.drivers = []string{"580.00.00"} }, "not an accepted version"},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			s := newScenario(t)
			c.mut(t, s)
			_, err := s.run(t)
			if err == nil || !strings.Contains(err.Error(), c.want) {
				t.Fatalf("err = %v, want %q", err, c.want)
			}
		})
	}
}

func TestPinnedIntermediates(t *testing.T) {
	ps, err := Pinned()
	if err != nil || len(ps) != 2 {
		t.Fatalf("pins %d %v", len(ps), err)
	}
	for _, p := range ps {
		if !strings.HasPrefix(p.Subject.CommonName, "NVIDIA Attestation Service GPU Intermediate") {
			t.Fatalf("pin %q", p.Subject.CommonName)
		}
	}
}
