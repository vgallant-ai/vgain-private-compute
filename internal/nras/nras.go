// Package nras appraises NVIDIA GPU evidence through NVIDIA's Remote
// Attestation Service (NRAS) and checks NVIDIA's answer itself.
//
// The trust anchor is a pin set of NVIDIA's GPU signing intermediates; the
// per-GPU claims are always appraised, not only when the overall result is
// false; secure boot and debug status are required.
//
// Trust anchor. Every NRAS signing key carries an x5c chain of two
// certificates: the leaf "NVIDIA Attestation Service GPU GH100" and one of
// the intermediates "NVIDIA Attestation Service GPU Intermediate 004/005",
// both issued by "NVIDIA Attestation Service CA 001". NVIDIA does not publish
// that root (no AIA caIssuers; not in its docs), so the intermediates in
// certs/ are pinned (RFC 7469 style pin set of current and next key). The
// JWKS itself is fetched over ordinary HTTPS and is trusted for nothing: a key
// counts only when its chain ends in a pinned certificate. When NVIDIA rotates
// to an intermediate not pinned here, appraisal fails closed until a release
// adds it.
package nras

import (
	"bytes"
	"context"
	"crypto"
	"crypto/sha256"
	"crypto/x509"
	"embed"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"slices"
	"strings"
	"time"

	"github.com/go-jose/go-jose/v4"
)

// NRAS endpoints (docs.nvidia.com/attestation).
var (
	GPUURLs = []string{"https://nras.attestation.nvidia.com/v4/attest/gpu", "https://nras.attestation.nvidia.com/v3/attest/gpu"}
	JWKSURL = "https://nras.attestation.nvidia.com/.well-known/jwks.json"
)

//go:embed certs/*.der
var certFS embed.FS

// Pinned returns the embedded NVIDIA signing intermediates.
func Pinned() ([]*x509.Certificate, error) {
	ents, err := certFS.ReadDir("certs")
	if err != nil {
		return nil, err
	}
	var out []*x509.Certificate
	for _, e := range ents {
		b, err := certFS.ReadFile("certs/" + e.Name())
		if err != nil {
			return nil, err
		}
		c, err := x509.ParseCertificate(b)
		if err != nil {
			return nil, fmt.Errorf("nras: %s: %w", e.Name(), err)
		}
		out = append(out, c)
	}
	if len(out) == 0 {
		return nil, errors.New("nras: no pinned certificate")
	}
	return out, nil
}

// mustAffirm are the per-GPU claims that must be true.
var mustAffirm = []string{
	"x-nvidia-gpu-driver-rim-schema-validated",
	"x-nvidia-gpu-driver-rim-version-match",
	"x-nvidia-gpu-driver-rim-signature-verified",
	"x-nvidia-gpu-driver-rim-measurements-available",
	"x-nvidia-gpu-driver-rim-fetched",
	"x-nvidia-gpu-vbios-rim-schema-validated",
	"x-nvidia-gpu-vbios-rim-version-match",
	"x-nvidia-gpu-vbios-rim-signature-verified",
	"x-nvidia-gpu-vbios-rim-measurements-available",
	"x-nvidia-gpu-vbios-rim-fetched",
	"x-nvidia-gpu-vbios-index-no-conflict",
	"x-nvidia-gpu-attestation-report-nonce-match",
	"x-nvidia-gpu-attestation-report-parsed",
	"x-nvidia-gpu-attestation-report-signature-verified",
	"x-nvidia-gpu-attestation-report-cert-chain-fwid-match",
	"x-nvidia-gpu-arch-check",
}

var mustValidChains = []string{
	"x-nvidia-gpu-driver-rim-cert-chain",
	"x-nvidia-gpu-vbios-rim-cert-chain",
	"x-nvidia-gpu-attestation-report-cert-chain",
}

// Client appraises GPU evidence.
type Client struct {
	HC       *http.Client
	GPUURLs  []string // default GPUURLs
	JWKSURL  string   // default JWKSURL
	Pins     []*x509.Certificate
	Drivers  []string // accepted driver versions; empty = any
	Now      func() time.Time
	MaxBytes int64
}

// Result is what one appraisal established.
type Result struct {
	GPUs    int      `json:"gpus"`
	Drivers []string `json:"drivers"`
	VBIOS   []string `json:"vbios"`
	Signer  string   `json:"signer"`
	Overall string   `json:"overall_token_sha256"`
	// Answer is NVIDIA's answer, exact bytes (an evidence-store blob).
	Answer       []byte `json:"-"`
	AnswerSHA256 string `json:"answer_sha256"`
}

func (n *Client) now() time.Time {
	if n.Now != nil {
		return n.Now()
	}
	return time.Now()
}

// Appraise posts the exact evidence bytes (the NRAS request body
// {"nonce","evidence_list","arch"}) and checks the answer: every token signed
// by a key chained to a pinned intermediate, the overall token's detached
// submodule digests bind the per-GPU tokens, every nonce is nonceHex, the
// overall result affirms, and every GPU passes the per-claim appraisal.
func (n *Client) Appraise(ctx context.Context, payload []byte, nonceHex string) (*Result, error) {
	if len(n.Pins) == 0 {
		return nil, errors.New("nras: no pinned NVIDIA certificate")
	}
	var check struct {
		Nonce string `json:"nonce"`
	}
	if json.Unmarshal(payload, &check) != nil || !strings.EqualFold(check.Nonce, nonceHex) {
		return nil, errors.New("nras: the evidence does not carry the expected nonce")
	}
	urls := n.GPUURLs
	if len(urls) == 0 {
		urls = GPUURLs
	}
	var body []byte
	var last error
	for _, u := range urls {
		body, last = n.post(ctx, u, payload)
		if last == nil {
			break
		}
	}
	if last != nil {
		return nil, fmt.Errorf("NVIDIA attestation service: %w", last)
	}
	var tokens []string
	var anyJSON any
	if json.Unmarshal(body, &anyJSON) == nil {
		tokens = collectJWTs(anyJSON)
	} else {
		tokens = []string{strings.Trim(strings.TrimSpace(string(body)), `"`)}
	}
	if len(tokens) == 0 {
		return nil, errors.New("NVIDIA attestation service returned no token")
	}
	ju := n.JWKSURL
	if ju == "" {
		ju = JWKSURL
	}
	jb, err := n.get(ctx, ju)
	if err != nil {
		return nil, fmt.Errorf("NVIDIA signing keys: %w", err)
	}
	var jwks jose.JSONWebKeySet
	if err := json.Unmarshal(jb, &jwks); err != nil {
		return nil, fmt.Errorf("NVIDIA signing keys: %w", err)
	}
	type tok struct {
		raw    string
		claims map[string]any
	}
	var overall *tok
	var details []tok
	signer := ""
	for _, t := range tokens {
		c, by, err := n.verifyJWT(t, &jwks)
		if err != nil {
			return nil, err
		}
		signer = by
		if _, ok := c["x-nvidia-overall-att-result"]; ok {
			if overall != nil {
				return nil, errors.New("NVIDIA answer has two overall tokens")
			}
			overall = &tok{t, c}
		} else {
			details = append(details, tok{t, c})
		}
	}
	if overall == nil {
		return nil, errors.New("NVIDIA answer has no overall result token")
	}
	if len(details) == 0 {
		return nil, errors.New("NVIDIA answer has no per-GPU token")
	}
	byDigest := map[string]map[string]any{}
	for _, d := range details {
		s := sha256.Sum256([]byte(d.raw))
		byDigest[hex.EncodeToString(s[:])] = d.claims
	}
	subs, _ := overall.claims["submods"].(map[string]any)
	if len(subs) != len(details) {
		return nil, fmt.Errorf("NVIDIA overall token lists %d GPUs for %d GPU tokens", len(subs), len(details))
	}
	for name, sub := range subs {
		alg, dg, ok := detachedDigest(sub)
		if !ok || strings.ReplaceAll(strings.ToUpper(alg), "-", "") != "SHA256" || byDigest[strings.ToLower(dg)] == nil {
			return nil, fmt.Errorf("NVIDIA overall token does not bind a verified token for %s", name)
		}
	}
	if !strings.EqualFold(str(overall.claims["eat_nonce"]), nonceHex) {
		return nil, errors.New("NVIDIA overall token nonce does not match")
	}
	if overall.claims["x-nvidia-overall-att-result"] != true {
		return nil, errors.New("NVIDIA overall result is not affirming")
	}
	as := sha256.Sum256(body)
	res := &Result{GPUs: len(details), Signer: signer, Answer: body, AnswerSHA256: hex.EncodeToString(as[:])}
	ov := sha256.Sum256([]byte(overall.raw))
	res.Overall = hex.EncodeToString(ov[:])
	for _, d := range details {
		if !strings.EqualFold(str(d.claims["eat_nonce"]), nonceHex) {
			return nil, errors.New("NVIDIA GPU token nonce does not match")
		}
		dv := str(d.claims["x-nvidia-gpu-driver-version"])
		if len(n.Drivers) > 0 && !slices.Contains(n.Drivers, dv) {
			return nil, fmt.Errorf("GPU driver %q is not an accepted version", dv)
		}
		if err := appraiseDetail(d.claims); err != nil {
			return nil, err
		}
		res.Drivers = append(res.Drivers, dv)
		res.VBIOS = append(res.VBIOS, str(d.claims["x-nvidia-gpu-vbios-version"]))
	}
	return res, nil
}

func appraiseDetail(c map[string]any) error {
	for _, k := range mustAffirm {
		if c[k] != true {
			return fmt.Errorf("GPU claim %s is not affirming", k)
		}
	}
	for _, ch := range mustValidChains {
		m, _ := c[ch].(map[string]any)
		if str(m["x-nvidia-cert-status"]) != "valid" {
			return fmt.Errorf("GPU certificate chain %s is not valid", ch)
		}
		if o := str(m["x-nvidia-cert-ocsp-status"]); o != "good" {
			return fmt.Errorf("GPU certificate chain %s OCSP status is %q", ch, o)
		}
	}
	// measres is NVIDIA's runtime-vs-golden comparison, a string: require
	// "success" explicitly.
	if m := str(c["measres"]); m != "success" {
		return fmt.Errorf("GPU measurements do not match NVIDIA's reference values (measres=%q)", m)
	}
	if c["secboot"] != true {
		return errors.New("GPU secure boot is not on")
	}
	if d := str(c["dbgstat"]); d != "disabled" {
		return fmt.Errorf("GPU debug status is %q", d)
	}
	info := map[string]bool{"x-nvidia-attestation-warning": true, "x-nvidia-error-details": true}
	for k, v := range c {
		if (v == false || v == nil) && !info[k] {
			return fmt.Errorf("GPU claim %s failed", k)
		}
	}
	return nil
}

// verifyJWT checks one compact JWS against the JWKS key named by its kid,
// after proving that key chains to a pinned certificate.
func (n *Client) verifyJWT(t string, jwks *jose.JSONWebKeySet) (map[string]any, string, error) {
	jws, err := jose.ParseSigned(t, []jose.SignatureAlgorithm{jose.ES384, jose.ES256, jose.ES512})
	if err != nil {
		return nil, "", fmt.Errorf("NVIDIA token: %w", err)
	}
	if len(jws.Signatures) != 1 {
		return nil, "", errors.New("NVIDIA token: expected one signature")
	}
	kid := jws.Signatures[0].Header.KeyID
	keys := jwks.Key(kid)
	if len(keys) != 1 {
		return nil, "", fmt.Errorf("NVIDIA token: no single signing key %q", kid)
	}
	k := keys[0]
	by, err := chainsToPinned(k, n.Pins, n.now())
	if err != nil {
		return nil, "", err
	}
	payload, err := jws.Verify(k.Key)
	if err != nil {
		return nil, "", fmt.Errorf("NVIDIA token signature: %w", err)
	}
	var c map[string]any
	if err := json.Unmarshal(payload, &c); err != nil {
		return nil, "", fmt.Errorf("NVIDIA token claims: %w", err)
	}
	exp, ok := c["exp"].(float64)
	if !ok || n.now().Unix() > int64(exp) {
		return nil, "", errors.New("NVIDIA token expired or has no expiry")
	}
	return c, by, nil
}

// chainsToPinned: the key's x5c is [leaf, intermediate], the intermediate is
// byte-for-byte a pinned certificate, the leaf is signed by it, both are
// valid now, and the leaf key is the JWKS key.
func chainsToPinned(k jose.JSONWebKey, pins []*x509.Certificate, now time.Time) (string, error) {
	if len(k.Certificates) != 2 {
		return "", errors.New("NVIDIA signing key has no two-certificate chain")
	}
	leaf, top := k.Certificates[0], k.Certificates[1]
	var pin *x509.Certificate
	for _, p := range pins {
		if bytes.Equal(top.Raw, p.Raw) {
			pin = p
		}
	}
	if pin == nil {
		return "", fmt.Errorf("NVIDIA signing key chains to %q, which is not pinned", top.Subject.CommonName)
	}
	if err := leaf.CheckSignatureFrom(pin); err != nil {
		return "", fmt.Errorf("NVIDIA signing certificate not signed by the pinned intermediate: %w", err)
	}
	for _, c := range []*x509.Certificate{leaf, pin} {
		if now.Before(c.NotBefore) || now.After(c.NotAfter) {
			return "", fmt.Errorf("NVIDIA certificate %q is outside its validity period", c.Subject.CommonName)
		}
	}
	type eq interface{ Equal(crypto.PublicKey) bool }
	if p, ok := leaf.PublicKey.(eq); !ok || !p.Equal(k.Key) {
		return "", errors.New("NVIDIA signing key is not the certificate's key")
	}
	return pin.Subject.CommonName, nil
}

func detachedDigest(sub any) (alg, digest string, ok bool) {
	a, _ := sub.([]any)
	if len(a) < 2 {
		return "", "", false
	}
	d, _ := a[1].([]any)
	if len(d) < 2 {
		return "", "", false
	}
	alg, ok1 := d[0].(string)
	digest, ok2 := d[1].(string)
	return alg, digest, ok1 && ok2
}

func collectJWTs(v any) []string {
	var out []string
	switch x := v.(type) {
	case string:
		if strings.Count(x, ".") == 2 && !strings.ContainsAny(x, " \n") {
			out = append(out, x)
		}
	case []any:
		for _, e := range x {
			out = append(out, collectJWTs(e)...)
		}
	case map[string]any:
		for _, e := range x {
			out = append(out, collectJWTs(e)...)
		}
	}
	return out
}

func str(v any) string { s, _ := v.(string); return s }

func (n *Client) post(ctx context.Context, u string, body []byte) ([]byte, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, u, bytes.NewReader(body))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", "application/json")
	return n.do(req)
}

func (n *Client) get(ctx context.Context, u string) ([]byte, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, u, nil)
	if err != nil {
		return nil, err
	}
	return n.do(req)
}

func (n *Client) do(req *http.Request) ([]byte, error) {
	hc := n.HC
	if hc == nil {
		hc = &http.Client{Timeout: 60 * time.Second}
	}
	resp, err := hc.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	max := n.MaxBytes
	if max == 0 {
		max = 4 << 20
	}
	b, err := io.ReadAll(io.LimitReader(resp.Body, max))
	if err != nil {
		return nil, err
	}
	if resp.StatusCode/100 != 2 {
		return nil, fmt.Errorf("%s: HTTP %d", req.URL.Host, resp.StatusCode)
	}
	return b, nil
}
