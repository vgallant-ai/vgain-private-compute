// Package appraise is the broker's issuance check on a replica's attest-v1
// evidence. All of it must pass before a certificate is ordered:
//
//  1. the answer is for our nonce and the TLS key we are connected to;
//  2. go-tdx-guest: the quote's Intel DCAP chain, TCB and QE identity, with
//     collateral straight from Intel PCS (kept up to 12 hours: PCS limits
//     anonymous use);
//  3. REPORTDATA carries the attest-v1 digest, the TD is not in debug mode,
//     and MRTD, MRCONFIGID and RTMR0-2 equal an accepted release;
//  4. the GPU evidence carries the digest as its nonce and NRAS affirms it
//     (package nras, NVIDIA's signer pinned);
//  5. Trustee (a second implementation, in its own enclave, attested before
//     each appraisal: TrusteeEnclave) affirms the same TDX and GPU evidence
//     under the same accepted release.
package appraise

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/google/go-tdx-guest/verify/trust"

	"github.com/vgallant-ai/vgain-private-compute/internal/evidence"
	"github.com/vgallant-ai/vgain-private-compute/internal/nras"
	"github.com/vgallant-ai/vgain-private-compute/internal/tdxq"
	"github.com/vgallant-ai/vgain-private-compute/internal/trustee"
)

// Checker holds what the broker trusts.
type Checker struct {
	Accepted []trustee.Accepted
	Getter   trust.HTTPSGetter // collateral transport (a Cache over Intel PCS)
	NRAS     *nras.Client
	Trustee  *trustee.Client // its PolicyID; its AS when TrusteeEnclave is nil (tests)
	// TrusteeEnclave, when set, is attested afresh for every appraisal and
	// answers over TLS pinned to its attested key (Trustee.AS is not used).
	TrusteeEnclave *TrusteeEnclave
	Now            func() time.Time
}

// Report is what one appraisal established (it goes into the signed
// records). Every *_sha256 names an evidence-store blob in Blobs.
type Report struct {
	SPKISHA256        string           `json:"spki_sha256"`
	Nonce             string           `json:"nonce"`
	Binding           string           `json:"binding"`
	Measurements      trustee.Accepted `json:"measurements"`
	AttestationSHA256 string           `json:"attestation_sha256"` // the whole answer: quote, event log, GPU evidence
	QuoteSHA256       string           `json:"quote_sha256"`
	IntelDCAP         string           `json:"intel_dcap"`
	GPUEvidenceSHA256 string           `json:"gpu_evidence_sha256,omitempty"`
	GPU               *nras.Result     `json:"nras,omitempty"`
	Trustee           TrusteeResult    `json:"trustee"`
	At                time.Time        `json:"at"`

	Blobs map[string][]byte `json:"-"` // SHA-256 hex → exact bytes
}

// TrusteeResult is Trustee's verdict: its signed EAR token (a blob), the
// submodule appraisals it carries, and the policies it ran (blobs).
type TrusteeResult struct {
	TokenSHA256 string                    `json:"token_sha256"`
	Submods     map[string]trustee.Submod `json:"submods"`
	Policies    map[string]string         `json:"policy_sha256"`     // policy id → SHA-256 of its text
	Enclave     *TrusteeAttestation       `json:"enclave,omitempty"` // the Trustee enclave that answered
}

func (r *Report) blob(b []byte) string {
	h := sha256sum(b)
	if r.Blobs == nil {
		r.Blobs = map[string][]byte{}
	}
	r.Blobs[h] = b
	return h
}

func (c *Checker) now() time.Time {
	if c.Now != nil {
		return c.Now()
	}
	return time.Now()
}

func entry(coll map[string]json.RawMessage, key, media string) ([]byte, error) {
	var cmw []string
	if err := json.Unmarshal(coll[key], &cmw); err != nil || len(cmw) != 2 {
		return nil, fmt.Errorf("no %s evidence", key)
	}
	if cmw[0] != media {
		return nil, fmt.Errorf("%s evidence has media type %q", key, cmw[0])
	}
	b, err := base64.RawURLEncoding.DecodeString(cmw[1])
	if err != nil {
		return nil, fmt.Errorf("%s evidence encoding: %w", key, err)
	}
	return b, nil
}

// Check appraises one GET /v1/attestation answer. spki is the SHA-256 of the
// key the TLS connection presented; nonce is ours.
func (c *Checker) Check(ctx context.Context, body []byte, spki [32]byte, nonce []byte, gpu bool) (*Report, error) {
	var r struct {
		Format     string                     `json:"format"`
		Nonce      string                     `json:"nonce"`
		SPKISHA256 string                     `json:"spki_sha256"`
		Binding    string                     `json:"binding"`
		Evidence   map[string]json.RawMessage `json:"evidence"`
	}
	if err := json.Unmarshal(body, &r); err != nil {
		return nil, fmt.Errorf("attestation answer: %w", err)
	}
	d := evidence.DigestFromKeyHash(spki, nonce)
	if r.Format != evidence.Label || r.Nonce != hex.EncodeToString(nonce) ||
		r.SPKISHA256 != hex.EncodeToString(spki[:]) || r.Binding != hex.EncodeToString(d[:]) {
		return nil, errors.New("the answer is not for this nonce and this TLS key")
	}
	var ct string
	if json.Unmarshal(r.Evidence["__cmwc_t"], &ct) != nil || ct != evidence.CollectionType {
		return nil, errors.New("the evidence is not an attest-v1 collection")
	}
	quote, err := entry(r.Evidence, "tdx", evidence.MediaTDXQuote)
	if err != nil {
		return nil, err
	}
	// The three checkers run independently, each to its own verdict, so a
	// disagreement (no certificate, and the operator is alerted) is told
	// apart from a refusal they all agree on.
	rep := &Report{SPKISHA256: r.SPKISHA256, Nonce: r.Nonce, Binding: r.Binding, QuoteSHA256: sha256sum(quote), At: c.now().UTC()}
	rep.AttestationSHA256 = rep.blob(body)
	v := Verdicts{}
	// 2–3. Intel DCAP chain (go-tdx-guest), binding, debug, release.
	got, ev, err := c.dcap(quote, d)
	v.set(CheckerIntelDCAP, err)
	if err == nil {
		rep.Measurements = got
		rep.IntelDCAP = fmt.Sprintf("verified: go-tdx-guest, Intel PCS collateral, TCB and QE identity of TCB evaluation %d (floor %d)",
			ev.TCBInfo, tdxq.MinTCBEvaluation)
	}
	// 4. GPU through NRAS.
	var gev []byte
	if gpu {
		gev, err = entry(r.Evidence, "gpu", evidence.MediaGPUEvidence)
		if err == nil {
			rep.GPUEvidenceSHA256 = sha256sum(gev)
			err = errors.New("no NRAS configured")
			if c.NRAS != nil {
				if rep.GPU, err = c.NRAS.Appraise(ctx, gev, hex.EncodeToString(d[:])); err == nil {
					rep.blob(rep.GPU.Answer)
				}
			}
		}
		v.set(CheckerNRAS, err)
	}
	// 5. Trustee, on the same bytes.
	v.set(CheckerTrustee, c.trustee(ctx, rep, r.Evidence, quote, gev, d, gpu))
	if !v.Pass() {
		return nil, &RefusedError{Verdicts: v}
	}
	return rep, nil
}

// The independent checkers.
const (
	CheckerIntelDCAP = "intel_dcap" // go-tdx-guest over Intel PCS, plus binding, debug and release
	CheckerNRAS      = "nras"       // NVIDIA's remote attestation service
	CheckerTrustee   = "trustee"    // CoCo Trustee: Intel DCAP and NVIDIA verifiers under our policies
)

// Verdicts is each checker's conclusion: "pass", or why it refused.
type Verdicts map[string]string

func (v Verdicts) set(name string, err error) {
	if err != nil {
		v[name] = err.Error()
	} else {
		v[name] = "pass"
	}
}

// Pass: every checker passed.
func (v Verdicts) Pass() bool {
	for _, r := range v {
		if r != "pass" {
			return false
		}
	}
	return true
}

// RefusedError is a refused appraisal with every checker's verdict.
type RefusedError struct{ Verdicts Verdicts }

// Disagree: at least one checker passed and at least one refused.
func (e *RefusedError) Disagree() bool {
	pass, fail := false, false
	for _, r := range e.Verdicts {
		if r == "pass" {
			pass = true
		} else {
			fail = true
		}
	}
	return pass && fail
}

func (e *RefusedError) Error() string {
	names := make([]string, 0, len(e.Verdicts))
	for n := range e.Verdicts {
		names = append(names, n)
	}
	sort.Strings(names)
	var b strings.Builder
	if e.Disagree() {
		b.WriteString("checkers disagree: ")
	} else {
		b.WriteString("all checkers refused: ")
	}
	for i, n := range names {
		if i > 0 {
			b.WriteString("; ")
		}
		b.WriteString(n + ": " + e.Verdicts[n])
	}
	return b.String()
}

// dcap is the broker's own checker: the Intel DCAP chain and collateral, the
// attest-v1 binding in REPORTDATA, no debug TD, an accepted release.
func (c *Checker) dcap(quote []byte, d [32]byte) (trustee.Accepted, tdxq.Evaluation, error) {
	q, err := tdxq.ParseQuote(quote)
	if err != nil {
		return trustee.Accepted{}, tdxq.Evaluation{}, err
	}
	ev, err := tdxq.VerifyChainEvaluation(q, c.Getter, c.now())
	if err != nil {
		return trustee.Accepted{}, tdxq.Evaluation{}, err
	}
	rd, err := evidence.QuoteReportData(quote)
	if err != nil {
		return trustee.Accepted{}, tdxq.Evaluation{}, err
	}
	if !bytes.Equal(rd, evidence.ReportData(d)) {
		return trustee.Accepted{}, tdxq.Evaluation{}, errors.New("REPORTDATA does not carry the attest-v1 digest")
	}
	attr := q.GetTdQuoteBody().GetTdAttributes()
	if len(attr) != 8 || attr[0]&1 != 0 {
		return trustee.Accepted{}, tdxq.Evaluation{}, errors.New("the TD is in debug mode")
	}
	m, err := evidence.QuoteMeasurements(quote)
	if err != nil {
		return trustee.Accepted{}, tdxq.Evaluation{}, err
	}
	got := trustee.FromMeasurements(m)
	if !slices.Contains(c.Accepted, got) {
		return trustee.Accepted{}, tdxq.Evaluation{}, fmt.Errorf("measurements are not an accepted release (MRCONFIGID %s…)", got.MRConfigID[:16])
	}
	return got, ev, nil
}

// trustee asks Trustee for its own verdict on the same evidence under the
// policies for the accepted releases.
func (c *Checker) trustee(ctx context.Context, rep *Report, coll map[string]json.RawMessage, quote, gev []byte, d [32]byte, gpu bool) error {
	var ccel string
	if raw, err := entry(coll, "cc-eventlog", evidence.MediaCCEventLog); err == nil {
		if json.Unmarshal(raw, &ccel) != nil {
			return errors.New("cc-eventlog evidence is not a JSON string")
		}
	}
	if c.Trustee == nil {
		return errors.New("no Trustee configured")
	}
	if gpu && gev == nil {
		return errors.New("no gpu evidence")
	}
	m, err := evidence.QuoteMeasurements(quote)
	if err != nil {
		return err
	}
	cpu, err := trustee.CPUPolicy(c.Accepted)
	if err != nil {
		return err
	}
	cl := c.Trustee
	if c.TrusteeEnclave != nil {
		as, done, err := c.TrusteeEnclave.open(ctx, rep)
		if err != nil {
			return fmt.Errorf("Trustee enclave: %w", err)
		}
		defer done()
		cl = &trustee.Client{AS: as, PolicyID: c.Trustee.PolicyID}
	}
	if err := cl.SetPolicies(ctx, c.Accepted); err != nil {
		return err
	}
	rep.Trustee.Policies = map[string]string{
		c.Trustee.PolicyID + "_cpu": rep.blob([]byte(cpu)),
		c.Trustee.PolicyID + "_gpu": rep.blob([]byte(trustee.GPUPolicy)),
	}
	mc, _ := hex.DecodeString(trustee.FromMeasurements(m).MRConfigID)
	v, err := cl.Evaluate(ctx, trustee.Input{Quote: quote, CCEL: ccel, GPU: gev, Digest: d, MRConfigID: mc})
	if err != nil {
		return err
	}
	if err := v.Check(gpu); err != nil {
		return fmt.Errorf("%w (claims %.3000s)", err, v.Claims)
	}
	rep.Trustee.Submods = v.Submods
	rep.Trustee.TokenSHA256 = rep.blob([]byte(v.Token))
	return nil
}

func sha256sum(b []byte) string {
	s := sha256.Sum256(b)
	return hex.EncodeToString(s[:])
}

// Cache keeps successful collateral responses for TTL (default 12 h).
type Cache struct {
	Inner trust.HTTPSGetter
	TTL   time.Duration

	mu sync.Mutex
	m  map[string]cached
}

type cached struct {
	hdr  map[string][]string
	body []byte
	at   time.Time
}

func (c *Cache) Get(url string) (map[string][]string, []byte, error) {
	ttl := c.TTL
	if ttl == 0 {
		ttl = 12 * time.Hour
	}
	c.mu.Lock()
	e, ok := c.m[url]
	c.mu.Unlock()
	if ok && time.Since(e.at) < ttl {
		return e.hdr, e.body, nil
	}
	inner := c.Inner
	if inner == nil {
		inner = trust.DefaultHTTPSGetter()
	}
	h, b, err := inner.Get(url)
	if err != nil {
		return nil, nil, err
	}
	c.mu.Lock()
	if c.m == nil {
		c.m = map[string]cached{}
	}
	c.m[url] = cached{h, b, time.Now()}
	c.mu.Unlock()
	return h, b, nil
}
