// Package evidence produces the enclave's attest-v1 evidence.
//
// Binding (attest-v1). Anyone can recompute it with openssl and sha256sum:
//
//	input  = "attest-v1" || 0x00 || SHA-256(leaf certificate SubjectPublicKeyInfo, DER) || nonce (32 bytes)
//	digest = SHA-256(input)
//
// TDX: the CoCo Attestation Agent's REST API takes runtime_data as text and
// copies it raw into REPORTDATA, 64 bytes at most (gate G1, 2 Dec 2026: 65
// bytes or more fail). So runtime_data is the 64 lowercase hex characters of
// digest, and REPORTDATA holds those 64 ASCII bytes.
//
// GPU: the 32-byte NVIDIA attestation nonce is digest itself.
//
// Not SHA-512, which would fill the 64-byte REPORTDATA: the AA's raw-text
// behaviour makes the hex form of a SHA-256 the only value that both fits
// and is computable without our tool.
//
// Evidence goes out as a RATS Conceptual Message Wrapper (CMW) collection in
// JSON: each entry is [media type, base64url value].
package evidence

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os/exec"
	"time"
)

const (
	Label          = "attest-v1"
	CollectionType = "tag:vgallant.ai,2026:vgain-private-compute/attest-v1"

	MediaTDXQuote    = "application/vnd.vgain.tdx-quote"
	MediaCCEventLog  = "application/vnd.vgain.cc-eventlog+json"
	MediaGPUEvidence = "application/vnd.vgain.nvidia-gpu-evidence+json"
)

// Digest is the attest-v1 binding of a TLS key and a client nonce.
func Digest(spkiDER, nonce []byte) [32]byte {
	return DigestFromKeyHash(sha256.Sum256(spkiDER), nonce)
}

// DigestFromKeyHash is Digest for a caller that holds only the key's SHA-256
// (a TLS client that pinned the peer's SPKI hash).
func DigestFromKeyHash(k [32]byte, nonce []byte) [32]byte {
	in := make([]byte, 0, len(Label)+1+32+len(nonce))
	in = append(in, Label...)
	in = append(in, 0)
	in = append(in, k[:]...)
	in = append(in, nonce...)
	return sha256.Sum256(in)
}

// ReportData is the 64-byte TDX REPORTDATA that carries a digest.
func ReportData(d [32]byte) []byte { return []byte(hex.EncodeToString(d[:])) }

// Source collects evidence inside the enclave.
type Source struct {
	AAURL     string   // the Attestation Agent's REST API, "http://127.0.0.1:8006"
	GPUHelper []string // argv of the GPU evidence helper; the nonce hex is appended
	HC        *http.Client
}

// TDX asks the Attestation Agent for a quote over the digest and checks the
// quote really carries it.
func (s *Source) TDX(ctx context.Context, d [32]byte) (quote []byte, eventlog []byte, err error) {
	u := s.AAURL + "/aa/evidence?runtime_data=" + url.QueryEscape(hex.EncodeToString(d[:]))
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, u, nil)
	if err != nil {
		return nil, nil, err
	}
	resp, err := s.HC.Do(req)
	if err != nil {
		return nil, nil, fmt.Errorf("evidence: attestation agent: %w", err)
	}
	defer resp.Body.Close()
	body, err := io.ReadAll(io.LimitReader(resp.Body, 8<<20))
	if err != nil {
		return nil, nil, err
	}
	if resp.StatusCode != 200 {
		return nil, nil, fmt.Errorf("evidence: attestation agent status %d", resp.StatusCode)
	}
	var ev struct {
		Quote      string          `json:"quote"`
		CCEventLog json.RawMessage `json:"cc_eventlog"`
	}
	if err := json.Unmarshal(body, &ev); err != nil {
		return nil, nil, fmt.Errorf("evidence: attestation agent answer: %w", err)
	}
	q, err := base64.StdEncoding.DecodeString(ev.Quote)
	if err != nil {
		return nil, nil, fmt.Errorf("evidence: quote encoding: %w", err)
	}
	rd, err := QuoteReportData(q)
	if err != nil {
		return nil, nil, err
	}
	if !bytes.Equal(rd, ReportData(d)) {
		return nil, nil, errors.New("evidence: the quote does not carry the requested report data")
	}
	if len(ev.CCEventLog) > 0 && string(ev.CCEventLog) != "null" {
		eventlog = ev.CCEventLog
	}
	return q, eventlog, nil
}

// TDX quote v4 layout: 48-byte header, then the TD report body.
const (
	quoteHeader     = 48
	offTDAttributes = 120
	offXFAM         = 128
	offMRTD         = 136
	offMRConfigID   = 184
	offRTMR0        = 328
	offReportData   = 520
)

func QuoteReportData(q []byte) ([]byte, error) {
	if len(q) < quoteHeader+offReportData+64 {
		return nil, errors.New("evidence: quote too short")
	}
	return q[quoteHeader+offReportData : quoteHeader+offReportData+64], nil
}

// Measurements are the TD fields two replicas of one release share.
type Measurements struct {
	// TDAttributes (bit 0: DEBUG) and XFAM are set by whoever starts the TD
	// and are not part of MRTD or the RTMRs, so they are compared separately.
	TDAttributes []byte
	XFAM         []byte
	MRTD         []byte
	MRConfigID   []byte
	RTMR         [4][]byte
}

// Debug reports whether the TD runs in debug mode (TDATTRIBUTES bit 0), in
// which the host can read its memory.
func (m Measurements) Debug() bool { return len(m.TDAttributes) != 8 || m.TDAttributes[0]&1 != 0 }

func QuoteMeasurements(q []byte) (Measurements, error) {
	if len(q) < quoteHeader+offReportData+64 {
		return Measurements{}, errors.New("evidence: quote too short")
	}
	b := q[quoteHeader:]
	m := Measurements{TDAttributes: b[offTDAttributes : offTDAttributes+8], XFAM: b[offXFAM : offXFAM+8],
		MRTD: b[offMRTD : offMRTD+48], MRConfigID: b[offMRConfigID : offMRConfigID+48]}
	for i := range 4 {
		o := offRTMR0 + 48*i
		m.RTMR[i] = b[o : o+48]
	}
	return m, nil
}

// GPU runs the helper for NVIDIA evidence with the digest as the nonce. The
// helper prints the NRAS request body: {"nonce","evidence_list","arch"}.
func (s *Source) GPU(ctx context.Context, d [32]byte) ([]byte, error) {
	if len(s.GPUHelper) == 0 {
		return nil, errors.New("evidence: no GPU helper configured")
	}
	ctx, cancel := context.WithTimeout(ctx, 60*time.Second)
	defer cancel()
	argv := append(append([]string{}, s.GPUHelper[1:]...), hex.EncodeToString(d[:]))
	cmd := exec.CommandContext(ctx, s.GPUHelper[0], argv...)
	var out, errb bytes.Buffer
	cmd.Stdout, cmd.Stderr = &out, &errb
	if err := cmd.Run(); err != nil {
		msg := errb.String()
		if len(msg) > 300 {
			msg = msg[len(msg)-300:]
		}
		return nil, fmt.Errorf("evidence: GPU helper: %v: %s", err, msg)
	}
	var check struct {
		Nonce string            `json:"nonce"`
		List  []json.RawMessage `json:"evidence_list"`
	}
	if err := json.Unmarshal(out.Bytes(), &check); err != nil || len(check.List) == 0 {
		return nil, errors.New("evidence: GPU helper gave no evidence")
	}
	if check.Nonce != hex.EncodeToString(d[:]) {
		return nil, errors.New("evidence: GPU evidence carries another nonce")
	}
	return bytes.TrimSpace(out.Bytes()), nil
}

// Result is the GET /v1/attestation answer.
type Result struct {
	Format     string         `json:"format"`
	Nonce      string         `json:"nonce"`
	SPKISHA256 string         `json:"spki_sha256"`
	Binding    string         `json:"binding"`
	Evidence   map[string]any `json:"evidence"` // CMW collection
	Release    map[string]any `json:"release,omitempty"`
	At         time.Time      `json:"at"`
	Quote      []byte         `json:"-"` // the raw TDX quote, also in Evidence
}

func b64u(b []byte) string { return base64.RawURLEncoding.EncodeToString(b) }

// Collect gathers TDX evidence, and GPU evidence when gpu is set and a helper
// is configured, for one nonce.
func (s *Source) Collect(ctx context.Context, spkiDER, nonce []byte, release map[string]any, gpu bool) (*Result, error) {
	if len(nonce) != 32 {
		return nil, errors.New("evidence: the nonce must be 32 bytes")
	}
	d := Digest(spkiDER, nonce)
	q, el, err := s.TDX(ctx, d)
	if err != nil {
		return nil, err
	}
	k := sha256.Sum256(spkiDER)
	coll := map[string]any{
		"__cmwc_t": CollectionType,
		"tdx":      []string{MediaTDXQuote, b64u(q)},
	}
	if el != nil {
		coll["cc-eventlog"] = []string{MediaCCEventLog, b64u(el)}
	}
	if gpu && len(s.GPUHelper) > 0 {
		g, err := s.GPU(ctx, d)
		if err != nil {
			return nil, err
		}
		coll["gpu"] = []string{MediaGPUEvidence, b64u(g)}
	}
	return &Result{Format: Label, Nonce: hex.EncodeToString(nonce), SPKISHA256: hex.EncodeToString(k[:]),
		Binding: hex.EncodeToString(d[:]), Evidence: coll, Release: release, At: time.Now().UTC(), Quote: q}, nil
}
