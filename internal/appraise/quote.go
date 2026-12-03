package appraise

import (
	"bytes"
	"encoding/base64"
	"encoding/json"
	"errors"
	"time"

	"github.com/google/go-tdx-guest/verify/trust"

	"github.com/vgallant-ai/vgain-private-compute/internal/evidence"
	"github.com/vgallant-ai/vgain-private-compute/internal/tdxq"
)

// BoundQuote takes the TDX quote out of an attest-v1 answer (an object with
// an "evidence" collection) and checks that its REPORTDATA carries the
// digest of the TLS key we saw and our nonce.
func BoundQuote(body []byte, spki [32]byte, nonce []byte) ([]byte, error) {
	var r struct {
		Evidence map[string]json.RawMessage `json:"evidence"`
	}
	if err := json.Unmarshal(body, &r); err != nil {
		return nil, err
	}
	var cmw []string
	if err := json.Unmarshal(r.Evidence["tdx"], &cmw); err != nil || len(cmw) != 2 || cmw[0] != evidence.MediaTDXQuote {
		return nil, errors.New("no TDX evidence")
	}
	q, err := base64.RawURLEncoding.DecodeString(cmw[1])
	if err != nil {
		return nil, err
	}
	rd, err := evidence.QuoteReportData(q)
	if err != nil {
		return nil, err
	}
	if !bytes.Equal(rd, evidence.ReportData(evidence.DigestFromKeyHash(spki, nonce))) {
		return nil, errors.New("quote is not bound to the TLS key and our nonce")
	}
	return q, nil
}

// VerifyQuote runs the Intel DCAP chain check (go-tdx-guest) and refuses a
// debug TD.
func VerifyQuote(q []byte, g trust.HTTPSGetter) error { return VerifyQuoteAt(q, g, time.Time{}) }

// VerifyQuoteAt is VerifyQuote with certificate validity judged at t (zero:
// now), for re-checking a logged record later.
func VerifyQuoteAt(q []byte, g trust.HTTPSGetter, t time.Time) error {
	pq, err := tdxq.ParseQuote(q)
	if err != nil {
		return err
	}
	if a := pq.GetTdQuoteBody().GetTdAttributes(); len(a) != 8 || a[0]&1 != 0 {
		return errors.New("debug TD")
	}
	return tdxq.VerifyChain(pq, g, t)
}
