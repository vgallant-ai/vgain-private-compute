package appraise

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"net/http"
	"slices"
	"time"

	"github.com/google/go-tdx-guest/verify/trust"
	"google.golang.org/grpc"
	"google.golang.org/grpc/credentials"

	"github.com/vgallant-ai/vgain-private-compute/internal/evidence"
	"github.com/vgallant-ai/vgain-private-compute/internal/tdxq"
	"github.com/vgallant-ai/vgain-private-compute/internal/tlsid"
	"github.com/vgallant-ai/vgain-private-compute/internal/trustee"
	"github.com/vgallant-ai/vgain-private-compute/internal/trustee/aspb"
)

// TrusteeEnclave is Trustee in its own TDX enclave (cmd/vpc-trustee). Every
// appraisal attests it afresh before asking it anything: a new nonce to
// GET /v1/attestation, the quote bound to the TLS key that answered, checked
// as every quote here is (go-tdx-guest, Intel PCS, the TCB floor, no DEBUG),
// and its measurements equal to an accepted Trustee release. The gRPC
// connection that follows is pinned to that key, so the answer comes from the
// enclave just attested and the policies sent reach only it.
type TrusteeEnclave struct {
	GRPC     string             // host:port of the gRPC API
	HTTPS    string             // host:port of /v1/attestation
	Accepted []trustee.Accepted // Trustee releases the broker accepts
	Getter   trust.HTTPSGetter
}

// TrusteeAttestation is what one appraisal established about the Trustee
// enclave that answered it (it goes into the signed records).
type TrusteeAttestation struct {
	SPKISHA256        string           `json:"spki_sha256"`
	Nonce             string           `json:"nonce"`
	AttestationSHA256 string           `json:"attestation_sha256"` // its whole /v1/attestation answer
	QuoteSHA256       string           `json:"quote_sha256"`
	Measurements      trustee.Accepted `json:"measurements"`
	IntelDCAP         string           `json:"intel_dcap"`
}

// open attests the enclave, records the attestation in rep, and returns a
// client pinned to it.
func (t *TrusteeEnclave) open(ctx context.Context, rep *Report) (aspb.AttestationServiceClient, func(), error) {
	nonce := make([]byte, 32)
	if _, err := rand.Read(nonce); err != nil {
		return nil, nil, err
	}
	var got [32]byte
	hc := &http.Client{Timeout: 90 * time.Second, Transport: &http.Transport{TLSClientConfig: tlsid.PinnedClientConfig([32]byte{}, &got)}}
	defer hc.CloseIdleConnections()
	body, err := httpGet(ctx, hc, "https://"+t.HTTPS+"/v1/attestation?nonce="+hex.EncodeToString(nonce))
	if err != nil {
		return nil, nil, err
	}
	q, err := BoundQuote(body, got, nonce)
	if err != nil {
		return nil, nil, err
	}
	m, err := evidence.QuoteMeasurements(q)
	if err != nil {
		return nil, nil, err
	}
	acc := trustee.FromMeasurements(m)
	if !slices.Contains(t.Accepted, acc) {
		return nil, nil, fmt.Errorf("the Trustee enclave's measurements are not an accepted Trustee release (MRCONFIGID %s…)", acc.MRConfigID[:16])
	}
	pq, err := tdxq.ParseQuote(q)
	if err != nil {
		return nil, nil, err
	}
	if a := pq.GetTdQuoteBody().GetTdAttributes(); len(a) != 8 || a[0]&1 != 0 {
		return nil, nil, errors.New("the Trustee enclave is a debug TD")
	}
	ev, err := tdxq.VerifyChainEvaluation(pq, t.Getter, time.Now())
	if err != nil {
		return nil, nil, fmt.Errorf("Trustee enclave quote: %w", err)
	}
	conn, err := grpc.NewClient(t.GRPC, grpc.WithTransportCredentials(credentials.NewTLS(tlsid.PinnedClientConfig(got, nil))))
	if err != nil {
		return nil, nil, err
	}
	rep.Trustee.Enclave = &TrusteeAttestation{
		SPKISHA256:        hex.EncodeToString(got[:]),
		Nonce:             hex.EncodeToString(nonce),
		AttestationSHA256: rep.blob(body),
		QuoteSHA256:       sha256sum(q),
		Measurements:      acc,
		IntelDCAP: fmt.Sprintf("verified: go-tdx-guest, Intel PCS collateral, TCB and QE identity of TCB evaluation %d (floor %d)",
			ev.TCBInfo, tdxq.MinTCBEvaluation),
	}
	return aspb.NewAttestationServiceClient(conn), func() { _ = conn.Close() }, nil
}

func httpGet(ctx context.Context, hc *http.Client, u string) ([]byte, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, u, nil)
	if err != nil {
		return nil, err
	}
	resp, err := hc.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	body, err := io.ReadAll(io.LimitReader(resp.Body, 8<<20))
	if err != nil {
		return nil, err
	}
	if resp.StatusCode != 200 {
		return nil, fmt.Errorf("%s: HTTP %d", u, resp.StatusCode)
	}
	return body, nil
}
