// Package tdxq verifies Intel TDX quotes with Google's go-tdx-guest (Intel DCAP
// chain and collateral straight from Intel PCS). Used by an enclave to attest
// its peer before passing a request home.
package tdxq

import (
	"fmt"
	"time"

	"github.com/google/go-tdx-guest/abi"
	pb "github.com/google/go-tdx-guest/proto/tdx"
	"github.com/google/go-tdx-guest/verify"
	"github.com/google/go-tdx-guest/verify/trust"
)

// ParseQuote decodes raw DCAP bytes into a TDX v4 quote and runs the structural
// sanity checks from the DCAP spec (field sizes, version). It does NOT verify the
// signature chain — see VerifyChain.
func ParseQuote(raw []byte) (*pb.QuoteV4, error) {
	any, err := abi.QuoteToProto(raw)
	if err != nil {
		return nil, fmt.Errorf("attest: parse quote: %w", err)
	}
	q, ok := any.(*pb.QuoteV4)
	if !ok {
		return nil, fmt.Errorf("attest: not a TDX v4 quote (%T)", any)
	}
	if err := abi.CheckQuoteV4(q); err != nil {
		return nil, fmt.Errorf("attest: malformed TDX v4 quote: %w", err)
	}
	return q, nil
}

// VerifyChain runs Intel DCAP verification: the PCK ECDSA certificate chain to
// the Intel roots plus TCB/QE-identity collateral from Intel PCS, judged by
// TCB evaluation MinTCBEvaluation or newer (see Floor). getter, if non-nil,
// is the transport used to fetch collateral (e.g. the same-origin relay); nil
// uses go-tdx-guest's default direct getter. now, if non-zero, fixes the
// validity instant (else time.Now()).
func VerifyChain(q *pb.QuoteV4, getter trust.HTTPSGetter, now time.Time) error {
	_, err := VerifyChainEvaluation(q, getter, now)
	return err
}

// VerifyChainEvaluation is VerifyChain, and says which Intel TCB evaluation
// the quote passed under.
func VerifyChainEvaluation(q *pb.QuoteV4, getter trust.HTTPSGetter, now time.Time) (Evaluation, error) {
	f := &Floor{Inner: getter, Min: MinTCBEvaluation}
	opts := verify.DefaultOptions()
	opts.GetCollateral = true
	opts.CheckRevocations = true
	opts.Getter = f
	if !now.IsZero() {
		opts.Now = now
	}
	if err := verify.TdxQuote(q, opts); err != nil {
		return Evaluation{}, fmt.Errorf("attest: DCAP chain verify: %w", err)
	}
	return f.Used(), nil
}

// Measurements pulls the observed CPU-TEE measurements out of a parsed quote.
func Measurements(q *pb.QuoteV4) (mrtd []byte, rtmrs [4][]byte, reportData []byte) {
	body := q.GetTdQuoteBody()
	if body == nil {
		return nil, rtmrs, nil
	}
	mrtd = body.GetMrTd()
	reportData = body.GetReportData()
	src := body.GetRtmrs()
	for i := 0; i < 4 && i < len(src); i++ {
		rtmrs[i] = src[i]
	}
	return mrtd, rtmrs, reportData
}
