package tdxq

import (
	"encoding/json"
	"fmt"
	"strings"
	"sync"

	"github.com/google/go-tdx-guest/pcs"
	"github.com/google/go-tdx-guest/verify/trust"
)

// MinTCBEvaluation is the TCB floor: the oldest Intel TCB
// evaluation whose reference data a quote is judged by. No. 21 is Intel's
// TCB recovery of 10 Feb 2026 (IPU 2026.1).
//
// By default Intel PCS serves its "standard" TCB data, which on 3 Dec 2026
// is still no. 20 (Aug 2025), from before the 2026.1 fixes. When what PCS
// serves is older than the floor, Floor fetches the floor's own data with
// the PCS v4 parameter tcbEvaluationDataNumber, so a platform that lacks
// those fixes is OutOfDate and refused. go-tdx-guest checks the signature
// on whatever Floor returns; Floor checks its number, as Intel's appraisal
// policies do with their minimum evaluation number.
const MinTCBEvaluation = 21

// Evaluation is the Intel TCB evaluation numbers one verification used.
type Evaluation struct {
	TCBInfo    int `json:"tcb_info"`
	QEIdentity int `json:"qe_identity"`
}

// Floor is a collateral getter that gives go-tdx-guest no TDX TCB info and
// no QE identity older than Min. Every other request passes through.
type Floor struct {
	Inner trust.HTTPSGetter // nil: go-tdx-guest's default getter
	Min   int

	mu   sync.Mutex
	used Evaluation
}

// Used is the evaluation numbers handed out so far.
func (f *Floor) Used() Evaluation {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.used
}

func (f *Floor) inner() trust.HTTPSGetter {
	if f.Inner != nil {
		return f.Inner
	}
	return trust.DefaultHTTPSGetter()
}

// Get implements trust.HTTPSGetter.
func (f *Floor) Get(url string) (map[string][]string, []byte, error) {
	var field string
	switch {
	case strings.HasPrefix(url, pcs.TcbInfoURL("")):
		field = "tcbInfo"
	case url == pcs.QeIdentityURL():
		field = "enclaveIdentity"
	default:
		return f.inner().Get(url)
	}
	h, b, err := f.inner().Get(url)
	if err != nil {
		return nil, nil, err
	}
	n, err := evaluationNumber(b, field)
	if err != nil {
		return nil, nil, err
	}
	if n < f.Min {
		sep := "?"
		if strings.Contains(url, "?") {
			sep = "&"
		}
		if h, b, err = f.inner().Get(fmt.Sprintf("%s%stcbEvaluationDataNumber=%d", url, sep, f.Min)); err != nil {
			return nil, nil, err
		}
		if n, err = evaluationNumber(b, field); err != nil {
			return nil, nil, err
		}
		if n < f.Min {
			return nil, nil, fmt.Errorf("tdxq: Intel PCS answered with %s of TCB evaluation %d, below the floor %d", field, n, f.Min)
		}
	}
	f.mu.Lock()
	if field == "tcbInfo" {
		f.used.TCBInfo = n
	} else {
		f.used.QEIdentity = n
	}
	f.mu.Unlock()
	return h, b, nil
}

func evaluationNumber(body []byte, field string) (int, error) {
	var top map[string]json.RawMessage
	if err := json.Unmarshal(body, &top); err != nil {
		return 0, fmt.Errorf("tdxq: %s answer: %w", field, err)
	}
	var in struct {
		N *int `json:"tcbEvaluationDataNumber"`
	}
	if err := json.Unmarshal(top[field], &in); err != nil || in.N == nil {
		return 0, fmt.Errorf("tdxq: %s answer carries no tcbEvaluationDataNumber", field)
	}
	return *in.N, nil
}
