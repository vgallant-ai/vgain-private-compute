package tdxq

import (
	"os"
	"strings"
	"testing"
	"time"

	"github.com/google/go-tdx-guest/verify"
)

// TestFloorLive checks a real quote ($VPC_TEST_QUOTE, raw DCAP bytes from
// this platform) against Intel PCS: it passes at the floor, and the next
// TCB evaluation decides by the platform's own TCB.
func TestFloorLive(t *testing.T) {
	path := os.Getenv("VPC_TEST_QUOTE")
	if path == "" {
		t.Skip("VPC_TEST_QUOTE not set")
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	q, err := ParseQuote(raw)
	if err != nil {
		t.Fatal(err)
	}
	ev, err := VerifyChainEvaluation(q, nil, time.Time{})
	if err != nil {
		t.Fatalf("at the floor: %v", err)
	}
	if ev.TCBInfo < MinTCBEvaluation || ev.QEIdentity < MinTCBEvaluation {
		t.Fatalf("used %+v, floor %d", ev, MinTCBEvaluation)
	}
	t.Logf("passes under TCB evaluation %+v (floor %d)", ev, MinTCBEvaluation)
	if want := os.Getenv("VPC_TEST_NEXT_FLOOR_FAILS"); want != "" {
		f := &Floor{Min: MinTCBEvaluation + 1}
		opts := verify.DefaultOptions()
		opts.GetCollateral, opts.CheckRevocations, opts.Getter = true, true, f
		err := verify.TdxQuote(q, opts)
		if err == nil || !strings.Contains(err.Error(), want) {
			t.Fatalf("floor %d: %v, want an error containing %q", f.Min, err, want)
		}
		t.Logf("floor %d refuses: %v", f.Min, err)
	}
}
