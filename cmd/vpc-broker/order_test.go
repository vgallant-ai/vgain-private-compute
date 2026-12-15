package main

import (
	"fmt"
	"testing"

	"github.com/vgallant-ai/vgain-private-compute/internal/issue"
)

// The CA asked first follows VPC_ACME_ORDER; registration order (primary
// first) never changes, and with one account there is nothing to reorder.
func TestOrder(t *testing.T) {
	le := &issue.Account{Directory: "le"}
	gts := &issue.Account{Directory: "gts"}
	dirs := func(b *broker) (s []string) {
		for _, a := range b.order() {
			s = append(s, a.Directory)
		}
		return
	}
	for _, c := range []struct {
		first bool
		accts []*issue.Account
		want  string
	}{
		{false, []*issue.Account{le, gts}, "[le gts]"},
		{true, []*issue.Account{le, gts}, "[gts le]"},
		{true, []*issue.Account{le}, "[le]"},
	} {
		b := &broker{cfg: &config{FallbackFirst: c.first}, accounts: c.accts}
		if got := fmt.Sprint(dirs(b)); got != c.want {
			t.Errorf("first=%v: order %s, want %s", c.first, got, c.want)
		}
		if b.accounts[0] != le {
			t.Errorf("first=%v: registration order changed", c.first)
		}
	}
}

func TestLoadOrder(t *testing.T) {
	t.Setenv("VPC_POD_NAME", "vpc-broker-0")
	t.Setenv("VPC_ACCEPT", `[{"mr_config_id":"aa"}]`)
	t.Setenv("VPC_TRUSTEE_ACCEPT", `[{"mr_config_id":"bb"}]`)
	for v, want := range map[string]bool{"": false, "primary-first": false, "fallback-first": true} {
		t.Setenv("VPC_ACME_ORDER", v)
		c, err := load()
		if err != nil || c.FallbackFirst != want {
			t.Errorf("VPC_ACME_ORDER=%q: FallbackFirst %v err %v, want %v", v, c != nil && c.FallbackFirst, err, want)
		}
	}
	t.Setenv("VPC_ACME_ORDER", "google")
	if _, err := load(); err == nil {
		t.Error("unknown VPC_ACME_ORDER accepted")
	}
}
