package main

import (
	"slices"
	"testing"
)

func TestClimb(t *testing.T) {
	got := climb("api.private.vgallant.ai", "vgallant.ai")
	if !slices.Equal(got, []string{"api.private.vgallant.ai", "private.vgallant.ai", "vgallant.ai"}) {
		t.Fatal(got)
	}
}

func TestCheckCAA(t *testing.T) {
	good := "https://acme-v02.api.letsencrypt.org/acme/acct/1"
	accounts := map[string]string{good: "vpc-broker-0"}
	ok := []string{
		`0 iodef "mailto:security@vgallant.ai"`,
		`0 issue "letsencrypt.org; accounturi=` + good + `; validationmethods=tls-alpn-01"`,
		`0 issuewild ";"`,
	}
	if bad := checkCAA(ok, accounts, true); len(bad) != 0 {
		t.Fatalf("good set flagged: %v", bad)
	}
	if bad := checkCAA([]string{`0 issue ";"`, `0 issuewild ";"`}, accounts, true); len(bad) != 0 {
		t.Fatalf("no-CA set flagged: %v", bad)
	}
	cases := map[string][]string{
		"caa-account:https://acme-v02.api.letsencrypt.org/acme/acct/2": {`0 issue "letsencrypt.org; accounturi=https://acme-v02.api.letsencrypt.org/acme/acct/2; validationmethods=tls-alpn-01"`, `0 issuewild ";"`},
		`caa-noaccount:0 issue "letsencrypt.org"`:                      {`0 issue "letsencrypt.org"`, `0 issuewild ";"`},
		"caa-issuewild": {ok[1]},
	}
	for want, recs := range cases {
		if bad := checkCAA(recs, accounts, true); bad[want] == "" {
			t.Errorf("%q not flagged: %v", want, bad)
		}
	}
	if bad := checkCAA([]string{`0 issue "letsencrypt.org; accounturi=` + good + `"`, `0 issuewild ";"`}, accounts, true); len(bad) != 1 {
		t.Errorf("issue without validationmethods: %v", bad)
	}
}
