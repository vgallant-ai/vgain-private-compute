package tdxq

import (
	"fmt"
	"strings"
	"testing"

	"github.com/google/go-tdx-guest/pcs"
)

// fakePCS answers like Intel PCS: standard data is evaluation std; with
// tcbEvaluationDataNumber=N it answers N (or lie, when set).
type fakePCS struct {
	std, lie int
	asked    []string
}

func (p *fakePCS) Get(url string) (map[string][]string, []byte, error) {
	p.asked = append(p.asked, url)
	n := p.std
	if i := strings.Index(url, "tcbEvaluationDataNumber="); i >= 0 {
		fmt.Sscanf(url[i+len("tcbEvaluationDataNumber="):], "%d", &n)
		if p.lie != 0 {
			n = p.lie
		}
	}
	field := "tcbInfo"
	switch {
	case strings.Contains(url, "/qe/identity"):
		field = "enclaveIdentity"
	case !strings.Contains(url, "/tcb?"):
		return map[string][]string{"x": {"crl"}}, []byte("crl bytes"), nil
	}
	return map[string][]string{"x": {field}}, []byte(fmt.Sprintf(`{"%s":{"id":"TD","tcbEvaluationDataNumber":%d},"signature":"00"}`, field, n)), nil
}

func TestFloor(t *testing.T) {
	tcb, qe := pcs.TcbInfoURL("90c06f000000"), pcs.QeIdentityURL()
	for _, c := range []struct {
		name          string
		std, lie, min int
		want          int    // evaluation handed out
		fetch         string // second request, if any
		err           string
	}{
		{name: "standard older than the floor: the floor's data", std: 20, min: 21, want: 21, fetch: "tcbEvaluationDataNumber=21"},
		{name: "standard at the floor", std: 21, min: 21, want: 21},
		{name: "standard newer than the floor: standard", std: 22, min: 21, want: 22},
		{name: "PCS answers older data than asked for", std: 20, lie: 20, min: 21, err: "below the floor 21"},
	} {
		t.Run(c.name, func(t *testing.T) {
			p := &fakePCS{std: c.std, lie: c.lie}
			f := &Floor{Inner: p, Min: c.min}
			for _, u := range []string{tcb, qe} {
				_, b, err := f.Get(u)
				if c.err != "" {
					if err == nil || !strings.Contains(err.Error(), c.err) {
						t.Fatalf("%s: err %v, want %q", u, err, c.err)
					}
					continue
				}
				if err != nil {
					t.Fatal(err)
				}
				if !strings.Contains(string(b), fmt.Sprintf(`"tcbEvaluationDataNumber":%d`, c.want)) {
					t.Fatalf("%s: got %s", u, b)
				}
			}
			if c.err != "" {
				return
			}
			if u := f.Used(); u.TCBInfo != c.want || u.QEIdentity != c.want {
				t.Fatalf("used %+v, want %d", u, c.want)
			}
			if c.fetch == "" && len(p.asked) != 2 || c.fetch != "" && (len(p.asked) != 4 || !strings.HasSuffix(p.asked[1], "&"+c.fetch) || !strings.HasSuffix(p.asked[3], "?"+c.fetch)) {
				t.Fatalf("asked %q", p.asked)
			}
		})
	}
	t.Run("other collateral passes through", func(t *testing.T) {
		p := &fakePCS{std: 20}
		f := &Floor{Inner: p, Min: 21}
		u := pcs.PckCrlURL("platform")
		if _, b, err := f.Get(u); err != nil || string(b) != "crl bytes" || len(p.asked) != 1 {
			t.Fatalf("%s %v %q", b, err, p.asked)
		}
	})
	t.Run("an answer without a number is refused", func(t *testing.T) {
		if _, err := evaluationNumber([]byte(`{"tcbInfo":{"id":"TD"}}`), "tcbInfo"); err == nil {
			t.Fatal("accepted")
		}
	})
}
