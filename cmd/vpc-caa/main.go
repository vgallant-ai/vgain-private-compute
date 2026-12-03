// vpc-caa turns the brokers' attested genesis statements into the CAA record
// set for the API name (RFC 8659, with the RFC 8657 accounturi and
// validationmethods parameters), and with -apply writes it to Cloudflare.
//
// A broker's ACME accounts are named in CAA only after this tool has checked,
// for every broker:
//
//   - the genesis statement's SHA-256 is the nonce of its attest-v1 evidence,
//     bound to the TLS key this connection saw, which the statement names;
//
//   - the TDX quote passes go-tdx-guest (Intel PCS collateral), is not a
//     debug TD, and its MRCONFIGID is the broker release's (-mrconfigid);
//
//   - all brokers run the same measurements and name the same domain;
//
//   - every account is at a CA this fleet uses (Let's Encrypt, Google).
//
//     vpc-caa -brokers <broker-ip>:8443,<broker-ip>:8443 -mrconfigid <hex>
//     print the verified statements and the CAA set
//     CF_API_TOKEN=… vpc-caa … -apply [-a 110.159.12.41]
//     write the CAA set (new records first, then remove the rest) and,
//     with -a, DNS-only A records for the API name and each slot name
package main

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"strings"
	"time"

	"github.com/vgallant-ai/vgain-private-compute/internal/appraise"
	"github.com/vgallant-ai/vgain-private-compute/internal/cfdns"
	"github.com/vgallant-ai/vgain-private-compute/internal/evidence"
	"github.com/vgallant-ai/vgain-private-compute/internal/issue"
	"github.com/vgallant-ai/vgain-private-compute/internal/tlsid"
	"github.com/vgallant-ai/vgain-private-compute/internal/trustee"
)

type statement struct {
	Format   string           `json:"format"`
	Broker   string           `json:"broker"`
	Release  string           `json:"release"`
	Domain   string           `json:"domain"`
	Accounts []*issue.Account `json:"accounts"`
	TLS      string           `json:"tls_spki_sha256"`
	Created  time.Time        `json:"created"`
}

// issuers maps an ACME directory host to the CA's CAA issuer domain.
var issuers = map[string]string{
	"acme-v02.api.letsencrypt.org":         "letsencrypt.org",
	"acme-staging-v02.api.letsencrypt.org": "letsencrypt.org",
	"dv.acme-v02.api.pki.goog":             "pki.goog",
	"dv.acme-v02.test-api.pki.goog":        "pki.goog",
}

func main() {
	brokers := flag.String("brokers", "", "broker host:port list, comma-separated")
	mrc := flag.String("mrconfigid", "", "the broker release's MRCONFIGID (hex)")
	name := flag.String("name", "api.private.vgallant.ai", "the API name")
	slotsF := flag.String("slots", "r00,r01", "slot labels (for -a)")
	zone := flag.String("zone", "vgallant.ai", "Cloudflare zone")
	iodef := flag.String("iodef", "mailto:security@vgallant.ai", "CAA iodef URL")
	apply := flag.Bool("apply", false, "write to Cloudflare (CF_API_TOKEN)")
	aAddr := flag.String("a", "", "with -apply: also set DNS-only A records to this address")
	flag.Parse()
	if err := run(*brokers, *mrc, *name, *slotsF, *zone, *iodef, *apply, *aAddr); err != nil {
		fmt.Fprintln(os.Stderr, "REFUSED:", err)
		os.Exit(1)
	}
}

func run(brokers, mrc, name, slotsF, zone, iodef string, apply bool, aAddr string) error {
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Minute)
	defer cancel()
	if brokers == "" || len(mrc) != 96 {
		return errors.New("-brokers and a 96-hex -mrconfigid are required")
	}
	getter := &appraise.Cache{}
	var first *trustee.Accepted
	var set []cfdns.CAA
	for _, addr := range strings.Split(brokers, ",") {
		st, m, err := verify(ctx, addr, getter)
		if err != nil {
			return fmt.Errorf("%s: %w", addr, err)
		}
		if m.MRConfigID != strings.ToLower(mrc) {
			return fmt.Errorf("%s: MRCONFIGID %s is not the broker release's", addr, m.MRConfigID)
		}
		if first == nil {
			first = &m
		} else if *first != m {
			return fmt.Errorf("%s: measurements differ from the first broker's", addr)
		}
		if st.Domain != name {
			return fmt.Errorf("%s: statement is for %q", addr, st.Domain)
		}
		fmt.Printf("broker %s (%s) release %s created %s: genesis verified\n", st.Broker, addr, st.Release, st.Created.Format(time.RFC3339))
		for _, a := range st.Accounts {
			u, err := url.Parse(a.Directory)
			if err != nil || u.Scheme != "https" || issuers[u.Host] == "" {
				return fmt.Errorf("%s: account at an unknown CA %q", addr, a.Directory)
			}
			au, err := url.Parse(a.URL)
			if err != nil || au.Scheme != "https" || au.Host != u.Host || strings.ContainsAny(a.URL, "; \"") {
				return fmt.Errorf("%s: account URI %q", addr, a.URL)
			}
			fmt.Printf("  account %s (thumbprint %s)\n", a.URL, a.Thumbprint)
			set = append(set, cfdns.CAA{Tag: "issue", Value: issuers[u.Host] + "; accounturi=" + a.URL + "; validationmethods=tls-alpn-01"})
		}
	}
	set = append(set, cfdns.CAA{Tag: "issuewild", Value: ";"}, cfdns.CAA{Tag: "iodef", Value: iodef})
	fmt.Printf("\nCAA set for %s:\n", name)
	for _, r := range set {
		fmt.Printf("  %s. CAA 0 %s %q\n", name, r.Tag, r.Value)
	}
	if !apply {
		return nil
	}
	cf, err := cfdns.FromEnv()
	if err != nil {
		return err
	}
	zid, err := cf.ZoneID(ctx, zone)
	if err != nil {
		return err
	}
	if err := cf.SetCAA(ctx, zid, name, set); err != nil {
		return err
	}
	if aAddr != "" {
		names := []string{name}
		for _, s := range strings.Split(slotsF, ",") {
			names = append(names, s+"."+name)
		}
		for _, n := range names {
			if err := cf.SetA(ctx, zid, n, aAddr); err != nil {
				return err
			}
		}
	}
	fmt.Println("APPLIED")
	return nil
}

// verify fetches one broker's genesis on a connection whose key it records
// and checks the statement is what its quote binds.
func verify(ctx context.Context, addr string, getter *appraise.Cache) (*statement, trustee.Accepted, error) {
	var got [32]byte
	hc := &http.Client{Timeout: 60 * time.Second, Transport: &http.Transport{TLSClientConfig: tlsid.PinnedClientConfig([32]byte{}, &got)}}
	defer hc.CloseIdleConnections()
	req, _ := http.NewRequestWithContext(ctx, http.MethodGet, "https://"+addr+"/v1/genesis", nil)
	resp, err := hc.Do(req)
	if err != nil {
		return nil, trustee.Accepted{}, err
	}
	body, err := io.ReadAll(io.LimitReader(resp.Body, 4<<20))
	resp.Body.Close()
	if err != nil || resp.StatusCode != 200 {
		return nil, trustee.Accepted{}, fmt.Errorf("genesis: HTTP %d %v", resp.StatusCode, err)
	}
	var g struct {
		Statement   json.RawMessage `json:"statement"`
		Attestation json.RawMessage `json:"attestation"`
	}
	if err := json.Unmarshal(body, &g); err != nil {
		return nil, trustee.Accepted{}, err
	}
	nonce := sha256.Sum256(g.Statement)
	var st statement
	if err := json.Unmarshal(g.Statement, &st); err != nil || st.Format != "vpc-broker-genesis-v1" {
		return nil, trustee.Accepted{}, errors.New("not a genesis statement")
	}
	if st.TLS != hex.EncodeToString(got[:]) {
		return nil, trustee.Accepted{}, errors.New("statement names another TLS key than this connection's")
	}
	var att struct {
		Format string `json:"format"`
		Nonce  string `json:"nonce"`
	}
	if err := json.Unmarshal(g.Attestation, &att); err != nil || att.Format != evidence.Label || att.Nonce != hex.EncodeToString(nonce[:]) {
		return nil, trustee.Accepted{}, errors.New("evidence nonce is not the statement's SHA-256")
	}
	q, err := appraise.BoundQuote(g.Attestation, got, nonce[:])
	if err != nil {
		return nil, trustee.Accepted{}, err
	}
	if err := appraise.VerifyQuote(q, getter); err != nil {
		return nil, trustee.Accepted{}, err
	}
	m, err := evidence.QuoteMeasurements(q)
	if err != nil {
		return nil, trustee.Accepted{}, err
	}
	return &st, trustee.FromMeasurements(m), nil
}
