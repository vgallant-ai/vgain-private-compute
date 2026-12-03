// vpc-appraise runs the broker's issuance check from the host, against one
// replica, for operators and tests. It is the same code the broker runs
// inside its enclave (package appraise).
//
//	vpc-appraise -addr <slot-ip>:8443 -learn
//	    prints the replica's TD measurements as an accept-list entry
//	vpc-appraise -addr <slot-ip>:8443 -accept accept.json -trustee <as-ip>:50004
//	    full appraisal: go-tdx-guest, NRAS, Trustee (a plain pod, no TLS)
//	vpc-appraise -addr <slot-ip>:8443 -accept accept.json -trustee <trustee-ip>:50005 \
//	    -trustee-https <trustee-ip>:50006 -trustee-accept trustee-accept.json
//	    the same with Trustee in its enclave, attested first, as the broker does
//	vpc-appraise -addr <trustee-ip>:50006 -learn -gpu=false
//	    the Trustee enclave's measurements
package main

import (
	"context"
	"crypto/rand"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"net/http"
	"os"
	"time"

	"google.golang.org/grpc"
	"google.golang.org/grpc/credentials/insecure"

	"github.com/vgallant-ai/vgain-private-compute/internal/appraise"
	"github.com/vgallant-ai/vgain-private-compute/internal/evidence"
	"github.com/vgallant-ai/vgain-private-compute/internal/nras"
	"github.com/vgallant-ai/vgain-private-compute/internal/tdxq"
	"github.com/vgallant-ai/vgain-private-compute/internal/tlsid"
	"github.com/vgallant-ai/vgain-private-compute/internal/trustee"
	"github.com/vgallant-ai/vgain-private-compute/internal/trustee/aspb"
)

func main() {
	addr := flag.String("addr", "", "replica host:port")
	acceptF := flag.String("accept", "", "accept-list JSON file")
	tr := flag.String("trustee", "", "Trustee gRPC host:port")
	gpu := flag.Bool("gpu", true, "require GPU evidence")
	learn := flag.Bool("learn", false, "print the replica's measurements and stop")
	trHTTPS := flag.String("trustee-https", "", "Trustee enclave /v1/attestation host:port (with -trustee-accept)")
	trAccept := flag.String("trustee-accept", "", "accepted Trustee release measurements, JSON list")
	flag.Parse()
	if err := run(*addr, *acceptF, *tr, *trHTTPS, *trAccept, *gpu, *learn); err != nil {
		fmt.Fprintln(os.Stderr, "REFUSED:", err)
		os.Exit(1)
	}
}

func run(addr, acceptF, tr, trHTTPS, trAccept string, gpu, learn bool) error {
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Minute)
	defer cancel()
	var got [32]byte
	hc := &http.Client{Timeout: 3 * time.Minute, Transport: &http.Transport{TLSClientConfig: tlsid.PinnedClientConfig([32]byte{}, &got)}}
	nonce := make([]byte, 32)
	_, _ = rand.Read(nonce)
	q := ""
	if !gpu {
		q = "&gpu=0"
	}
	req, _ := http.NewRequestWithContext(ctx, http.MethodGet, "https://"+addr+"/v1/attestation?nonce="+hex.EncodeToString(nonce)+q, nil)
	resp, err := hc.Do(req)
	if err != nil {
		return err
	}
	body, _ := io.ReadAll(io.LimitReader(resp.Body, 8<<20))
	resp.Body.Close()
	if resp.StatusCode != 200 {
		return fmt.Errorf("HTTP %d: %s", resp.StatusCode, body)
	}
	if learn {
		var r struct {
			Evidence map[string]json.RawMessage `json:"evidence"`
		}
		var cmw []string
		if err := json.Unmarshal(body, &r); err != nil || json.Unmarshal(r.Evidence["tdx"], &cmw) != nil || len(cmw) != 2 {
			return fmt.Errorf("no quote")
		}
		qb, err := b64u(cmw[1])
		if err != nil {
			return err
		}
		pq, err := tdxq.ParseQuote(qb)
		if err != nil {
			return err
		}
		m, err := evidence.QuoteMeasurements(qb)
		if err != nil {
			return err
		}
		out, _ := json.MarshalIndent(map[string]any{"accept": trustee.FromMeasurements(m),
			"td_attributes": hex.EncodeToString(pq.GetTdQuoteBody().GetTdAttributes())}, "", " ")
		fmt.Println(string(out))
		return nil
	}
	var acc []trustee.Accepted
	ab, err := os.ReadFile(acceptF)
	if err != nil {
		return err
	}
	if err := json.Unmarshal(ab, &acc); err != nil {
		return err
	}
	conn, err := grpc.NewClient(tr, grpc.WithTransportCredentials(insecure.NewCredentials()))
	if err != nil {
		return err
	}
	defer conn.Close()
	pins, err := nras.Pinned()
	if err != nil {
		return err
	}
	getter := &appraise.Cache{}
	c := &appraise.Checker{Accepted: acc, Getter: getter,
		NRAS:    &nras.Client{Pins: pins},
		Trustee: &trustee.Client{AS: aspb.NewAttestationServiceClient(conn), PolicyID: "vpc"}}
	if trHTTPS != "" {
		var ta []trustee.Accepted
		tb, err := os.ReadFile(trAccept)
		if err != nil {
			return err
		}
		if err := json.Unmarshal(tb, &ta); err != nil || len(ta) == 0 {
			return fmt.Errorf("%s: want a JSON list of Trustee release measurements", trAccept)
		}
		c.TrusteeEnclave = &appraise.TrusteeEnclave{GRPC: tr, HTTPS: trHTTPS, Accepted: ta, Getter: getter}
	}
	rep, err := c.Check(ctx, body, got, nonce, gpu)
	if err != nil {
		return err
	}
	out, _ := json.MarshalIndent(rep, "", " ")
	fmt.Println(string(out))
	fmt.Println("ACCEPTED")
	return nil
}

func b64u(s string) ([]byte, error) { return base64.RawURLEncoding.DecodeString(s) }
