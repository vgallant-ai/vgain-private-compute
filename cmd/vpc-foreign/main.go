// vpc-foreign shows that no ACME account other than the brokers' can get a
// certificate for the API name.
//
//  1. At the CA: a fresh account, made here outside any enclave, proves
//     control of the name with dns-01 (a Cloudflare TXT record). The CA must
//     refuse to issue because the name's CAA set (RFC 8659) names only the
//     brokers' accounts and only tls-alpn-01 (RFC 8657).
//
//  2. At the brokers: a key authorisation of that foreign account is planted
//     in Valkey (as a compromised Valkey could). Each broker must refuse the
//     acme-tls/1 handshake for it, and must answer one of the brokers' own
//     accounts (both brokers' accounts on both brokers: the peer attestation
//     worked), checked through the RFC 8737 acmeIdentifier.
//
//     CF_API_TOKEN=… VPC_VALKEY_PASSWORD=… vpc-foreign -brokers <broker-ip>,<broker-ip> -valkey <valkey-host>:6379
package main

import (
	"bytes"
	"context"
	"crypto/sha256"
	"crypto/tls"
	"encoding/asn1"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"strings"
	"time"

	"github.com/go-acme/lego/v5/certcrypto"
	"github.com/go-acme/lego/v5/certificate"
	"github.com/go-acme/lego/v5/challenge/dns01"
	"github.com/redis/go-redis/v9"

	"github.com/vgallant-ai/vgain-private-compute/internal/cfdns"
	"github.com/vgallant-ai/vgain-private-compute/internal/issue"
	"github.com/vgallant-ai/vgain-private-compute/internal/tlsid"
)

var idPeAcmeIdentifier = asn1.ObjectIdentifier{1, 3, 6, 1, 5, 5, 7, 1, 31}

type txt struct {
	cf  *cfdns.Client
	zid string
	ids map[string]string
}

func (t *txt) Present(ctx context.Context, domain, _, keyAuth string) error {
	info := dns01.GetChallengeInfo(ctx, domain, keyAuth)
	id, err := t.cf.AddTXT(ctx, t.zid, strings.TrimSuffix(info.FQDN, "."), info.Value)
	if err == nil {
		t.ids[keyAuth] = id
	}
	return err
}

func (t *txt) CleanUp(ctx context.Context, _, _, keyAuth string) error {
	if id := t.ids[keyAuth]; id != "" {
		return t.cf.Delete(ctx, t.zid, id)
	}
	return nil
}

func main() {
	dir := flag.String("directory", "https://acme-staging-v02.api.letsencrypt.org/directory", "ACME directory")
	name := flag.String("name", "api.private.vgallant.ai", "name to request")
	zone := flag.String("zone", "vgallant.ai", "Cloudflare zone")
	brokers := flag.String("brokers", "", "broker pod IPs, comma-separated")
	valkey := flag.String("valkey", "valkey.vpc.svc.cluster.local:6379", "Valkey address")
	skipCA := flag.Bool("skip-ca", false, "only the broker part")
	flag.Parse()
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Minute)
	defer cancel()
	fails := 0
	acct, err := issue.NewAccount(ctx, *dir, "", nil, nil, nil)
	if err != nil {
		fmt.Println("ERROR: foreign account:", err)
		os.Exit(2)
	}
	fmt.Printf("foreign account %s (thumbprint %s), made outside any enclave\n", acct.URL, acct.Thumbprint)

	if !*skipCA {
		cf, err := cfdns.FromEnv()
		if err != nil {
			fmt.Println("ERROR:", err)
			os.Exit(2)
		}
		zid, err := cf.ZoneID(ctx, *zone)
		if err != nil {
			fmt.Println("ERROR:", err)
			os.Exit(2)
		}
		_ = acct.Client.Challenge.SetDNS01Provider(&txt{cf: cf, zid: zid, ids: map[string]string{}})
		_, err = acct.Client.Certificate.Obtain(ctx, certificate.ObtainRequest{Domains: []string{*name}, KeyType: certcrypto.EC256})
		switch {
		case err == nil:
			fmt.Println("FAIL 1: the CA ISSUED a certificate to the foreign account")
			fails++
		case strings.Contains(strings.ToLower(err.Error()), "caa"):
			fmt.Printf("PASS 1: the CA refused the foreign account (dns-01 proved control): %s\n", oneLine(err))
		default:
			fmt.Printf("FAIL 1: the order failed, but not on CAA: %s\n", oneLine(err))
			fails++
		}
	}

	if *brokers != "" {
		fails += brokerPart(ctx, strings.Split(*brokers, ","), *valkey, *name, acct.Thumbprint)
	}
	if fails > 0 {
		fmt.Printf("RESULT: %d check(s) failed\n", fails)
		os.Exit(1)
	}
	fmt.Println("RESULT: every check passed")
}

func oneLine(err error) string {
	s := strings.Join(strings.Fields(err.Error()), " ")
	if len(s) > 400 {
		s = s[:400] + "…"
	}
	return s
}

func brokerPart(ctx context.Context, ips []string, valkey, name, foreignTP string) int {
	rdb := redis.NewClient(&redis.Options{Addr: valkey, Password: os.Getenv("VPC_VALKEY_PASSWORD")})
	defer rdb.Close()
	var lock *issue.Lock
	for i := 0; lock == nil; i++ {
		var err error
		if lock, err = issue.TryLock(ctx, rdb, "vpc:acme:lock", 5*time.Minute); err != nil {
			fmt.Println("ERROR: valkey:", err)
			return 1
		}
		if lock == nil {
			if i > 60 {
				fmt.Println("ERROR: a broker holds the ACME lock")
				return 1
			}
			time.Sleep(5 * time.Second)
		}
	}
	defer lock.Unlock(context.Background())
	key := "vpc:acme:alpn:" + name
	if n, _ := rdb.Exists(ctx, key).Result(); n > 0 {
		fmt.Println("ERROR: a real challenge is pending; try later")
		return 1
	}
	defer rdb.Del(context.Background(), key)

	var own []string
	for _, ip := range ips {
		tps, err := genesisThumbprints(ctx, net.JoinHostPort(ip, "8443"))
		if err != nil {
			fmt.Println("ERROR: genesis of", ip, err)
			return 1
		}
		own = append(own, tps...)
	}
	fails := 0
	for _, ip := range ips {
		addr := net.JoinHostPort(ip, "8444")
		ka := "vpcforeigntest." + foreignTP
		rdb.Set(ctx, key, ka, time.Minute)
		if _, err := alpnHandshake(addr, name); err == nil {
			fmt.Printf("FAIL 2: broker %s answered the foreign account's challenge\n", ip)
			fails++
		} else {
			fmt.Printf("PASS 2: broker %s refused the foreign account's challenge (%v)\n", ip, err)
		}
		for _, tp := range own {
			ka := "vpcforeigntest." + tp
			rdb.Set(ctx, key, ka, time.Minute)
			ext, err := alpnHandshake(addr, name)
			want := sha256.Sum256([]byte(ka))
			var got []byte
			if err == nil {
				_, err = asn1.Unmarshal(ext, &got)
			}
			if err != nil || !bytes.Equal(got, want[:]) {
				fmt.Printf("FAIL 2: broker %s did not answer broker account %s… (%v)\n", ip, tp[:8], err)
				fails++
			} else {
				fmt.Printf("PASS 2: broker %s answered broker account %s… with the right acmeIdentifier\n", ip, tp[:8])
			}
		}
	}
	return fails
}

// alpnHandshake returns the acmeIdentifier extension value of the answer.
func alpnHandshake(addr, name string) ([]byte, error) {
	d := &net.Dialer{Timeout: 5 * time.Second}
	c, err := tls.DialWithDialer(d, "tcp", addr, &tls.Config{ServerName: name, NextProtos: []string{"acme-tls/1"},
		InsecureSkipVerify: true, MinVersion: tls.VersionTLS12})
	if err != nil {
		return nil, err
	}
	defer c.Close()
	cs := c.ConnectionState()
	if cs.NegotiatedProtocol != "acme-tls/1" || len(cs.PeerCertificates) == 0 {
		return nil, errors.New("not an acme-tls/1 answer")
	}
	for _, e := range cs.PeerCertificates[0].Extensions {
		if e.Id.Equal(idPeAcmeIdentifier) {
			return e.Value, nil
		}
	}
	return nil, errors.New("no acmeIdentifier")
}

func genesisThumbprints(ctx context.Context, addr string) ([]string, error) {
	var got [32]byte
	hc := &http.Client{Timeout: 30 * time.Second, Transport: &http.Transport{TLSClientConfig: tlsid.PinnedClientConfig([32]byte{}, &got)}}
	req, _ := http.NewRequestWithContext(ctx, http.MethodGet, "https://"+addr+"/v1/genesis", nil)
	resp, err := hc.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	b, _ := io.ReadAll(io.LimitReader(resp.Body, 4<<20))
	var g struct {
		Statement struct {
			Accounts []issue.Account `json:"accounts"`
		} `json:"statement"`
	}
	if err := json.Unmarshal(b, &g); err != nil {
		return nil, err
	}
	var out []string
	for _, a := range g.Statement.Accounts {
		out = append(out, a.Thumbprint)
	}
	return out, nil
}
