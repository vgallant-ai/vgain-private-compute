package record

import (
	"context"
	"crypto/ecdsa"
	"crypto/elliptic"
	"crypto/rand"
	"crypto/x509"
	"encoding/json"
	"errors"
	"strings"
	"testing"
	"time"

	"github.com/secure-systems-lab/go-securesystemslib/dsse"

	"github.com/vgallant-ai/vgain-private-compute/internal/appraise"
)

// genesisFixture builds a genesis record the way the broker does, with an
// attestation blob that has no quote: every check before the quote passes,
// so CheckGenesis must stop at "no TDX evidence".
func genesisFixture(t *testing.T, mut func(k *ecdsa.PrivateKey, g *Genesis, bs *BrokerStatement, blobs map[string][]byte)) (*dsse.Envelope, Blobs) {
	t.Helper()
	k, _ := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
	spki, _ := x509.MarshalPKIXPublicKey(&k.PublicKey)
	kid, _ := KeyID(&k.PublicKey)
	var bs BrokerStatement
	bs.Format, bs.Broker, bs.Release, bs.Domain = "vpc-broker-genesis-v1", "b0", "vpcb-test", "api.example"
	bs.SigningKey.Alg, bs.SigningKey.Thumbprint, bs.SigningKey.SPKISHA256 = "ES256", kid, SHA256Hex(spki)
	bs.TLSSPKISHA256 = strings.Repeat("11", 32)
	blobs := map[string][]byte{}
	att := []byte(`{"evidence":{}}`)
	tok := []byte("header.payload.sig")
	pol := []byte("package policy")
	for _, b := range [][]byte{att, tok, pol} {
		blobs[SHA256Hex(b)] = b
	}
	rep := &appraise.Report{AttestationSHA256: SHA256Hex(att), QuoteSHA256: strings.Repeat("22", 32)}
	rep.Trustee.TokenSHA256 = SHA256Hex(tok)
	rep.Trustee.Policies = map[string]string{"vpcbroker0_cpu": SHA256Hex(pol)}
	g := Genesis{Broker: "b0", Release: "vpcb-test", SigningKeySPKI: spki, Appraisal: rep}
	if mut != nil {
		mut(k, &g, &bs, blobs)
	}
	raw, _ := json.Marshal(bs)
	if g.Statement == nil {
		g.Statement = raw
	}
	if g.StatementSHA256 == "" {
		g.StatementSHA256 = SHA256Hex(g.Statement)
	}
	st, err := New(GenesisType, g, SHA256Subject("vpc-broker/b0/signing-key", SHA256Hex(spki)),
		SHA256Subject("vpc-broker/b0/genesis-statement", g.StatementSHA256))
	if err != nil {
		t.Fatal(err)
	}
	env, err := Sign(context.Background(), k, st)
	if err != nil {
		t.Fatal(err)
	}
	return env, func(h string) ([]byte, error) {
		if v, ok := blobs[h]; ok {
			return v, nil
		}
		return nil, errors.New("absent")
	}
}

func TestCheckGenesisReachesTheQuote(t *testing.T) {
	env, blobs := genesisFixture(t, nil)
	_, err := CheckGenesis(context.Background(), env, blobs, nil, time.Time{})
	if err == nil || !strings.Contains(err.Error(), "no TDX evidence") {
		t.Fatalf("err = %v, want the quote step", err)
	}
}

func TestCheckGenesisRefuses(t *testing.T) {
	other, _ := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
	otherSPKI, _ := x509.MarshalPKIXPublicKey(&other.PublicKey)
	cases := []struct {
		name string
		mut  func(k *ecdsa.PrivateKey, g *Genesis, bs *BrokerStatement, blobs map[string][]byte)
		want string
	}{
		{"carries another key than it is signed with", func(k *ecdsa.PrivateKey, g *Genesis, bs *BrokerStatement, _ map[string][]byte) {
			g.SigningKeySPKI = otherSPKI
		}, "keyid"},
		{"statement names another signing key", func(k *ecdsa.PrivateKey, g *Genesis, bs *BrokerStatement, _ map[string][]byte) {
			bs.SigningKey.SPKISHA256 = SHA256Hex(otherSPKI)
		}, "names another signing key"},
		{"statement hash does not match", func(k *ecdsa.PrivateKey, g *Genesis, bs *BrokerStatement, _ map[string][]byte) {
			g.StatementSHA256 = strings.Repeat("00", 32)
		}, "subjects"},
		{"other release", func(k *ecdsa.PrivateKey, g *Genesis, bs *BrokerStatement, _ map[string][]byte) {
			bs.Release = "vpcb-other"
		}, "release"},
		{"a named blob is missing", func(k *ecdsa.PrivateKey, g *Genesis, bs *BrokerStatement, blobs map[string][]byte) {
			delete(blobs, g.Appraisal.Trustee.TokenSHA256)
		}, "absent"},
		{"a blob has other content", func(k *ecdsa.PrivateKey, g *Genesis, bs *BrokerStatement, blobs map[string][]byte) {
			blobs[g.Appraisal.Trustee.TokenSHA256] = []byte("swapped")
		}, "another SHA-256"},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			env, blobs := genesisFixture(t, c.mut)
			_, err := CheckGenesis(context.Background(), env, blobs, nil, time.Time{})
			if err == nil || !strings.Contains(err.Error(), c.want) {
				t.Fatalf("err = %v, want %q", err, c.want)
			}
		})
	}
	// An issuance record is not a genesis record, and the other way round.
	env, blobs := genesisFixture(t, nil)
	k, _ := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
	if _, err := CheckIssuance(context.Background(), env, &CheckedGenesis{Key: &k.PublicKey}, blobs, nil, time.Time{}); err == nil ||
		!strings.Contains(err.Error(), "not an issuance record") {
		t.Fatalf("genesis taken as issuance: %v", err)
	}
}
