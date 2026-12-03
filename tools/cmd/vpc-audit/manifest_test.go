package main

import (
	"bytes"
	"context"
	"encoding/json"
	"encoding/pem"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/sigstore/sigstore-go/pkg/testing/ca"
	"github.com/sigstore/sigstore-go/pkg/verify"

	"github.com/vgallant-ai/vgain-private-compute/internal/appraise"
	"github.com/vgallant-ai/vgain-private-compute/internal/record"
	"github.com/vgallant-ai/vgain-private-compute/tools/internal/manifest"
	"github.com/vgallant-ai/vgain-private-compute/tools/internal/store"
	"github.com/vgallant-ai/vgain-private-compute/tools/internal/tlog"
)

// The live evidence store and the committed releases it was made from.
const (
	liveStore  = "/srv/vpc/transparency"
	replicaRel = "vpc-2026.12.03-6"
	brokerRel  = "vpcb-2026.12.03-7"
	trusteeRel = "vpct-2026.12.03-2" // the Trustee enclave brokerRel attests
	ciIdentity = "https://github.com/vgallant-ai/vgain-private-compute/.github/workflows/release-manifests.yml@refs/heads/main"
	ciIssuer   = "https://token.actions.githubusercontent.com"
)

// overlay is the live store plus test release manifests. A manifest's
// ".sigstore.json" here is a key into virtualManifests, whose signed
// entities sigstore-go's virtual Sigstore cannot write out as bundles.
type overlay struct {
	store.Reader
	extra map[string][]byte
}

func (o overlay) Get(p string) ([]byte, error) {
	if b, ok := o.extra[p]; ok {
		return b, nil
	}
	return o.Reader.Get(p)
}

type virtualManifests struct {
	v    *manifest.Verifier
	ents map[string]verify.SignedEntity
}

func (m virtualManifests) Verify(b, bundleKey []byte) (*manifest.Predicate, error) {
	e, ok := m.ents[string(bundleKey)]
	if !ok {
		return nil, os.ErrNotExist
	}
	return m.v.VerifyEntity(b, e)
}

// liveAudit runs the CT-first audit of every certificate the live store
// records (as if CT showed exactly those) with published releases known
// only from the manifests in extra.
func liveAudit(t *testing.T, getter *appraise.Cache, sig *tlog.Sigstore, vm virtualManifests, extra map[string][]byte) *Report {
	t.Helper()
	r := overlay{store.Dir(liveStore), extra}
	a := &auditor{r: r, sig: sig, getter: getter, man: vm, gens: map[string]*genesisResult{}, mans: map[string]manifestResult{}}
	var err error
	if a.ix, err = store.ReadIndex(r); err != nil {
		t.Fatal(err)
	}
	set := certSet{}
	for _, e := range a.ix.Records {
		if e.Type != "issuance" {
			continue
		}
		var p struct {
			ChainSHA256 string `json:"chain_sha256"`
		}
		env, err := a.envelope(e.SHA256)
		if err != nil {
			t.Fatal(err)
		}
		st, err := record.Open(env)
		if err != nil {
			t.Fatal(err)
		}
		if err := json.Unmarshal(st.Predicate, &p); err != nil {
			t.Fatal(err)
		}
		chain, err := store.Blob(r, p.ChainSHA256)
		if err != nil {
			t.Fatal(err)
		}
		blk, _ := pem.Decode(chain)
		if blk == nil {
			t.Fatalf("record %s: chain is not PEM", e.SHA256)
		}
		if err := set.add(blk.Bytes, "test"); err != nil {
			t.Fatal(err)
		}
	}
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Minute)
	defer cancel()
	rep := &Report{Domain: "api.private.vgallant.ai", CT: map[string]int{}, CTErrors: map[string]string{}}
	a.audit(ctx, set, rep)
	return rep
}

// superseded are releases no longer at HEAD whose certificates have not
// expired. CI signed each one's manifest at the commit that recorded it and
// the store keeps it until its last certificate expires, so the test
// builds it at that commit (a broker's appraisal code has since changed).
var superseded = map[string]string{
	"vpcb-2026.12.03-4": "9214bc9ea03a3546d5c53b58063ed6aaf961e6d0",
	"vpcb-2026.12.03-5": "7319f21956c1d0801c5d61edaa9d023e188b156d",
}

// generations pairs each broker release with the replica release its
// certificates were issued to and the Trustee enclave release it appraised
// them with ("" for a broker from before the Trustee enclave).
var generations = map[string]struct{ replica, trustee string }{
	brokerRel:           {replicaRel, trusteeRel},
	"vpcb-2026.12.03-5": {"vpc-2026.12.03-4", "vpct-2026.12.03-1"},
	"vpcb-2026.12.03-4": {"vpc-2026.12.03-3", ""},
}

// buildAt builds a release's manifest as CI did: at HEAD with this
// generator, or for a superseded release, with the generator of the commit
// that recorded it (the rules a manifest must meet have grown since).
func buildAt(t *testing.T, repo, commit, name string) (*manifest.Release, []byte) {
	t.Helper()
	if commit == "" {
		r, err := manifest.ReadRelease(filepath.Join(repo, "releases", name, "release.json"))
		if err != nil {
			t.Skipf("committed releases: %v", err)
		}
		st, _, err := manifest.Build(manifest.Options{Repo: repo}, r)
		if err != nil {
			t.Fatal(err)
		}
		b, err := manifest.Marshal(st)
		if err != nil {
			t.Fatal(err)
		}
		return r, b
	}
	d := filepath.Join(t.TempDir(), "repo")
	for _, args := range [][]string{
		{"clone", "-q", "--shared", "--no-checkout", repo, d},
		{"-C", d, "-c", "advice.detachedHead=false", "checkout", "-q", commit},
	} {
		if out, err := exec.Command("git", args...).CombinedOutput(); err != nil {
			t.Skipf("git %v: %v %s", args, err, out)
		}
	}
	rel := filepath.Join(d, "releases", name, "release.json")
	r, err := manifest.ReadRelease(rel)
	if err != nil {
		t.Fatalf("%s at %s: %v", name, commit, err)
	}
	cmd := exec.Command("go", "run", "./cmd/vpc-manifest", "-repo", d, rel)
	cmd.Dir, cmd.Env = filepath.Join(d, "tools"), append(os.Environ(), "GOTOOLCHAIN=local", "GOFLAGS=-mod=readonly")
	var stderr bytes.Buffer
	cmd.Stderr = &stderr
	b, err := cmd.Output()
	if err != nil {
		t.Fatalf("vpc-manifest at %s: %v %s", commit, err, stderr.Bytes())
	}
	return r, b
}

func TestAuditAgainstSignedManifests(t *testing.T) {
	if testing.Short() {
		t.Skip("needs the live store, Intel PCS and the Sigstore TUF repository")
	}
	if _, err := os.Stat(filepath.Join(liveStore, "index.json")); err != nil {
		t.Skipf("no live store: %v", err)
	}
	repo, _ := filepath.Abs(filepath.Join("..", "..", ".."))
	rels := map[string]*manifest.Release{}
	built := map[string][]byte{}
	for b, g := range generations {
		for _, name := range []string{b, g.replica, g.trustee} {
			if _, ok := built[name]; !ok && name != "" {
				rels[name], built[name] = buildAt(t, repo, superseded[name], name)
			}
		}
	}
	sig, err := tlog.Discover(false, filepath.Join(t.TempDir(), "tuf"))
	if err != nil {
		t.Skipf("Sigstore trusted root: %v", err)
	}
	vs, err := ca.NewVirtualSigstore()
	if err != nil {
		t.Fatal(err)
	}
	v, err := manifest.NewVerifierWithOptions(vs, manifest.Signer{Identity: ciIdentity, Issuer: ciIssuer},
		verify.WithTransparencyLog(1), verify.WithObserverTimestamps(1))
	if err != nil {
		t.Fatal(err)
	}
	getter := &appraise.Cache{}

	// published signs manifests (name → bytes) as identity and lays them
	// out as the store does.
	published := func(identity string, ms map[string][]byte) (virtualManifests, map[string][]byte) {
		vm := virtualManifests{v: v, ents: map[string]verify.SignedEntity{}}
		extra := map[string][]byte{}
		for name, b := range ms {
			e, err := vs.Sign(identity, ciIssuer, b)
			if err != nil {
				t.Fatal(err)
			}
			key := "bundle:" + name
			vm.ents[key] = e
			extra["releases/"+name+".json"] = b
			extra["releases/"+name+".json.sigstore.json"] = []byte(key)
		}
		return vm, extra
	}
	all := func() map[string][]byte {
		m := map[string][]byte{}
		for k, b := range built {
			m[k] = b
		}
		return m
	}
	with := func(name string, old, new string) map[string][]byte {
		m := all()
		if !bytes.Contains(m[name], []byte(old)) {
			t.Fatalf("%s: %q not in the manifest", name, old)
		}
		m[name] = bytes.Replace(m[name], []byte(old), []byte(new), 1)
		return m
	}
	without := func(name string) map[string][]byte {
		m := all()
		delete(m, name)
		return m
	}

	// Every certificate the store records passes, each against the signed
	// manifests of the broker that issued it and the replica it went to.
	vm, extra := published(ciIdentity, built)
	rep := liveAudit(t, getter, sig, vm, extra)
	if rep.Result != "PASS" || len(rep.Certificates) == 0 {
		printReport(rep)
		t.Fatalf("result %s", rep.Result)
	}
	current := map[string]bool{} // serials the current releases issued
	for _, f := range rep.Certificates {
		g, ok := generations[f.BrokerRelease]
		if f.Verdict != "OK" || !ok || g.replica != f.SlotRelease {
			t.Fatalf("certificate %s: %s %s→%s %s", f.Serial, f.Verdict, f.BrokerRelease, f.SlotRelease, f.Why)
		}
		if f.TrusteeRelease != g.trustee {
			t.Fatalf("certificate %s: broker %s appraised with Trustee %q, want %q", f.Serial, f.BrokerRelease, f.TrusteeRelease, g.trustee)
		}
		if f.BrokerRelease == brokerRel {
			current[f.Serial] = true
		}
		t.Logf("OK %s: broker %s → slot %s", f.Serial, f.BrokerRelease, f.SlotRelease)
	}
	if len(current) == 0 {
		t.Fatalf("no certificate from broker %s to slot %s yet", brokerRel, replicaRel)
	}

	// Each change to the current releases' manifests fails the
	// certificates they issued, for the reason it should.
	zeros := strings.Repeat("0", 96)
	for _, c := range []struct {
		name  string
		ident string
		ms    map[string][]byte
		want  string
	}{
		{"manifests signed by another pipeline", "https://github.com/someone/fork/.github/workflows/release-manifests.yml@refs/heads/main", built, "manifest signature"},
		{"no replica manifest published", ciIdentity, without(replicaRel), "release " + replicaRel + ": no signed release manifest"},
		{"no broker manifest published", ciIdentity, without(brokerRel), "release " + brokerRel + ": no signed release manifest"},
		{"no Trustee manifest published", ciIdentity, without(trusteeRel), "release " + trusteeRel + ": no signed release manifest"},
		{"Trustee manifest names other measurements", ciIdentity, with(trusteeRel, `"rtmr_0": "`+rels[trusteeRel].TD.RTMR0, `"rtmr_0": "`+zeros), "not a Trustee release with the enclave"},
		{"broker release is not what the broker runs", ciIdentity, with(brokerRel, `"rtmr_2": "`+rels[brokerRel].TD.RTMR2, `"rtmr_2": "`+zeros), "is not release " + brokerRel + "'s signed measurements"},
		{"broker no longer accepts the slot's release", ciIdentity, with(brokerRel, `"rtmr_2": "`+rels[replicaRel].TD.RTMR2, `"rtmr_2": "`+zeros), "does not accept these measurements"},
		{"replica manifest names other measurements", ciIdentity, with(replicaRel, `"rtmr_2": "`+rels[replicaRel].TD.RTMR2, `"rtmr_2": "`+zeros), "is not a replica with the slot's measurements"},
	} {
		t.Run(c.name, func(t *testing.T) {
			vm, extra := published(c.ident, c.ms)
			rep := liveAudit(t, getter, sig, vm, extra)
			if rep.Result != "FAIL" {
				t.Fatalf("result %s, want FAIL", rep.Result)
			}
			n := 0
			for _, f := range rep.Certificates {
				if !current[f.Serial] {
					continue
				}
				n++
				if f.Verdict != "FAIL" || !strings.Contains(f.Why, c.want) {
					t.Fatalf("certificate %s: %s %q, want FAIL containing %q", f.Serial, f.Verdict, f.Why, c.want)
				}
			}
			if n != len(current) {
				t.Fatalf("%d of the %d current certificates reported", n, len(current))
			}
		})
	}
}
