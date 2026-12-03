// vpc-audit checks the fleet's certificates starting from Certificate
// Transparency alone. It trusts no server of
// ours: the evidence store is only where it reads records from, and every
// record must verify on its own.
//
//  1. CT: every certificate valid for the API name, a name under it, or a
//     wildcard one label up that would also serve it, from SSLMate Cert
//     Spotter (unexpired, precertificates merged) and crt.sh (history). A
//     source that cannot be read makes the audit INCOMPLETE, never a pass.
//     Let's Encrypt staging certificates (untrusted by browsers) are skipped
//     and listed, except with -staging.
//
//  2. For each certificate, the issuance record naming the same serial and
//     key, found through the store's index.json. The index is only a
//     locator: a missing or wrong entry fails the audit.
//
//  3. The record and its broker's genesis record:
//     - both Sigstore bundles verify (Rekor inclusion proof and signed
//     checkpoint, the log's or an RFC 3161 timestamp, DSSE signature under
//     the genesis key) and carry the record's envelope byte for byte;
//     - the genesis record (record.CheckGenesis): its TDX quote passes Intel
//     DCAP, binds its statement and signing key, and its measurements are a
//     published broker release (below);
//     - the issuance record (record.CheckIssuance): the slot's quote and GPU
//     appraisal under the certificate's key, measurements accepted by that
//     broker release;
//     - in both, the Trustee enclave that answered (when the record has
//     one): its quote binds the key and nonce the record names, passes
//     Intel DCAP, and with -manifest-identity is a Trustee release the
//     broker's manifest accepts (accepted_trustee), whose own signed
//     manifest carries those measurements. A broker release that accepts
//     Trustee releases must record one;
//     - the CT certificate is the record's: serial, key, issuer, names,
//     validity, and for a final certificate its exact bytes.
//     Quotes are judged at the record's verified timestamp.
//
//  4. Recorded certificates that CT does not show are listed (WARN).
//
//  5. A certificate that fails step 2 or 3 but that its CA has revoked, as
//     the CA's signed CRL shows, is REVOKED: listed with why it would fail,
//     and it does not fail the result (revoked.go).
//
// A published release is one of two things. With -manifest-repo, it is a
// release manifest in the store (releases/<release>.json) keyless-signed by
// that repository's release workflow on main, run on a GitHub-hosted runner
// (Fulcio certificate, SCT, transparency-log entry, as cosign verify-blob
// checks; -manifest-identity names another signer): the broker's quote must carry its broker
// manifest's measurements, and the slot's must be a replica release that
// manifest accepts, whose own signed manifest carries them. With
// -broker-mrconfigid, it is a broker MRCONFIGID the auditor was given (the
// slot is then judged by the accepted list in the broker's signed record).
// Both may be given; at least one must be.
//
//	vpc-audit -manifest-repo https://github.com/vgallant-ai/vgain-private-compute [-json]
//	vpc-audit -broker-mrconfigid <hex>[,<hex>…] [-json]
//	exit 0 PASS, 1 FAIL, 2 INCOMPLETE (a CT source or the store could not be read)
package main

import (
	"bytes"
	"context"
	"crypto/ecdsa"
	"crypto/elliptic"
	"crypto/x509"
	"encoding/base64"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"net/http"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"sort"
	"strings"
	"time"

	"github.com/secure-systems-lab/go-securesystemslib/dsse"
	"github.com/sigstore/sigstore-go/pkg/bundle"

	"github.com/vgallant-ai/vgain-private-compute/internal/appraise"
	"github.com/vgallant-ai/vgain-private-compute/internal/record"
	"github.com/vgallant-ai/vgain-private-compute/internal/trustee"
	"github.com/vgallant-ai/vgain-private-compute/tools/internal/manifest"
	"github.com/vgallant-ai/vgain-private-compute/tools/internal/store"
	"github.com/vgallant-ai/vgain-private-compute/tools/internal/tlog"
)

// Finding is the verdict on one CT certificate.
type Finding struct {
	Verdict    string    `json:"verdict"` // OK, FAIL, SKIP, REVOKED
	Serial     string    `json:"serial"`
	SPKISHA256 string    `json:"spki_sha256"`
	Names      []string  `json:"names"`
	Issuer     string    `json:"issuer"`
	NotBefore  time.Time `json:"not_before"`
	NotAfter   time.Time `json:"not_after"`
	Precert    bool      `json:"precertificate_only"`
	Sources    []string  `json:"ct_sources"`

	Record           string    `json:"record_sha256,omitempty"`
	RekorLogIndex    int64     `json:"rekor_log_index,omitempty"`
	LoggedAt         time.Time `json:"logged_at,omitzero"`
	Broker           string    `json:"broker,omitempty"`
	BrokerRelease    string    `json:"broker_release,omitempty"`
	BrokerMRConfigID string    `json:"broker_mr_config_id,omitempty"`
	Slot             string    `json:"slot,omitempty"`
	SlotRelease      string    `json:"slot_release,omitempty"` // with -manifest-identity
	SlotMRConfigID   string    `json:"slot_mr_config_id,omitempty"`
	TrusteeRelease   string    `json:"trustee_release,omitempty"` // with -manifest-identity, when recorded
	Why              string    `json:"why,omitempty"`
	Revoked          *Revoked  `json:"revoked,omitempty"` // REVOKED: the CRL entry
}

// Report is the audit's result.
type Report struct {
	Domain       string            `json:"domain"`
	Store        string            `json:"store"`
	Rekor        string            `json:"rekor"`
	Releases     string            `json:"releases"` // how published releases were known
	CT           map[string]int    `json:"ct_entries"`
	CTErrors     map[string]string `json:"ct_errors,omitempty"`
	StoreError   string            `json:"store_error,omitempty"`
	Certificates []Finding         `json:"certificates"`
	NotInCT      []string          `json:"recorded_not_in_ct,omitempty"`
	Result       string            `json:"result"` // PASS, FAIL, INCOMPLETE
	At           time.Time         `json:"at"`
}

var hex96 = regexp.MustCompile(`^[0-9a-f]{96}$`)

func main() {
	domain := flag.String("domain", "api.private.vgallant.ai", "the API name (its sub-domains and covering wildcards are audited too)")
	storeF := flag.String("store", "https://transparency.vgallant.ai", "evidence store: an https:// URL or a directory")
	brokersF := flag.String("broker-mrconfigid", "", "published broker releases' MRCONFIGIDs (hex, comma-separated)")
	manRepo := flag.String("manifest-repo", "", "the public vgain-private-compute repository (https://github.com/vgallant-ai/vgain-private-compute): its release workflow on main, on a GitHub-hosted runner, signs release manifests")
	manIDF := flag.String("manifest-identity", "", "instead of -manifest-repo: the Sigstore certificate identity that signs release manifests")
	manIssF := flag.String("manifest-issuer", manifest.GitHubIssuer, "with -manifest-identity: its OIDC issuer")
	manRunF := flag.String("manifest-runner", manifest.GitHubHosted, "with -manifest-identity: the runner environment its certificate must name (empty: any)")
	sources := flag.String("ct", "certspotter,crtsh", "CT sources: certspotter, crtsh, file:<path.pem>")
	staging := flag.Bool("staging", false, "records were logged to Sigstore staging; audit staging-CA certificates too")
	jsonOut := flag.Bool("json", false, "print the report as JSON")
	flag.Parse()
	signer := manifest.Signer{Identity: *manIDF, Issuer: *manIssF, RunnerEnvironment: *manRunF}
	if *manIDF == "" && *manRepo != "" {
		signer = manifest.GitHubSigner(*manRepo)
	}
	manID, manIss := &signer.Identity, &signer.Issuer
	var brokers []string
	if *brokersF != "" {
		for _, m := range strings.Split(strings.ToLower(*brokersF), ",") {
			if !hex96.MatchString(m) {
				fmt.Fprintln(os.Stderr, "-broker-mrconfigid: 96-hex MRCONFIGIDs, comma-separated")
				os.Exit(2)
			}
			brokers = append(brokers, m)
		}
	}
	if len(brokers) == 0 && *manID == "" {
		fmt.Fprintln(os.Stderr, "vpc-audit: say what a published release is: -manifest-repo (or -manifest-identity) and/or -broker-mrconfigid")
		os.Exit(2)
	}
	out := os.Stdout
	if *jsonOut {
		var err error
		if out, err = reserveStdout(); err != nil {
			fmt.Fprintln(os.Stderr, "vpc-audit:", err)
			os.Exit(2)
		}
	}
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Minute)
	defer cancel()
	hc := &http.Client{Timeout: 90 * time.Second}
	rep := &Report{Domain: strings.ToLower(*domain), Store: *storeF, CT: map[string]int{}, CTErrors: map[string]string{}, At: time.Now().UTC()}

	set := certSet{}
	for _, src := range strings.Split(*sources, ",") {
		var n int
		var err error
		switch {
		case src == "certspotter":
			n, err = certSpotter(ctx, hc, rep.Domain, os.Getenv("CERTSPOTTER_API_KEY"), set)
		case src == "crtsh":
			n, err = crtsh(ctx, hc, rep.Domain, set)
		case strings.HasPrefix(src, "file:"):
			n, err = pemFile(strings.TrimPrefix(src, "file:"), set)
		default:
			err = errors.New("unknown source")
		}
		rep.CT[src] = n
		if err != nil {
			rep.CTErrors[src] = err.Error()
		}
	}

	var r store.Reader
	if strings.HasPrefix(*storeF, "https://") || strings.HasPrefix(*storeF, "http://") {
		r = store.HTTP{Base: *storeF, HC: hc}
	} else {
		r = store.Dir(*storeF)
	}
	a := &auditor{r: r, getter: &appraise.Cache{}, brokers: brokers, staging: *staging, hc: hc, gens: map[string]*genesisResult{}, mans: map[string]manifestResult{}}
	var given []string
	if *manID != "" {
		given = append(given, fmt.Sprintf("release manifests signed by %s (issuer %s%s)", *manID, *manIss, runnerNote(signer.RunnerEnvironment)))
	}
	if len(brokers) > 0 {
		given = append(given, fmt.Sprintf("%d broker MRCONFIGID(s) given", len(brokers)))
	}
	rep.Releases = strings.Join(given, "; ")
	var err error
	if a.ix, err = store.ReadIndex(r); err != nil {
		rep.StoreError = err.Error()
	} else if err := a.trust(*staging, signer); err != nil {
		rep.StoreError = err.Error()
	} else {
		rep.Rekor = a.sig.Rekor
	}
	a.audit(ctx, set, rep)
	if *jsonOut {
		b, _ := json.MarshalIndent(rep, "", "  ")
		fmt.Fprintln(out, string(b))
	} else {
		printReport(rep)
	}
	switch rep.Result {
	case "PASS":
	case "FAIL":
		os.Exit(1)
	default:
		os.Exit(2)
	}
}

type auditor struct {
	r       store.Reader
	sig     *tlog.Sigstore
	getter  *appraise.Cache
	brokers []string         // -broker-mrconfigid
	man     manifestVerifier // -manifest-identity
	staging bool
	hc      *http.Client // CRLs and issuer certificates (revoked.go)
	ix      *store.Index
	gens    map[string]*genesisResult // genesis statement SHA-256 → result
	mans    map[string]manifestResult // release → its verified manifest
}

// manifestVerifier is *manifest.Verifier (tests sign with a virtual Sigstore).
type manifestVerifier interface {
	Verify(manifest, bundleJSON []byte) (*manifest.Predicate, error)
}

type manifestResult struct {
	p   *manifest.Predicate
	err error
}

// trust loads the Sigstore trusted roots: the instance the records were
// logged to, and the public one, where CI signs release manifests.
func (a *auditor) trust(staging bool, signer manifest.Signer) error {
	cache := func(staging bool) string {
		d, err := os.UserCacheDir()
		if err != nil {
			return ""
		}
		if staging {
			return filepath.Join(d, "vpc-audit", "tuf-staging")
		}
		return filepath.Join(d, "vpc-audit", "tuf")
	}
	var err error
	if a.sig, err = tlog.Discover(staging, cache(staging)); err != nil {
		return err
	}
	if signer.Identity == "" {
		return nil
	}
	pub := a.sig
	if staging {
		if pub, err = tlog.Discover(false, cache(false)); err != nil {
			return err
		}
	}
	v, err := manifest.NewVerifier(pub.Trusted, signer)
	if err != nil {
		return err
	}
	a.man = v
	return nil
}

// manifest reads and verifies (once) a release's signed manifest.
func (a *auditor) manifest(release string) (*manifest.Predicate, error) {
	if m, ok := a.mans[release]; ok {
		return m.p, m.err
	}
	p, err := a.readManifest(release)
	if err != nil {
		err = fmt.Errorf("release %s: %w", release, err)
	}
	a.mans[release] = manifestResult{p, err}
	return p, err
}

func (a *auditor) readManifest(release string) (*manifest.Predicate, error) {
	m, err := a.r.Get("releases/" + release + ".json")
	if err != nil {
		return nil, fmt.Errorf("no signed release manifest: %w", err)
	}
	b, err := a.r.Get("releases/" + release + ".json.sigstore.json")
	if err != nil {
		return nil, fmt.Errorf("release manifest unsigned: %w", err)
	}
	p, err := a.man.Verify(m, b)
	if err != nil {
		return nil, err
	}
	if p.Release != release {
		return nil, fmt.Errorf("its manifest is release %s's", p.Release)
	}
	return p, nil
}

// brokerRelease: a broker's quote must carry its signed manifest's
// measurements (the record names the release; the quote proves it).
func (a *auditor) brokerRelease(release string, m trustee.Accepted) error {
	p, err := a.manifest(release)
	if err != nil {
		return err
	}
	if p.Kind != "broker" {
		return fmt.Errorf("release %s is a %s, not a broker", release, p.Kind)
	}
	if !p.Measures(m) {
		return fmt.Errorf("the broker's quote is not release %s's signed measurements", release)
	}
	return nil
}

// slotRelease: the slot's measurements must be a replica release the
// broker's signed manifest accepts, and that release's own signed manifest
// must carry them.
func (a *auditor) slotRelease(broker string, m trustee.Accepted) (string, error) {
	bp, err := a.manifest(broker)
	if err != nil {
		return "", err
	}
	rel, err := bp.AcceptedRelease(m)
	if err != nil {
		return "", err
	}
	rp, err := a.manifest(rel)
	if err != nil {
		return "", err
	}
	if rp.Kind != "replica" || !rp.Measures(m) {
		return "", fmt.Errorf("release %s's signed manifest is not a replica with the slot's measurements", rel)
	}
	return rel, nil
}

// trusteeRelease: the Trustee enclave a record names must be a Trustee
// release the broker's signed manifest accepts, and that release's own
// signed manifest must carry its measurements. A broker release from before
// Trustee had its own enclave accepts none, and its records carry none.
func (a *auditor) trusteeRelease(broker string, m *trustee.Accepted) (string, error) {
	bp, err := a.manifest(broker)
	if err != nil {
		return "", err
	}
	if bp.Appraisal == nil {
		return "", fmt.Errorf("%s is not a broker release", broker)
	}
	if m == nil {
		if len(bp.Appraisal.AcceptedTrustee) > 0 {
			return "", fmt.Errorf("broker release %s attests its Trustee enclave, but the record names none", broker)
		}
		return "", nil
	}
	rel, err := bp.AcceptedTrusteeRelease(*m)
	if err != nil {
		return "", err
	}
	tp, err := a.manifest(rel)
	if err != nil {
		return "", err
	}
	if tp.Kind != "trustee" || !tp.Measures(*m) {
		return "", fmt.Errorf("release %s's signed manifest is not a Trustee release with the enclave's measurements", rel)
	}
	return rel, nil
}

type genesisResult struct {
	g     *record.CheckedGenesis
	entry store.Entry
	err   error
}

// audit fills rep: a verdict per certificate, then the overall result.
func (a *auditor) audit(ctx context.Context, set certSet, rep *Report) {
	keys := make([]string, 0, len(set))
	for k, c := range set {
		if coversAny(c.Cert, rep.Domain) {
			keys = append(keys, k)
		}
	}
	sort.Slice(keys, func(i, j int) bool { return set[keys[i]].Cert.NotBefore.Before(set[keys[j]].Cert.NotBefore) })
	seen := map[string]bool{} // matched record SHA-256s
	failed := false
	for _, k := range keys {
		c := set[k]
		f := Finding{Serial: serialHex(c.Cert), SPKISHA256: spkiSHA256(c.Cert), Names: names(c.Cert), Issuer: c.Cert.Issuer.String(),
			NotBefore: c.Cert.NotBefore.UTC(), NotAfter: c.Cert.NotAfter.UTC(), Precert: c.Precert, Sources: c.Sources}
		switch {
		case stagingIssuer(c.Cert) && !a.staging:
			f.Verdict, f.Why = "SKIP", "staging CA (not trusted by browsers)"
		case a.ix == nil:
			f.Verdict, f.Why = "FAIL", "evidence store unreadable"
			failed = true
		default:
			for _, e := range a.ix.Records { // in CT, whether or not they check out
				if e.Type == "issuance" && e.Serial == f.Serial && e.SPKISHA256 == f.SPKISHA256 {
					seen[e.SHA256] = true
				}
			}
			if err := a.match(ctx, c, &f); err != nil {
				f.Why = err.Error()
				switch rv, rerr := a.revocation(ctx, c.Cert); {
				case rerr != nil:
					f.Verdict, f.Why, failed = "FAIL", f.Why+"; revocation not known: "+rerr.Error(), true
				case rv == nil:
					f.Verdict, f.Why, failed = "FAIL", f.Why+"; not revoked (its CA's CRL)", true
				default:
					f.Verdict, f.Revoked = "REVOKED", rv
				}
			} else {
				f.Verdict = "OK"
			}
		}
		rep.Certificates = append(rep.Certificates, f)
	}
	if a.ix != nil {
		cut := time.Now().Add(-time.Hour)
		for _, e := range a.ix.Records {
			if e.Type == "issuance" && !seen[e.SHA256] && e.NotAfter.After(time.Now()) && e.Time.Before(cut) {
				rep.NotInCT = append(rep.NotInCT, fmt.Sprintf("record %s: slot %s serial %s %v", e.SHA256, e.Slot, e.Serial, e.Names))
			}
		}
	}
	switch {
	case failed:
		rep.Result = "FAIL"
	case len(rep.CTErrors) > 0 || rep.StoreError != "":
		rep.Result = "INCOMPLETE"
	default:
		rep.Result = "PASS"
	}
}

// match finds and checks the issuance record for c, filling f.
func (a *auditor) match(ctx context.Context, c *ctCert, f *Finding) error {
	var cands []store.Entry
	for _, e := range a.ix.Records {
		if e.Type == "issuance" && e.Serial == f.Serial && e.SPKISHA256 == f.SPKISHA256 {
			cands = append(cands, e)
		}
	}
	if len(cands) == 0 {
		return errors.New("no issuance record for this certificate")
	}
	var errs []error
	for _, e := range cands {
		err := a.checkIssuance(ctx, c, e, f)
		if err == nil {
			return nil
		}
		errs = append(errs, fmt.Errorf("record %s: %w", e.SHA256, err))
	}
	return errors.Join(errs...)
}

func (a *auditor) checkIssuance(ctx context.Context, c *ctCert, e store.Entry, f *Finding) error {
	env, err := a.envelope(e.SHA256)
	if err != nil {
		return err
	}
	gr := a.genesis(ctx, e.Genesis)
	if gr.err != nil {
		return fmt.Errorf("broker genesis: %w", gr.err)
	}
	at, li, err := a.logged(e, env, gr.g.Key)
	if err != nil {
		return err
	}
	ci, err := record.CheckIssuance(ctx, env, gr.g, a.blobs(), a.getter, at)
	if err != nil {
		return err
	}
	if err := sameCert(c, ci.Leaf); err != nil {
		return err
	}
	var slotRel string
	if a.man != nil {
		if slotRel, err = a.slotRelease(gr.g.Pred.Release, ci.Measurements); err != nil {
			return err
		}
		if f.TrusteeRelease, err = a.trusteeRelease(gr.g.Pred.Release, ci.Trustee); err != nil {
			return fmt.Errorf("Trustee enclave: %w", err)
		}
	}
	f.Record, f.RekorLogIndex, f.LoggedAt = e.SHA256, li, at.UTC()
	f.Broker, f.BrokerRelease, f.BrokerMRConfigID = gr.g.Pred.Broker, gr.g.Pred.Release, gr.g.Measurements.MRConfigID
	f.Slot, f.SlotRelease, f.SlotMRConfigID = ci.Pred.Slot, slotRel, ci.Measurements.MRConfigID
	return nil
}

// sameCert: the CT entry is the recorded certificate (or its precertificate).
func sameCert(c *ctCert, leaf *x509.Certificate) error {
	ct := c.Cert
	if leaf.SerialNumber.Cmp(ct.SerialNumber) != 0 || !bytes.Equal(leaf.RawSubjectPublicKeyInfo, ct.RawSubjectPublicKeyInfo) ||
		!bytes.Equal(leaf.RawIssuer, ct.RawIssuer) || !leaf.NotBefore.Equal(ct.NotBefore) || !leaf.NotAfter.Equal(ct.NotAfter) ||
		!slices.Equal(names(leaf), names(ct)) {
		return errors.New("the recorded certificate differs from CT's (serial, key, issuer, validity or names)")
	}
	if !c.Precert && !bytes.Equal(leaf.Raw, ct.Raw) {
		return errors.New("CT's certificate is not byte-for-byte the recorded one")
	}
	return nil
}

// genesis checks (once) the genesis record whose statement has this SHA-256.
func (a *auditor) genesis(ctx context.Context, stmt string) *genesisResult {
	if g := a.gens[stmt]; g != nil {
		return g
	}
	gr := &genesisResult{err: errors.New("its broker's genesis record is not in the index")}
	var errs []error
	for _, e := range a.ix.Records {
		if e.Type != "genesis" || e.StatementSHA256 != stmt {
			continue
		}
		g, err := a.checkGenesis(ctx, e)
		if err == nil {
			gr = &genesisResult{g: g, entry: e}
			break
		}
		errs = append(errs, fmt.Errorf("genesis record %s: %w", e.SHA256, err))
	}
	if gr.g == nil && len(errs) > 0 {
		gr.err = errors.Join(errs...)
	}
	a.gens[stmt] = gr
	return gr
}

func (a *auditor) checkGenesis(ctx context.Context, e store.Entry) (*record.CheckedGenesis, error) {
	env, err := a.envelope(e.SHA256)
	if err != nil {
		return nil, err
	}
	// The key the record carries; CheckGenesis then proves the quote binds it.
	st, err := record.Open(env)
	if err != nil {
		return nil, err
	}
	var p record.Genesis
	if err := json.Unmarshal(st.Predicate, &p); err != nil {
		return nil, errors.New("genesis predicate does not parse")
	}
	pk, err := x509.ParsePKIXPublicKey(p.SigningKeySPKI)
	key, ok := pk.(*ecdsa.PublicKey)
	if err != nil || !ok || key.Curve != elliptic.P256() {
		return nil, errors.New("genesis signing key is not ECDSA P-256")
	}
	at, _, err := a.logged(e, env, key)
	if err != nil {
		return nil, err
	}
	g, err := record.CheckGenesis(ctx, env, a.blobs(), a.getter, at)
	if err != nil {
		return nil, err
	}
	if len(a.brokers) == 0 && a.man == nil {
		// -manifest-identity was given but its trusted root could not be had.
		return nil, errors.New("no published releases to check the broker against")
	}
	if len(a.brokers) > 0 && !slices.Contains(a.brokers, g.Measurements.MRConfigID) {
		return nil, fmt.Errorf("broker MRCONFIGID %s is not a published broker release", g.Measurements.MRConfigID)
	}
	if a.man != nil {
		if err := a.brokerRelease(g.Pred.Release, g.Measurements); err != nil {
			return nil, err
		}
		if _, err := a.trusteeRelease(g.Pred.Release, g.Trustee); err != nil {
			return nil, fmt.Errorf("genesis Trustee enclave: %w", err)
		}
	}
	return g, nil
}

// logged verifies the record's Sigstore bundle under key and returns the
// verified timestamp (zero when the bundle has none) and the Rekor index.
func (a *auditor) logged(e store.Entry, env *dsse.Envelope, key *ecdsa.PublicKey) (time.Time, int64, error) {
	if a.sig == nil {
		return time.Time{}, 0, errors.New("Sigstore trust root unavailable")
	}
	if e.Bundle != "bundles/"+e.SHA256+".json" {
		return time.Time{}, 0, errors.New("index names another bundle path")
	}
	js, err := a.r.Get(e.Bundle)
	if err != nil {
		return time.Time{}, 0, fmt.Errorf("bundle: %w", err)
	}
	var b bundle.Bundle
	if err := b.UnmarshalJSON(js); err != nil {
		return time.Time{}, 0, fmt.Errorf("bundle: %w", err)
	}
	d := b.Bundle.GetDsseEnvelope()
	payload, err1 := base64.StdEncoding.DecodeString(env.Payload)
	if len(env.Signatures) != 1 || err1 != nil {
		return time.Time{}, 0, errors.New("record envelope")
	}
	sig, err2 := base64.StdEncoding.DecodeString(env.Signatures[0].Sig)
	if d == nil || err2 != nil || !bytes.Equal(d.GetPayload(), payload) || d.GetPayloadType() != env.PayloadType ||
		len(d.GetSignatures()) != 1 || !bytes.Equal(d.GetSignatures()[0].GetSig(), sig) {
		return time.Time{}, 0, errors.New("the bundle carries another envelope than the record")
	}
	kid, err := record.KeyID(key)
	if err != nil {
		return time.Time{}, 0, err
	}
	res, err := a.sig.Verify(&b, kid, key)
	if err != nil {
		return time.Time{}, 0, fmt.Errorf("Sigstore bundle: %w", err)
	}
	var at time.Time
	for _, t := range res.VerifiedTimestamps {
		if at.IsZero() || t.Timestamp.Before(at) {
			at = t.Timestamp
		}
	}
	var li int64
	if tl := b.Bundle.GetVerificationMaterial().GetTlogEntries(); len(tl) == 1 {
		li = tl[0].GetLogIndex()
	}
	return at, li, nil
}

func (a *auditor) envelope(sha string) (*dsse.Envelope, error) {
	b, err := store.Blob(a.r, sha)
	if err != nil {
		return nil, fmt.Errorf("record envelope: %w", err)
	}
	var env dsse.Envelope
	if err := json.Unmarshal(b, &env); err != nil {
		return nil, errors.New("record is not a DSSE envelope")
	}
	return &env, nil
}

func (a *auditor) blobs() record.Blobs {
	return func(h string) ([]byte, error) { return store.Blob(a.r, h) }
}

func printReport(r *Report) {
	fmt.Printf("domain %s  store %s  rekor %s\n", r.Domain, r.Store, r.Rekor)
	fmt.Printf("releases: %s\n", r.Releases)
	for src, n := range r.CT {
		fmt.Printf("CT %s: %d entries", src, n)
		if e := r.CTErrors[src]; e != "" {
			fmt.Printf("  UNREADABLE: %s", e)
		}
		fmt.Println()
	}
	if r.StoreError != "" {
		fmt.Println("store UNREADABLE:", r.StoreError)
	}
	for _, f := range r.Certificates {
		kind := "cert"
		if f.Precert {
			kind = "precert"
		}
		fmt.Printf("%-4s %s serial %s %v %s..%s (%s; %s)\n", f.Verdict, kind, f.Serial, f.Names,
			f.NotBefore.Format(time.DateOnly), f.NotAfter.Format(time.DateOnly), strings.Join(f.Sources, "+"), f.Issuer)
		if f.Verdict == "OK" {
			fmt.Printf("     record %s rekor #%d logged %s\n     broker %s (%s) MRCONFIGID %.16s…  slot %s",
				f.Record, f.RekorLogIndex, f.LoggedAt.Format(time.RFC3339), f.Broker, f.BrokerRelease, f.BrokerMRConfigID, f.Slot)
			if f.SlotRelease != "" {
				fmt.Printf(" (%s)", f.SlotRelease)
			}
			fmt.Printf(" MRCONFIGID %.16s…\n", f.SlotMRConfigID)
			if f.TrusteeRelease != "" {
				fmt.Printf("     appraised with Trustee enclave %s\n", f.TrusteeRelease)
			}
		} else if f.Revoked != nil {
			fmt.Printf("     revoked %s (%s) per %s of %s\n     would fail: %s\n", f.Revoked.At.Format(time.RFC3339),
				f.Revoked.Reason, f.Revoked.CRL, f.Revoked.CRLThisUpdate.Format(time.RFC3339), f.Why)
		} else {
			fmt.Printf("     %s\n", f.Why)
		}
	}
	for _, s := range r.NotInCT {
		fmt.Println("WARN recorded but not in CT:", s)
	}
	fmt.Printf("RESULT %s: %d certificate(s) covering %s\n", r.Result, len(r.Certificates), r.Domain)
}

func runnerNote(env string) string {
	if env == "" {
		return ""
	}
	return ", " + env + " runner"
}
