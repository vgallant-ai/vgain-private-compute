// vpc-broker is the attested certificate broker.
// It runs in a CPU-only TDX enclave. At start it makes, in enclave memory:
// a TLS key (for its own attested endpoint), a signing key (for issuance
// records) and one ACME account key per CA, registers the accounts, and
// publishes a genesis statement bound into its quote. CAA on the domain names
// exactly these accounts, so only an attested broker can obtain certificates.
//
// The genesis statement and every issuance are also in-toto statements in
// DSSE envelopes signed by the enclave's signing key (package
// record). The broker keeps them, with the evidence they name, and pushes
// them to Valkey, where the host publisher logs them to Rekor and the
// evidence store. A certificate is installed only after its record exists.
//
// It then tends every slot: when a slot has no valid certificate from this
// CA, or ARI says renew, it fetches the slot's CSR, appraises fresh evidence
// bound to the slot's TLS key (package appraise: go-tdx-guest, NRAS,
// Trustee), orders the certificate for exactly {domain, slot.domain}, and
// installs the chain on the slot. The broker never sees a slot's private
// key.
//
// A release may also name certificates to revoke, in its measured
// configuration (revoke.go).
package main

import (
	"bytes"
	"context"
	"crypto"
	"crypto/ecdsa"
	"crypto/elliptic"
	"crypto/rand"
	"crypto/sha256"
	"crypto/tls"
	"crypto/x509"
	"embed"
	"encoding/hex"
	"encoding/json"
	"encoding/pem"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"maps"
	"net"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"slices"
	"sort"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"

	"github.com/go-acme/lego/v5/acme/api"
	"github.com/go-acme/lego/v5/certificate"
	"github.com/redis/go-redis/v9"

	"github.com/vgallant-ai/vgain-private-compute/internal/appraise"
	"github.com/vgallant-ai/vgain-private-compute/internal/clockcheck"
	"github.com/vgallant-ai/vgain-private-compute/internal/evidence"
	"github.com/vgallant-ai/vgain-private-compute/internal/home"
	"github.com/vgallant-ai/vgain-private-compute/internal/httpx"
	"github.com/vgallant-ai/vgain-private-compute/internal/issue"
	"github.com/vgallant-ai/vgain-private-compute/internal/logsink"
	"github.com/vgallant-ai/vgain-private-compute/internal/nras"
	"github.com/vgallant-ai/vgain-private-compute/internal/record"
	"github.com/vgallant-ai/vgain-private-compute/internal/tlsid"
	"github.com/vgallant-ai/vgain-private-compute/internal/trustee"
)

//go:embed roots/*.pem
var stagingRoots embed.FS

type config struct {
	Name, Domain, PodIP, Release string
	Slots                        []string
	Directory, Fallback, Email   string
	FallbackEAB                  *issue.EAB
	FallbackFirst                bool // VPC_ACME_ORDER=fallback-first: ask the fallback CA first
	Valkey, ValkeyPassword       string
	Trustee, TrusteeHTTPS, AA    string
	Accepted, TrusteeAccepted    []trustee.Accepted
	Revoke                       []Revocation // certificates this release ends (revoke.go)
	Listen, ALPNListen           string
}

func env(k, def string) string {
	if v := os.Getenv(k); v != "" {
		return v
	}
	return def
}

func load() (*config, error) {
	c := &config{
		Domain:       env("VPC_DOMAIN", "api.private.vgallant.ai"),
		PodIP:        os.Getenv("VPC_POD_IP"),
		Release:      env("VPC_RELEASE", "dev"),
		Slots:        strings.Split(env("VPC_SLOTS", "r00,r01"), ","),
		Directory:    env("VPC_ACME_DIRECTORY", "https://acme-staging-v02.api.letsencrypt.org/directory"),
		Fallback:     os.Getenv("VPC_ACME_FALLBACK_DIRECTORY"),
		Email:        os.Getenv("VPC_ACME_EMAIL"),
		Valkey:       env("VPC_VALKEY", "valkey.vpc.svc.cluster.local:6379"),
		Trustee:      env("VPC_TRUSTEE", "vpc-trustee.vpc.svc.cluster.local:50005"),
		TrusteeHTTPS: env("VPC_TRUSTEE_HTTPS", "vpc-trustee.vpc.svc.cluster.local:50006"),
		AA:           env("VPC_AA", "http://127.0.0.1:8006"),
		Listen:       env("VPC_LISTEN", ":8443"),
		ALPNListen:   env("VPC_ALPN_LISTEN", ":8444"),
	}
	pod := env("VPC_POD_NAME", "vpc-broker-0")
	i := strings.LastIndexByte(pod, '-')
	n, err := strconv.Atoi(pod[i+1:])
	if i < 0 || err != nil || n < 0 || n > 9 {
		return nil, fmt.Errorf("pod name %q has no ordinal", pod)
	}
	c.Name = fmt.Sprintf("b%d", n)
	if err := json.Unmarshal([]byte(os.Getenv("VPC_ACCEPT")), &c.Accepted); err != nil || len(c.Accepted) == 0 {
		return nil, errors.New("VPC_ACCEPT must be a JSON list of accepted release measurements")
	}
	if err := json.Unmarshal([]byte(os.Getenv("VPC_TRUSTEE_ACCEPT")), &c.TrusteeAccepted); err != nil || len(c.TrusteeAccepted) == 0 {
		return nil, errors.New("VPC_TRUSTEE_ACCEPT must be a JSON list of accepted Trustee release measurements")
	}
	switch o := os.Getenv("VPC_ACME_ORDER"); o {
	case "", "primary-first":
	case "fallback-first":
		c.FallbackFirst = true
	default:
		return nil, fmt.Errorf("VPC_ACME_ORDER %q: want primary-first or fallback-first", o)
	}
	if c.Revoke, err = parseRevoke(os.Getenv("VPC_REVOKE")); err != nil {
		return nil, err
	}
	// Secrets come from mounted files, not the measured environment: the
	// Valkey password (Valkey is untrusted) and Google's EAB key.
	if f := os.Getenv("VPC_VALKEY_PASSWORD_FILE"); f != "" {
		b, err := os.ReadFile(f)
		if err != nil {
			return nil, fmt.Errorf("valkey password file: %w", err)
		}
		c.ValkeyPassword = strings.TrimSpace(string(b))
	}
	if d := os.Getenv("VPC_ACME_FALLBACK_EAB_DIR"); d != "" && c.Fallback != "" {
		c.FallbackEAB = readEAB(filepath.Join(d, c.Name+".json"))
	}
	return c, nil
}

// readEAB reads this broker's Google EAB key, as `gcloud publicca
// external-account-keys create --format=json` prints it. Each broker has its
// own file (b0.json, b1.json), because a key binds one account only. No file
// means no fallback CA.
func readEAB(path string) *issue.EAB {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil
	}
	var e struct {
		KeyID  string `json:"keyId"`
		MacKey string `json:"b64MacKey"`
	}
	if json.Unmarshal(b, &e) != nil || e.KeyID == "" || e.MacKey == "" {
		return nil
	}
	return &issue.EAB{KID: e.KeyID, HMAC: e.MacKey}
}

type broker struct {
	cfg      *config
	clock    *clockcheck.Checker
	log      *slog.Logger
	id       *tlsid.Identity
	sign     *ecdsa.PrivateKey
	src      *evidence.Source
	rdb      *redis.Client
	alpn     *issue.ALPN
	check    *appraise.Checker
	accounts []*issue.Account // [primary, fallback?]
	roots    *x509.CertPool   // roots the primary CA's chains must reach
	self     evidence.Measurements

	mu        sync.Mutex
	genesis   []byte // the statement, exact bytes (nil until signed)
	genesisEv *evidence.Result
	stage     string            // start-up progress, for /healthz
	issued    map[string]bool   // serials (hex) this broker obtained
	ariDir    map[string]string // ARI certificate ID -> directory of the CA that issued it (this broker's only)
	backoff   map[string]time.Duration
	nextTry   map[string]time.Time
	recs      []kept // signed records, oldest first (genesis first)
	pushErr   string // last failure to copy records to Valkey
	peerTPs   map[string][]string
	status    map[string]slotStatus  // last outcome per slot (production brokers have no logs)
	revokes   map[string]revokeState // VPC_REVOKE entries by SHA-256, and their outcome
	revoking  bool                   // a revocation run is in progress
	revokeAt  time.Time              // when the last run started
	revokeErr string                 // why the last run failed
}

// kept is one signed record and the evidence-store blobs it names.
type kept struct {
	sha   string // SHA-256 of the envelope JSON
	env   []byte
	blobs map[string][]byte
}

func (b *broker) setStage(s string) {
	b.mu.Lock()
	b.stage = s
	b.mu.Unlock()
}

// slotStatus is what /healthz reports for one slot. Errors name addresses,
// measurements and CA answers, never key material.
type slotStatus struct {
	Result  string    `json:"result"` // what the last visit found, or its error
	At      time.Time `json:"at"`
	RetryAt time.Time `json:"retry_at,omitzero"`
	// A refused appraisal: each checker's verdict, and whether they
	// disagree (the operator is alerted; monitors read this).
	Verdicts appraise.Verdicts `json:"verdicts,omitempty"`
	Disagree bool              `json:"checkers_disagree,omitempty"`
}

func main() {
	// First, before any output: fds 1 and 2 become a pipe this process drains
	// itself, because nothing outside the enclave may (logsink package doc).
	if _, err := logsink.Capture(logsink.DefaultMax); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	log := slog.New(slog.NewJSONHandler(os.Stderr, nil))
	if err := run(log); err != nil {
		log.Error("broker stopped", "err", err)
		os.Exit(1)
	}
}

func run(log *slog.Logger) error {
	cfg, err := load()
	if err != nil {
		return err
	}
	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGTERM, syscall.SIGINT)
	defer stop()

	b := &broker{cfg: cfg, log: log, issued: map[string]bool{}, ariDir: map[string]string{}, backoff: map[string]time.Duration{},
		nextTry: map[string]time.Time{}, peerTPs: map[string][]string{}, status: map[string]slotStatus{},
		revokes: map[string]revokeState{}}
	for _, r := range cfg.Revoke {
		b.revokes[r.SHA256] = revokeState{Serial: r.Serial, Result: "listed"}
	}
	host := fmt.Sprintf("vpc-broker-%s.vpc-broker.vpc.svc.cluster.local", cfg.Name[1:])
	if b.id, err = tlsid.New([]string{host}); err != nil {
		return err
	}
	if b.sign, err = ecdsa.GenerateKey(elliptic.P256(), rand.Reader); err != nil {
		return err
	}
	b.src = &evidence.Source{AAURL: cfg.AA, HC: &http.Client{Timeout: 60 * time.Second}}
	b.rdb = redis.NewClient(&redis.Options{Addr: cfg.Valkey, Password: cfg.ValkeyPassword})
	b.alpn = &issue.ALPN{RDB: b.rdb, Domain: cfg.Domain}

	if strings.Contains(cfg.Directory, "staging") {
		b.roots = x509.NewCertPool()
		for _, f := range []string{"roots/stg-root-x1.pem", "roots/stg-root-x2.pem"} {
			p, _ := stagingRoots.ReadFile(f)
			if !b.roots.AppendCertsFromPEM(p) {
				return fmt.Errorf("staging root %s", f)
			}
		}
	} else if b.roots, err = x509.SystemCertPool(); err != nil {
		return err
	}

	pins, err := nras.Pinned()
	if err != nil {
		return err
	}
	getter := &appraise.Cache{}
	b.check = &appraise.Checker{
		Accepted: cfg.Accepted,
		Getter:   getter,
		NRAS:     &nras.Client{Pins: pins, HC: &http.Client{Timeout: 90 * time.Second}},
		Trustee:  &trustee.Client{PolicyID: "vpc"},
		// Trustee in its own enclave, attested before every appraisal.
		TrusteeEnclave: &appraise.TrusteeEnclave{GRPC: cfg.Trustee, HTTPS: cfg.TrusteeHTTPS,
			Accepted: cfg.TrusteeAccepted, Getter: getter},
	}

	// The responder starts first: a CA may validate as soon as an order exists.
	go b.serveALPN(ctx)
	// /healthz reports start-up progress; /v1/genesis answers once signed.
	go b.serveAPI(ctx)

	// Quotes, collateral, NRAS tokens and records are judged and stamped by
	// this clock: nothing happens until authenticated time agrees with it.
	b.clock = &clockcheck.Checker{Servers: strings.Fields(os.Getenv("VPC_NTS_SERVERS")), Log: b.log}
	go b.clock.Run(ctx)
	b.setStage("verifying the clock")
	for !b.clock.OK() {
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-time.After(2 * time.Second):
		}
	}
	b.setStage("registering ACME accounts")
	if err := b.register(ctx); err != nil {
		return err
	}
	if err := b.makeGenesis(ctx); err != nil {
		return err
	}
	b.setStage("ready")
	go b.announce(ctx)
	go b.peers(ctx)
	go b.repush(ctx)
	b.tendLoop(ctx)
	return nil
}

// fallbackTries bounds the fallback CA's registration. Google's EAB key binds
// one account only, so a restarted broker holding a used key can never
// register; the broker then serves with the primary CA alone (/healthz shows
// one account) until it is started with a fresh key.
const fallbackTries = 5

// register makes the ACME accounts: the primary, retrying until its CA
// answers, then the fallback, if configured, for at most fallbackTries tries.
func (b *broker) register(ctx context.Context) error {
	dirs := []struct {
		url string
		eab *issue.EAB
	}{{b.cfg.Directory, nil}}
	if b.cfg.Fallback != "" && b.cfg.FallbackEAB != nil {
		dirs = append(dirs, struct {
			url string
			eab *issue.EAB
		}{b.cfg.Fallback, b.cfg.FallbackEAB})
	}
	for i, d := range dirs {
		wait := 10 * time.Second
		for try := 1; ; try++ {
			a, err := issue.NewAccount(ctx, d.url, b.cfg.Email, d.eab, b.alpn, nil)
			if err == nil {
				b.mu.Lock()
				b.accounts = append(b.accounts, a)
				b.mu.Unlock()
				b.log.Info("acme account registered in enclave", "directory", a.Directory, "account", a.URL, "jwk_thumbprint", a.Thumbprint)
				break
			}
			if i > 0 && try >= fallbackTries {
				b.log.Error("fallback acme registration given up: serving with the primary CA only", "directory", d.url, "tries", try, "err", err)
				break
			}
			b.log.Warn("acme registration failed", "directory", d.url, "err", err)
			select {
			case <-ctx.Done():
				return ctx.Err()
			case <-time.After(wait):
			}
			wait = min(2*wait, 10*time.Minute)
		}
	}
	b.allow()
	return nil
}

// order is the order in which the CAs are asked for a certificate. The
// accounts are registered primary first (the primary needs no EAB key, so it
// is always there); with VPC_ACME_ORDER=fallback-first the fallback CA, when
// its account registered, is asked first and the primary is the backup.
func (b *broker) order() []*issue.Account {
	if !b.cfg.FallbackFirst || len(b.accounts) < 2 {
		return b.accounts
	}
	return []*issue.Account{b.accounts[1], b.accounts[0]}
}

// caOrg is the issuer organization of the certificates a directory's CA
// issues (staging and test CAs included), or "" for an unknown CA.
func caOrg(directory string) string {
	switch {
	case strings.Contains(directory, ".letsencrypt.org/"):
		return "Let's Encrypt"
	case strings.Contains(directory, ".pki.goog/"):
		return "Google Trust Services"
	}
	return ""
}

// issuerAccount is the account at the CA that issued c, matched by c's
// issuer organization, or nil when none of the accounts' CAs issued it.
func issuerAccount(c *x509.Certificate, accts []*issue.Account) *issue.Account {
	for _, a := range accts {
		org := caOrg(a.Directory)
		if org == "" {
			continue
		}
		for _, o := range c.Issuer.Organization {
			if strings.Contains(o, org) {
				return a
			}
		}
	}
	return nil
}

func (b *broker) allow() {
	b.mu.Lock()
	defer b.mu.Unlock()
	var tps []string
	for _, a := range b.accounts {
		tps = append(tps, a.Thumbprint)
	}
	for _, p := range b.peerTPs {
		tps = append(tps, p...)
	}
	b.alpn.Allow(tps)
}

// Statement is the genesis record: everything a monitor needs to tie CAA
// accounts and issuance records to this enclave.
type Statement struct {
	Format     string           `json:"format"`
	Broker     string           `json:"broker"`
	Release    string           `json:"release"`
	Domain     string           `json:"domain"`
	Accounts   []*issue.Account `json:"accounts"`
	SigningKey struct {
		Alg        string `json:"alg"`
		Thumbprint string `json:"jwk_thumbprint"`
		SPKISHA256 string `json:"spki_sha256"`
	} `json:"signing_key"`
	TLSSPKISHA256 string    `json:"tls_spki_sha256"`
	Created       time.Time `json:"created"`
}

func (b *broker) makeGenesis(ctx context.Context) error {
	st := Statement{Format: "vpc-broker-genesis-v1", Broker: b.cfg.Name, Release: b.cfg.Release,
		Domain: b.cfg.Domain, Accounts: b.accounts, Created: time.Now().UTC().Truncate(time.Second)}
	st.SigningKey.Alg = "ES256"
	tp, err := issue.Thumbprint(b.sign.Public())
	if err != nil {
		return err
	}
	st.SigningKey.Thumbprint = tp
	der, err := x509.MarshalPKIXPublicKey(b.sign.Public())
	if err != nil {
		return err
	}
	s := sha256.Sum256(der)
	st.SigningKey.SPKISHA256 = hex.EncodeToString(s[:])
	k := b.id.SPKIHash()
	st.TLSSPKISHA256 = hex.EncodeToString(k[:])
	raw, err := json.Marshal(st)
	if err != nil {
		return err
	}
	nonce := sha256.Sum256(raw)
	var ev *evidence.Result
	if err := b.retry(ctx, "collecting genesis evidence", func() (err error) {
		ev, err = b.src.Collect(ctx, b.id.SPKI(), nonce[:], map[string]any{"release": b.cfg.Release, "broker": b.cfg.Name}, false)
		return err
	}); err != nil {
		return err
	}
	q, err := quoteOf(ev)
	if err != nil {
		return err
	}
	if b.self, err = evidence.QuoteMeasurements(q); err != nil {
		return err
	}
	// Both verifiers on the enclave's own evidence: go-tdx-guest and
	// Trustee (its own policy id, accepting these measurements, so the EAR
	// records the appraisal; the auditor matches the measurements to the
	// signed release manifest).
	evJSON, err := json.Marshal(ev)
	if err != nil {
		return err
	}
	self := &appraise.Checker{
		Accepted:       []trustee.Accepted{trustee.FromMeasurements(b.self)},
		Getter:         b.check.Getter,
		Trustee:        &trustee.Client{PolicyID: "vpcbroker" + b.cfg.Name[1:]},
		TrusteeEnclave: b.check.TrusteeEnclave,
	}
	var rep *appraise.Report
	if err := b.retry(ctx, "appraising own genesis evidence", func() (err error) {
		rep, err = self.Check(ctx, evJSON, b.id.SPKIHash(), nonce[:], false)
		return err
	}); err != nil {
		return err
	}
	spki, err := x509.MarshalPKIXPublicKey(b.sign.Public())
	if err != nil {
		return err
	}
	ns := hex.EncodeToString(nonce[:])
	st2, err := record.New(record.GenesisType, record.Genesis{
		Broker: b.cfg.Name, Release: b.cfg.Release, Statement: raw, StatementSHA256: ns,
		SigningKeySPKI: spki, Appraisal: rep,
	}, record.SHA256Subject("vpc-broker/"+b.cfg.Name+"/signing-key", st.SigningKey.SPKISHA256),
		record.SHA256Subject("vpc-broker/"+b.cfg.Name+"/genesis-statement", ns))
	if err != nil {
		return err
	}
	blobs := maps.Clone(rep.Blobs)
	blobs[ns] = raw
	if err := b.keep(ctx, st2, blobs); err != nil {
		return err
	}
	b.mu.Lock()
	b.genesis, b.genesisEv = raw, ev
	b.mu.Unlock()
	b.log.Info("genesis", "statement_sha256", ns, "mrconfigid", hex.EncodeToString(b.self.MRConfigID))
	return nil
}

// retry runs f until it succeeds, backing off from 5 s to 1 min, showing
// what it waits on in /healthz.
func (b *broker) retry(ctx context.Context, stage string, f func() error) error {
	wait := 5 * time.Second
	for {
		b.setStage(stage)
		err := f()
		if err == nil {
			return nil
		}
		b.log.Warn(stage+" failed", "err", err)
		b.setStage(stage + ": " + err.Error())
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-time.After(wait):
		}
		wait = min(2*wait, time.Minute)
	}
}

// keep signs st, keeps the envelope and its blobs, and pushes them.
func (b *broker) keep(ctx context.Context, st *record.Statement, blobs map[string][]byte) error {
	env, err := record.Sign(ctx, b.sign, st)
	if err != nil {
		return err
	}
	raw, err := json.Marshal(env)
	if err != nil {
		return err
	}
	b.mu.Lock()
	b.recs = append(b.recs, kept{sha: record.SHA256Hex(raw), env: raw, blobs: blobs})
	if len(b.recs) > 1000 { // the genesis record stays
		b.recs = append(b.recs[:1], b.recs[len(b.recs)-999:]...)
	}
	b.mu.Unlock()
	b.push(ctx)
	return nil
}

// push copies every kept record and blob to Valkey (idempotent: HSETNX and
// SETNX). Valkey is untrusted: the publisher verifies everything it takes.
func (b *broker) push(ctx context.Context) {
	b.mu.Lock()
	recs := slices.Clone(b.recs)
	b.mu.Unlock()
	cctx, cancel := context.WithTimeout(ctx, 30*time.Second)
	defer cancel()
	_, err := b.rdb.Pipelined(cctx, func(p redis.Pipeliner) error {
		for _, r := range recs {
			for h, v := range r.blobs {
				p.SetNX(cctx, record.BlobKey+h, v, 0)
			}
			p.HSetNX(cctx, record.RecordsKey, r.sha, r.env)
		}
		return nil
	})
	msg := ""
	if err != nil {
		msg = err.Error()
		b.log.Warn("records not pushed", "err", err)
	}
	b.mu.Lock()
	b.pushErr = msg
	b.mu.Unlock()
}

// repush pushes again every 5 minutes (Valkey may have restarted empty).
func (b *broker) repush(ctx context.Context) {
	for {
		select {
		case <-ctx.Done():
			return
		case <-time.After(5 * time.Minute):
		}
		b.push(ctx)
	}
}

func quoteOf(r *evidence.Result) ([]byte, error) {
	e, ok := r.Evidence["tdx"].([]string)
	if !ok || len(e) != 2 {
		return nil, errors.New("no quote in own evidence")
	}
	return b64d(e[1])
}

func (b *broker) serveAPI(ctx context.Context) {
	mux := http.NewServeMux()
	mux.HandleFunc("GET /healthz", func(w http.ResponseWriter, r *http.Request) {
		b.mu.Lock()
		st := maps.Clone(b.status)
		peers := map[string]int{}
		for n, tps := range b.peerTPs {
			peers[n] = len(tps)
		}
		var clock clockcheck.Result
		if b.clock != nil {
			clock = b.clock.Last()
		}
		var order []string
		for _, a := range b.order() {
			order = append(order, a.Directory)
		}
		h := map[string]any{"broker": b.cfg.Name, "accounts": len(b.accounts), "issue_order": order, "release": b.cfg.Release, "clock": clock,
			"stage": b.stage, "slots": st, "attested_peer_accounts": peers, "records": len(b.recs),
			"records_push_error": b.pushErr}
		if len(b.revokes) > 0 {
			h["revocations"] = maps.Clone(b.revokes)
			h["revoke_run"] = struct {
				Running bool      `json:"running"`
				Started time.Time `json:"started,omitzero"`
				Error   string    `json:"error,omitempty"`
			}{b.revoking, b.revokeAt.UTC(), b.revokeErr}
		}
		b.mu.Unlock()
		httpx.JSON(w, 200, h)
	})
	mux.HandleFunc("GET /v1/genesis", func(w http.ResponseWriter, r *http.Request) {
		b.mu.Lock()
		g, ev := b.genesis, b.genesisEv
		b.mu.Unlock()
		if g == nil {
			httpx.Error(w, 503, "server_error", "genesis_pending", "The broker is still starting.")
			return
		}
		httpx.JSON(w, 200, map[string]any{"statement": json.RawMessage(g), "attestation": ev})
	})
	mux.HandleFunc("GET /v1/attestation", func(w http.ResponseWriter, r *http.Request) {
		nonce, err := hex.DecodeString(r.URL.Query().Get("nonce"))
		if err != nil || len(nonce) != 32 {
			httpx.Error(w, 400, "invalid_request_error", "invalid_nonce", "Send ?nonce= with 32 bytes as 64 hex characters.")
			return
		}
		cctx, cancel := context.WithTimeout(r.Context(), 60*time.Second)
		defer cancel()
		res, err := b.src.Collect(cctx, b.id.SPKI(), nonce, map[string]any{"release": b.cfg.Release, "broker": b.cfg.Name}, false)
		if err != nil {
			httpx.Error(w, 503, "server_error", "attestation_unavailable", "Evidence could not be produced right now.")
			return
		}
		httpx.JSON(w, 200, res)
	})
	// The signed records (DSSE envelopes, oldest first) and their blobs.
	mux.HandleFunc("GET /v1/records", func(w http.ResponseWriter, r *http.Request) {
		b.mu.Lock()
		out := make([]json.RawMessage, 0, len(b.recs))
		for _, k := range b.recs {
			out = append(out, k.env)
		}
		b.mu.Unlock()
		httpx.JSON(w, 200, map[string]any{"records": out})
	})
	mux.HandleFunc("GET /v1/blobs/{sha256}", func(w http.ResponseWriter, r *http.Request) {
		h := r.PathValue("sha256")
		b.mu.Lock()
		var v []byte
		for _, k := range b.recs {
			if x, ok := k.blobs[h]; ok {
				v = x
			}
		}
		b.mu.Unlock()
		if v == nil {
			httpx.Error(w, 404, "invalid_request_error", "not_found", "No such blob.")
			return
		}
		w.Header().Set("Content-Type", "application/octet-stream")
		w.Write(v)
	})
	// Revokes listed certificates (revoke.go): the operator triggers it after
	// CAA names this broker's account.
	mux.HandleFunc("POST /v1/revoke", b.handleRevoke(ctx))
	srv := &http.Server{Addr: b.cfg.Listen, Handler: mux, TLSConfig: b.id.ServerConfig(),
		ReadHeaderTimeout: 10 * time.Second}
	go func() { <-ctx.Done(); srv.Close() }()
	if err := srv.ListenAndServeTLS("", ""); err != nil && ctx.Err() == nil {
		b.log.Error("api server", "err", err)
	}
}

func (b *broker) serveALPN(ctx context.Context) {
	ln, err := net.Listen("tcp", b.cfg.ALPNListen)
	if err != nil {
		b.log.Error("alpn listener", "err", err)
		return
	}
	go func() { <-ctx.Done(); ln.Close() }()
	cfg := b.alpn.TLSConfig()
	for {
		c, err := ln.Accept()
		if err != nil {
			if ctx.Err() != nil {
				return
			}
			continue
		}
		go func() {
			defer c.Close()
			_ = c.SetDeadline(time.Now().Add(10 * time.Second))
			tc := tls.Server(c, cfg)
			if err := tc.Handshake(); err == nil {
				b.log.Info("acme-tls/1 challenge answered", "name", tc.ConnectionState().ServerName)
			}
			_ = tc.Close()
		}()
	}
}

const brokerKey = "vpc:broker:"

// announce publishes this broker's address so the other broker can attest it.
func (b *broker) announce(ctx context.Context) {
	for {
		rec, _ := json.Marshal(home.Slot{Name: b.cfg.Name, Addr: net.JoinHostPort(b.cfg.PodIP, "8443"), At: time.Now().Unix()})
		_ = b.rdb.Set(ctx, brokerKey+b.cfg.Name, rec, 2*time.Minute).Err()
		select {
		case <-ctx.Done():
			return
		case <-time.After(30 * time.Second):
		}
	}
}

// peers attests the other broker (same release) and adds its ACME account
// thumbprints to those whose challenges this broker answers.
func (b *broker) peers(ctx context.Context) {
	for {
		keys, _ := b.rdb.Keys(ctx, brokerKey+"*").Result()
		for _, k := range keys {
			name := strings.TrimPrefix(k, brokerKey)
			if name == b.cfg.Name {
				continue
			}
			v, err := b.rdb.Get(ctx, k).Bytes()
			var s home.Slot
			if err != nil || json.Unmarshal(v, &s) != nil {
				continue
			}
			tps, err := b.attestPeer(ctx, s.Addr)
			if err != nil {
				b.log.Warn("peer broker not attested", "peer", name, "err", err)
				continue
			}
			b.mu.Lock()
			changed := !slices.Equal(b.peerTPs[name], tps)
			b.peerTPs[name] = tps
			b.mu.Unlock()
			if changed {
				b.log.Info("peer broker attested", "peer", name, "accounts", tps)
				b.allow()
			}
		}
		select {
		case <-ctx.Done():
			return
		case <-time.After(time.Minute):
		}
	}
}

func (b *broker) attestPeer(ctx context.Context, addr string) ([]string, error) {
	var got [32]byte
	hc := &http.Client{Timeout: 90 * time.Second, Transport: &http.Transport{TLSClientConfig: tlsid.PinnedClientConfig([32]byte{}, &got)}}
	defer hc.CloseIdleConnections()
	nonce := make([]byte, 32)
	_, _ = rand.Read(nonce)
	body, err := get(ctx, hc, "https://"+addr+"/v1/attestation?nonce="+hex.EncodeToString(nonce))
	if err != nil {
		return nil, err
	}
	q, err := appraise.BoundQuote(body, got, nonce)
	if err != nil {
		return nil, err
	}
	m, err := evidence.QuoteMeasurements(q)
	if err != nil {
		return nil, err
	}
	if err := home.SameRelease(b.self, m); err != nil {
		return nil, err
	}
	if err := appraise.VerifyQuote(q, b.check.Getter); err != nil {
		return nil, err
	}
	// The genesis this enclave serves, on a connection pinned to the key
	// just attested.
	hc2 := &http.Client{Timeout: 30 * time.Second, Transport: &http.Transport{TLSClientConfig: tlsid.PinnedClientConfig(got, nil)}}
	defer hc2.CloseIdleConnections()
	gb, err := get(ctx, hc2, "https://"+addr+"/v1/genesis")
	if err != nil {
		return nil, err
	}
	var g struct {
		Statement json.RawMessage `json:"statement"`
	}
	if err := json.Unmarshal(gb, &g); err != nil {
		return nil, err
	}
	var st Statement
	if err := json.Unmarshal(g.Statement, &st); err != nil {
		return nil, err
	}
	if st.TLSSPKISHA256 != hex.EncodeToString(got[:]) {
		return nil, errors.New("peer genesis is for another TLS key")
	}
	var tps []string
	for _, a := range st.Accounts {
		tps = append(tps, a.Thumbprint)
	}
	sort.Strings(tps)
	return tps, nil
}

func get(ctx context.Context, hc *http.Client, u string) ([]byte, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, u, nil)
	if err != nil {
		return nil, err
	}
	resp, err := hc.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	body, err := io.ReadAll(io.LimitReader(resp.Body, 8<<20))
	if err != nil {
		return nil, err
	}
	if resp.StatusCode != 200 {
		return nil, fmt.Errorf("%s: HTTP %d", u, resp.StatusCode)
	}
	return body, nil
}

// tendLoop visits every slot every 30 seconds.
func (b *broker) tendLoop(ctx context.Context) {
	for {
		if !b.clock.OK() {
			b.log.Warn("clock not verified, no certificates this round", "last", b.clock.Last().Err)
		}
		for _, s := range b.cfg.Slots {
			if !b.clock.OK() {
				break
			}
			if ctx.Err() != nil {
				return
			}
			b.mu.Lock()
			wait := time.Now().Before(b.nextTry[s])
			b.mu.Unlock()
			if wait {
				continue
			}
			note, err := b.tend(ctx, s)
			if err != nil {
				b.mu.Lock()
				bo := max(time.Minute, 2*b.backoff[s])
				bo = min(bo, time.Hour)
				b.backoff[s], b.nextTry[s] = bo, time.Now().Add(bo)
				st := slotStatus{Result: err.Error(), At: time.Now().UTC(), RetryAt: b.nextTry[s].UTC()}
				var re *appraise.RefusedError
				if errors.As(err, &re) {
					st.Verdicts, st.Disagree = re.Verdicts, re.Disagree()
				}
				b.status[s] = st
				b.mu.Unlock()
				b.log.Warn("slot not certified", "slot", s, "err", err, "retry_in", bo.String())
			} else {
				b.mu.Lock()
				b.backoff[s] = 0
				b.status[s] = slotStatus{Result: note, At: time.Now().UTC()}
				b.mu.Unlock()
			}
		}
		select {
		case <-ctx.Done():
			return
		case <-time.After(30 * time.Second):
		}
	}
}

// slotProbe is what a slot shows on first contact.
type slotProbe struct {
	Slot     home.Slot
	SPKI     [32]byte            // SHA-256 of the key it presents
	Chain    []*x509.Certificate // the chain it serves
	CASigned bool
}

// probe reads a slot's record and connects to it; nil when it is not running.
func (b *broker) probe(ctx context.Context, slot string) (*slotProbe, error) {
	raw, err := b.rdb.Get(ctx, "vpc:slot:"+slot).Bytes()
	if errors.Is(err, redis.Nil) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	p := &slotProbe{}
	if err := json.Unmarshal(raw, &p.Slot); err != nil || p.Slot.Name != slot {
		return nil, errors.New("bad slot record")
	}
	pc := tlsid.PinnedClientConfig([32]byte{}, &p.SPKI)
	inner := pc.VerifyConnection
	pc.VerifyConnection = func(cs tls.ConnectionState) error {
		p.Chain = cs.PeerCertificates
		return inner(cs)
	}
	hc := &http.Client{Timeout: 20 * time.Second, Transport: &http.Transport{TLSClientConfig: pc}}
	hb, err := get(ctx, hc, "https://"+p.Slot.Addr+"/healthz")
	hc.CloseIdleConnections()
	if err != nil {
		return nil, err
	}
	var h struct {
		Slot     string `json:"slot"`
		CASigned bool   `json:"ca_signed"`
	}
	if err := json.Unmarshal(hb, &h); err != nil || h.Slot != slot {
		return nil, errors.New("slot health answer is for another slot")
	}
	p.CASigned = h.CASigned
	return p, nil
}

// tend certifies one slot if it needs it.
func (b *broker) tend(ctx context.Context, slot string) (string, error) {
	// First contact: learn the key the slot presents and its current chain.
	p, err := b.probe(ctx, slot)
	if err != nil {
		return "", err
	}
	if p == nil {
		return "slot not running", nil
	}
	s, got, chain := p.Slot, p.SPKI, p.Chain
	need, why, replaces := b.needs(ctx, p.CASigned, chain)
	if !need {
		return "certificate current", nil
	}
	lock, err := issue.TryLock(ctx, b.rdb, "vpc:acme:lock", 10*time.Minute)
	if err != nil {
		return "", err
	}
	if lock == nil {
		return "the other broker is ordering", nil
	}
	defer lock.Unlock(context.Background())
	b.log.Info("certifying slot", "slot", slot, "reason", why, "spki_sha256", hex.EncodeToString(got[:]))

	hc := &http.Client{Timeout: 120 * time.Second, Transport: &http.Transport{TLSClientConfig: tlsid.PinnedClientConfig(got, nil)}}
	defer hc.CloseIdleConnections()
	csrPEM, err := get(ctx, hc, "https://"+s.Addr+"/v1/internal/csr")
	if err != nil {
		return "", err
	}
	csr, err := b.checkCSR(csrPEM, got, slot)
	if err != nil {
		return "", err
	}
	nonce := make([]byte, 32)
	_, _ = rand.Read(nonce)
	att, err := get(ctx, hc, "https://"+s.Addr+"/v1/attestation?nonce="+hex.EncodeToString(nonce))
	if err != nil {
		return "", err
	}
	rep, err := b.check.Check(ctx, att, got, nonce, true)
	if err != nil {
		return "", fmt.Errorf("appraisal refused: %w", err)
	}
	b.log.Info("slot appraised", "slot", slot, "mrconfigid", rep.Measurements.MRConfigID, "nras", rep.GPU, "trustee", rep.Trustee)

	var res *certificate.Resource
	var acct *issue.Account
	b.mu.Lock()
	replacesDir := b.ariDir[replaces]
	b.mu.Unlock()
	for _, a := range b.order() {
		req := certificate.ObtainForCSRRequest{CSR: csr, Bundle: true}
		if replaces != "" && a.Directory == replacesDir {
			req.ReplacesCertID = replaces // ARI: only the CA that issued it knows it
		}
		res, err = a.Client.Certificate.ObtainForCSR(ctx, req)
		if err == nil {
			acct = a
			break
		}
		b.log.Warn("order failed", "slot", slot, "directory", a.Directory, "err", err)
	}
	if res == nil {
		return "", fmt.Errorf("no CA issued: %w", err)
	}
	leaf, err := firstCert(res.Certificate)
	if err != nil {
		return "", err
	}
	b.mu.Lock()
	b.issued[leaf.SerialNumber.Text(16)] = true
	if rid, err := api.MakeARICertID(leaf); err == nil {
		b.ariDir[rid] = acct.Directory
	}
	b.mu.Unlock()
	// The record first: a certificate without one is never served.
	if err := b.recordIssuance(ctx, slot, acct, leaf, res, rep, why, replaces); err != nil {
		return "", fmt.Errorf("issuance record: %w", err)
	}

	req, _ := http.NewRequestWithContext(ctx, http.MethodPut, "https://"+s.Addr+"/v1/internal/cert", bytes.NewReader(res.Certificate))
	req.Header.Set("Content-Type", "application/pem-certificate-chain")
	resp, err := hc.Do(req)
	if err != nil {
		return "", fmt.Errorf("install: %w", err)
	}
	io.Copy(io.Discard, resp.Body)
	resp.Body.Close()
	if resp.StatusCode/100 != 2 {
		return "", fmt.Errorf("install: HTTP %d", resp.StatusCode)
	}
	b.log.Info("certificate installed", "slot", slot, "serial", leaf.SerialNumber.Text(16), "not_after", leaf.NotAfter, "account", acct.URL)
	return "certified (" + why + ")", nil
}

// needs decides whether a slot's current chain must be replaced, and the
// ARI certificate ID to name when renewing one this broker issued.
func (b *broker) needs(ctx context.Context, caSigned bool, chain []*x509.Certificate) (bool, string, string) {
	if !caSigned || len(chain) == 0 {
		return true, "no CA certificate", ""
	}
	leaf := chain[0]
	inter := x509.NewCertPool()
	for _, c := range chain[1:] {
		inter.AddCert(c)
	}
	if _, err := leaf.Verify(x509.VerifyOptions{Roots: b.roots, Intermediates: inter, DNSName: b.cfg.Domain}); err != nil {
		return true, "certificate not from this CA: " + err.Error(), ""
	}
	b.mu.Lock()
	ours := b.issued[leaf.SerialNumber.Text(16)]
	b.mu.Unlock()
	rid := ""
	if ours {
		rid, _ = api.MakeARICertID(leaf)
	}
	// ARI from the CA that issued the certificate, named by its issuer; one
	// from neither CA is asked of each in turn.
	asks := b.order()
	if a := issuerAccount(leaf, asks); a != nil {
		asks = []*issue.Account{a}
	}
	for _, a := range asks {
		ri, err := a.Client.Certificate.GetRenewalInfo(ctx, leaf)
		if err != nil {
			continue
		}
		if t := ri.ShouldRenewAt(time.Now(), 0); t != nil {
			return true, "ARI renewal window", rid
		}
		return false, "", ""
	}
	life := leaf.NotAfter.Sub(leaf.NotBefore)
	if time.Until(leaf.NotAfter) < life/3 {
		return true, "a third of the lifetime left", rid
	}
	return false, "", ""
}

// checkCSR: a valid self-signature, the key we are connected to, and exactly
// the names {domain, slot.domain}, nothing else.
func (b *broker) checkCSR(p []byte, spki [32]byte, slot string) (*x509.CertificateRequest, error) {
	blk, _ := pem.Decode(p)
	if blk == nil || blk.Type != "CERTIFICATE REQUEST" {
		return nil, errors.New("CSR is not PEM")
	}
	csr, err := x509.ParseCertificateRequest(blk.Bytes)
	if err != nil {
		return nil, err
	}
	if err := csr.CheckSignature(); err != nil {
		return nil, fmt.Errorf("CSR signature: %w", err)
	}
	if sha256.Sum256(csr.RawSubjectPublicKeyInfo) != spki {
		return nil, errors.New("CSR is for another key than the slot's TLS key")
	}
	want := []string{b.cfg.Domain, slot + "." + b.cfg.Domain}
	names := slices.Clone(csr.DNSNames)
	sort.Strings(names)
	sort.Strings(want)
	if !slices.Equal(names, want) || len(csr.IPAddresses)+len(csr.EmailAddresses)+len(csr.URIs) > 0 {
		return nil, fmt.Errorf("CSR names %v, want exactly %v", csr.DNSNames, want)
	}
	if cn := csr.Subject.CommonName; cn != "" && !slices.Contains(want, cn) {
		return nil, fmt.Errorf("CSR common name %q", cn)
	}
	return csr, nil
}

// recordIssuance signs the issuance record and keeps it with its blobs.
func (b *broker) recordIssuance(ctx context.Context, slot string, a *issue.Account, leaf *x509.Certificate,
	res *certificate.Resource, rep *appraise.Report, why, replaces string) error {
	ls := sha256.Sum256(leaf.Raw)
	b.mu.Lock()
	gs := sha256.Sum256(b.genesis)
	b.mu.Unlock()
	blobs := maps.Clone(rep.Blobs)
	chain := record.SHA256Hex(res.Certificate)
	blobs[chain] = res.Certificate
	p := record.Issuance{
		Broker: b.cfg.Name, Release: b.cfg.Release, Genesis: hex.EncodeToString(gs[:]), Slot: slot,
		Names: leaf.DNSNames, Directory: a.Directory, Account: a.URL, Issuer: leaf.Issuer.String(),
		Serial: leaf.SerialNumber.Text(16), NotBefore: leaf.NotBefore.UTC(), NotAfter: leaf.NotAfter.UTC(),
		LeafSHA256: hex.EncodeToString(ls[:]), ChainSHA256: chain, Reason: why, Replaces: replaces,
		Accepted: b.cfg.Accepted, Appraisal: rep, Time: time.Now().UTC(),
	}
	st, err := record.New(record.IssuanceType, p,
		record.SHA256Subject("vpc-slot/"+slot+"/tls-key", rep.SPKISHA256),
		record.SHA256Subject("vpc-slot/"+slot+"/certificate", p.LeafSHA256))
	if err != nil {
		return err
	}
	return b.keep(ctx, st, blobs)
}

func firstCert(p []byte) (*x509.Certificate, error) {
	blk, _ := pem.Decode(p)
	if blk == nil {
		return nil, errors.New("CA answer has no certificate")
	}
	return x509.ParseCertificate(blk.Bytes)
}

var _ crypto.Signer = (*ecdsa.PrivateKey)(nil)
