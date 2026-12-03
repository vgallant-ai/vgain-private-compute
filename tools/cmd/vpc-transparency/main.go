// vpc-transparency is the attestation log's host-side publisher.
// Brokers sign their records inside their enclaves and push
// them, with every blob they name, to Valkey. This tool runs outside any
// enclave and is not trusted for anything a verifier relies on: it only
// carries what the enclaves signed. For each record it
//
//  1. checks it (record.CheckGenesis / CheckIssuance: the enclave key's
//     signature, the quote through go-tdx-guest and Intel PCS, every blob
//     present with its SHA-256), so nothing unverifiable is logged;
//  2. writes the blobs and the envelope to the evidence store;
//  3. logs it to the public Rekor the Sigstore signing config names (v2: a
//     hashedrekord over the DSSE PAE; v1: a dsse entry) with an RFC 3161
//     timestamp, writes the Sigstore bundle, checks the bundle
//     back (inclusion proof, checkpoint, timestamp, signature);
//  4. adds it to index.json.
//
// It also serves the store read-only (-serve) for transparency.vgallant.ai.
//
//	VPC_VALKEY_PASSWORD=… vpc-transparency -valkey <valkey-host>:6379 -store /srv/vpc/transparency [-staging] [-once]
//	vpc-transparency -store /srv/vpc/transparency -serve 127.0.0.1:8460
package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io/fs"
	"log/slog"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"slices"
	"sort"
	"strings"
	"syscall"
	"time"

	"github.com/redis/go-redis/v9"
	"github.com/secure-systems-lab/go-securesystemslib/dsse"
	protobundle "github.com/sigstore/protobuf-specs/gen/pb-go/bundle/v1"
	"github.com/sigstore/sigstore-go/pkg/bundle"
	"google.golang.org/protobuf/encoding/protojson"

	"github.com/vgallant-ai/vgain-private-compute/internal/appraise"
	"github.com/vgallant-ai/vgain-private-compute/internal/record"
	"github.com/vgallant-ai/vgain-private-compute/tools/internal/store"
	"github.com/vgallant-ai/vgain-private-compute/tools/internal/tlog"
)

func main() {
	valkey := flag.String("valkey", "", "Valkey host:port the brokers push to (password: VPC_VALKEY_PASSWORD)")
	dir := flag.String("store", "/srv/vpc/transparency", "evidence store directory")
	staging := flag.Bool("staging", false, "log to Sigstore's staging instance (tests)")
	once := flag.Bool("once", false, "one pass, then exit (non-zero if anything was refused or failed)")
	every := flag.Duration("every", time.Minute, "time between passes")
	serve := flag.String("serve", "", "serve the store read-only on this address instead")
	flag.Parse()
	log := slog.New(slog.NewJSONHandler(os.Stderr, nil))
	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGTERM, syscall.SIGINT)
	defer stop()
	if *serve != "" {
		if err := serveStore(ctx, *serve, *dir); err != nil {
			log.Error("serve", "err", err)
			os.Exit(1)
		}
		return
	}
	if *valkey == "" {
		fmt.Fprintln(os.Stderr, "-valkey is required")
		os.Exit(2)
	}
	p := &publisher{log: log, dir: store.Dir(*dir), getter: &appraise.Cache{}, refused: map[string]string{}, test: map[string]bool{},
		rdb: redis.NewClient(&redis.Options{Addr: *valkey, Password: os.Getenv("VPC_VALKEY_PASSWORD")})}
	var err error
	if p.sig, err = tlog.Discover(*staging, filepath.Join(*dir, ".tuf")); err != nil {
		log.Error("sigstore", "err", err)
		os.Exit(1)
	}
	if p.sig.Rekor == "" {
		log.Error("sigstore", "err", p.sig.ServicesErr)
		os.Exit(1)
	}
	log.Info("sigstore", "staging", *staging, "rekor", p.sig.Rekor, "rekor_api", p.sig.RekorVersion, "tsa", p.sig.TSA)
	for {
		n, bad, err := p.pass(ctx)
		if err != nil {
			log.Error("pass", "err", err)
		}
		if *once {
			fmt.Printf("published %d, refused or failed %d\n", n, bad)
			if err != nil || bad > 0 {
				os.Exit(1)
			}
			return
		}
		select {
		case <-ctx.Done():
			return
		case <-time.After(*every):
		}
	}
}

// productionCAs are the ACME directories whose brokers' records go to the
// public log; a broker on any other (a CA's staging environment) is a test.
var productionCAs = []string{
	"https://acme-v02.api.letsencrypt.org/directory",
	"https://dv.acme-v02.api.pki.goog/directory",
}

type publisher struct {
	log     *slog.Logger
	dir     store.Dir
	rdb     *redis.Client
	sig     *tlog.Sigstore
	getter  *appraise.Cache
	gens    map[string]*record.CheckedGenesis // statement SHA-256 → checked genesis
	refused map[string]string                 // record SHA-256 → why (logged once)
	// test holds the records a production publisher leaves to a staging
	// one (a broker on a CA's staging environment, and its issuances), by
	// record SHA-256 and by genesis statement SHA-256. A record is named by
	// its hash, so the classification never goes stale.
	test map[string]bool
}

// errTestCA marks a record that belongs to a test broker: expected, not a
// failure, so a production publisher skips it.
var errTestCA = errors.New("test broker")

type pending struct {
	sha string
	raw []byte
	env *dsse.Envelope
	st  *record.Statement
}

// pass publishes every record in Valkey that the index does not have yet:
// genesis records first, so issuance records find their key.
func (p *publisher) pass(ctx context.Context) (int, int, error) {
	ix, err := store.ReadIndex(p.dir)
	if err != nil {
		return 0, 0, err
	}
	if p.sig.Rekor != ix.Rekor && ix.Rekor != "" {
		p.log.Info("rekor shard changed", "was", ix.Rekor, "now", p.sig.Rekor)
	}
	if p.gens == nil {
		fixed, err := p.repair(ctx, ix)
		if err != nil {
			return 0, 0, err
		}
		if err := p.loadGenesis(ctx, ix); err != nil {
			return 0, 0, err
		}
		p.recheck(ctx, ix, fixed)
	}
	all, err := p.rdb.HGetAll(ctx, record.RecordsKey).Result()
	if err != nil {
		return 0, 0, fmt.Errorf("valkey: %w", err)
	}
	done := map[string]bool{}
	for _, e := range ix.Records {
		done[e.SHA256] = true
	}
	var todo []pending
	bad := 0
	for sha, v := range all {
		if done[sha] {
			continue
		}
		if record.SHA256Hex([]byte(v)) != sha {
			p.refuse(sha, "Valkey key is not the envelope's SHA-256")
			bad++
			continue
		}
		var env dsse.Envelope
		if err := json.Unmarshal([]byte(v), &env); err != nil {
			p.refuse(sha, "not a DSSE envelope")
			bad++
			continue
		}
		st, err := record.Open(&env)
		if err != nil {
			p.refuse(sha, err.Error())
			bad++
			continue
		}
		todo = append(todo, pending{sha: sha, raw: []byte(v), env: &env, st: st})
	}
	sort.Slice(todo, func(i, j int) bool {
		gi, gj := todo[i].st.PredicateType == record.GenesisType, todo[j].st.PredicateType == record.GenesisType
		if gi != gj {
			return gi
		}
		return todo[i].sha < todo[j].sha
	})
	n := 0
	for _, t := range todo {
		if p.test[t.sha] {
			continue
		}
		e, err := p.publish(ctx, t)
		if errors.Is(err, errTestCA) {
			p.test[t.sha] = true
			p.log.Info("record left to a staging publisher", "record", t.sha, "why", err.Error())
			continue
		}
		if err != nil {
			p.refuse(t.sha, err.Error())
			bad++
			continue
		}
		ix.Records = append(ix.Records, *e)
		ix.Rekor, ix.Updated = p.sig.Rekor, time.Now().UTC()
		b, _ := json.MarshalIndent(ix, "", " ")
		if err := p.dir.Put("index.json", b); err != nil {
			return n, bad, err
		}
		delete(p.refused, t.sha)
		n++
		p.log.Info("record published", "record", t.sha, "type", e.Type, "broker", e.Broker, "slot", e.Slot, "serial", e.Serial, "rekor_log_index", e.LogIndex)
	}
	return n, bad, nil
}

func (p *publisher) refuse(sha, why string) {
	if p.refused[sha] != why {
		p.log.Warn("record not published", "record", sha, "why", why)
		p.refused[sha] = why
	}
}

// loadGenesis re-checks the genesis records already published (from the
// store, at their record time) so issuance records can find their key.
func (p *publisher) loadGenesis(ctx context.Context, ix *store.Index) error {
	p.gens = map[string]*record.CheckedGenesis{}
	for _, e := range ix.Records {
		if e.Type != "genesis" {
			continue
		}
		env, err := envelope(p.dir, e.SHA256)
		if err != nil {
			return err
		}
		g, err := record.CheckGenesis(ctx, env, func(h string) ([]byte, error) { return store.Blob(p.dir, h) }, p.getter, e.Time)
		if err != nil {
			return fmt.Errorf("published genesis %s no longer checks: %w", e.SHA256, err)
		}
		p.gens[e.StatementSHA256] = g
	}
	return nil
}

// loggedBundle reads a bundle an earlier pass logged (nil if none).
func (p *publisher) loggedBundle(name string) (*protobundle.Bundle, error) {
	js, err := p.dir.Get(name)
	if errors.Is(err, fs.ErrNotExist) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	var pb protobundle.Bundle
	if err := protojson.Unmarshal(js, &pb); err != nil {
		return nil, fmt.Errorf("%s: %w", name, err)
	}
	return &pb, nil
}

func envelope(r store.Reader, sha string) (*dsse.Envelope, error) {
	b, err := store.Blob(r, sha)
	if err != nil {
		return nil, err
	}
	var env dsse.Envelope
	return &env, json.Unmarshal(b, &env)
}

func (p *publisher) valkeyBlob(ctx context.Context) record.Blobs {
	return func(h string) ([]byte, error) {
		b, err := p.rdb.Get(ctx, record.BlobKey+h).Bytes()
		if errors.Is(err, redis.Nil) {
			return nil, errors.New("not in Valkey")
		}
		return b, err
	}
}

func (p *publisher) publish(ctx context.Context, t pending) (*store.Entry, error) {
	blobs := p.valkeyBlob(ctx)
	e := &store.Entry{SHA256: t.sha, KeyID: t.env.Signatures[0].KeyID, Bundle: "bundles/" + t.sha + ".json"}
	var keyPEM []byte
	var g *record.CheckedGenesis
	var names []string // blobs to store
	switch t.st.PredicateType {
	case record.GenesisType:
		var err error
		if g, err = record.CheckGenesis(ctx, t.env, blobs, p.getter, time.Time{}); err != nil {
			return nil, err
		}
		if !p.sig.Staging {
			for _, a := range g.Broker.Accounts {
				if !slices.Contains(productionCAs, a.Directory) {
					p.test[g.Pred.StatementSHA256] = true
					return nil, fmt.Errorf("%w: its broker uses the test CA %s; its records go to a staging publisher (-staging), not the public log", errTestCA, a.Directory)
				}
			}
		}
		e.Type, e.Broker, e.Release, e.Time = "genesis", g.Pred.Broker, g.Pred.Release, g.Broker.Created
		e.StatementSHA256, e.MRConfigID = g.Pred.StatementSHA256, g.Measurements.MRConfigID
		names = append(record.Referenced(g.Pred.Appraisal), g.Pred.StatementSHA256)
	case record.IssuanceType:
		var hint struct {
			Genesis string `json:"genesis_statement_sha256"`
		}
		_ = json.Unmarshal(t.st.Predicate, &hint)
		if p.test[hint.Genesis] {
			return nil, fmt.Errorf("%w: its broker's genesis names a test CA", errTestCA)
		}
		if g = p.gens[hint.Genesis]; g == nil {
			return nil, errors.New("its broker's genesis record is not published (yet)")
		}
		c, err := record.CheckIssuance(ctx, t.env, g, blobs, p.getter, time.Time{})
		if err != nil {
			return nil, err
		}
		e.Type, e.Broker, e.Release, e.Time = "issuance", c.Pred.Broker, c.Pred.Release, c.Pred.Time
		e.Genesis, e.Slot, e.Serial, e.SPKISHA256, e.LeafSHA256 = c.Pred.Genesis, c.Pred.Slot, c.Pred.Serial, c.SPKISHA256, c.Pred.LeafSHA256
		e.Names, e.NotAfter = slices.Clone(c.Pred.Names), c.Pred.NotAfter
		names = append(record.Referenced(c.Pred.Appraisal), c.Pred.ChainSHA256)
	default:
		return nil, fmt.Errorf("unknown record type %q", t.st.PredicateType)
	}
	keyPEM = g.KeyPEM
	// 2. Evidence first, so a logged record never points at missing blobs.
	for _, h := range names {
		b, err := blobs(h)
		if err != nil {
			return nil, err
		}
		if _, err := p.dir.PutBlob(b); err != nil {
			return nil, err
		}
	}
	if _, err := p.dir.PutBlob(t.raw); err != nil {
		return nil, err
	}
	// 3. Rekor, then check what came back. The bundle is written as soon as
	// Rekor answers, before the check: Rekor v2 answers a second upload of
	// the same entry with 409 and no way to fetch the first (sigstore-go
	// leaves that 409 unhandled; v1 returns the existing entry), and the
	// enclave's signature cannot be made again. A bundle already in the store
	// from an earlier pass is checked instead of logging again; one that is
	// not indexed yet is served but referenced by nothing.
	pb, err := p.loggedBundle(e.Bundle)
	if err != nil {
		return nil, err
	}
	if pb == nil {
		if pb, err = tlog.NewBundle(t.env); err != nil {
			return nil, err
		}
		if err := p.sig.Log(ctx, pb, keyPEM); err != nil {
			return nil, err
		}
		js, err := protojson.MarshalOptions{Multiline: true}.Marshal(pb)
		if err != nil {
			return nil, err
		}
		if err := p.dir.Put(e.Bundle, js); err != nil {
			return nil, err
		}
	}
	b, err := bundle.NewBundle(pb)
	if err != nil {
		return nil, err
	}
	if _, err := p.sig.Verify(b, e.KeyID, g.Key); err != nil {
		return nil, fmt.Errorf("the logged bundle (%s) does not verify: %w", e.Bundle, err)
	}
	if tl := pb.GetVerificationMaterial().GetTlogEntries(); len(tl) == 1 {
		e.LogIndex = tl[0].GetLogIndex()
	}
	if t.st.PredicateType == record.GenesisType {
		p.gens[g.Pred.StatementSHA256] = g
	}
	return e, nil
}

// serveStore serves index.json, sha256/<hex> and bundles/<hex>.json, nothing
// else, with CORS open so browser tools can fetch.
func serveStore(ctx context.Context, addr, dir string) error {
	d := store.Dir(dir)
	h := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodGet && r.Method != http.MethodHead {
			http.Error(w, "method not allowed", 405)
			return
		}
		p := strings.TrimPrefix(r.URL.Path, "/")
		if p == "" {
			p = "index.json"
		}
		b, err := d.Get(p)
		if err != nil {
			http.NotFound(w, r)
			return
		}
		w.Header().Set("Access-Control-Allow-Origin", "*")
		w.Header().Set("X-Content-Type-Options", "nosniff")
		switch {
		case strings.HasSuffix(p, ".json"):
			w.Header().Set("Content-Type", "application/json")
			w.Header().Set("Cache-Control", "no-cache")
		default:
			w.Header().Set("Content-Type", "application/octet-stream")
			w.Header().Set("Cache-Control", "public, max-age=31536000, immutable")
		}
		if p == "index.json" {
			w.Header().Set("Cache-Control", "public, max-age=60")
		}
		w.Write(b)
	})
	srv := &http.Server{Addr: addr, Handler: h, ReadHeaderTimeout: 10 * time.Second}
	go func() { <-ctx.Done(); srv.Close() }()
	if err := srv.ListenAndServe(); err != nil && ctx.Err() == nil {
		return err
	}
	return nil
}
