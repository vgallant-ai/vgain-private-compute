// vpc-term is the VGAIN Private Compute enclave terminator.
//
// One per GPU enclave. It holds the TLS key in enclave memory, answers
// attestation bound to that key, checks customer keys against the signed key
// list, runs the 512K context limit and the GPU waiting line, passes requests
// home when they land on the other GPU, and forwards to vLLM on 127.0.0.1.
// It also serves the New Key and Playground pages, and supervises vLLM as a
// child process so the container has one entry point.
//
// All settings come from the container spec (environment), which the agent
// policy pins and initdata measures into MRCONFIGID.
package main

import (
	"bytes"
	"context"
	"crypto/ed25519"
	"crypto/mldsa"
	"crypto/rand"
	"crypto/sha256"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net"
	"net/http"
	"os"
	"os/exec"
	"os/signal"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"time"

	"github.com/google/go-tdx-guest/verify/trust"
	"github.com/redis/go-redis/v9"

	"github.com/vgallant-ai/vgain-private-compute/internal/air"
	"github.com/vgallant-ai/vgain-private-compute/internal/appraise"
	"github.com/vgallant-ai/vgain-private-compute/internal/clockcheck"
	"github.com/vgallant-ai/vgain-private-compute/internal/evidence"
	"github.com/vgallant-ai/vgain-private-compute/internal/gpuline"
	"github.com/vgallant-ai/vgain-private-compute/internal/home"
	"github.com/vgallant-ai/vgain-private-compute/internal/httpx"
	"github.com/vgallant-ai/vgain-private-compute/internal/keylist"
	"github.com/vgallant-ai/vgain-private-compute/internal/limits"
	"github.com/vgallant-ai/vgain-private-compute/internal/logsink"
	"github.com/vgallant-ai/vgain-private-compute/internal/proxy"
	"github.com/vgallant-ai/vgain-private-compute/internal/tlsid"
	"github.com/vgallant-ai/vgain-private-compute/internal/upstream"
	"github.com/vgallant-ai/vgain-private-compute/internal/web"
)

// keylistSkew is how much older than this process a key list may be. The
// console signs a fresh list every minute, so after a restart only lists
// issued since about the start are taken: an older list (perhaps from
// before a key was revoked) cannot be replayed into a fresh enclave.
const keylistSkew = 2 * time.Minute

const (
	keylistKey  = "vpc:keylist"
	usageStream = "vpc:usage"
	publicModel = "muse-glimmer-1.5"
	// modelOwner is /v1/models owned_by: the organisation that publishes the
	// weights (Muse Glimmer 1.5 is Meta's, Apache-2.0).
	modelOwner = "meta"
	// defaultEffort is the reasoning effort a request gets when it picks
	// none (also the model's own default).
	defaultEffort = "xhigh"
)

type config struct {
	Slot, Domain, Listen, PodIP string
	Slots                       []string
	Valkey, ValkeyPassword      string
	KeylistPub                  ed25519.PublicKey
	Engine, AA                  string
	GPUHelper, EngineCmd        []string
	Release                     string
	Capacity                    int64
	MaxRunning                  int
	ModelCreated                int64
	// AIR receipts: the model weights disk's dm-verity root hash (the
	// measured VPC_MAIN_ROOTHASH; nil = receipts off), its version text and
	// the security mode ("production" only for the production replicas).
	ModelHash    []byte
	ModelVersion string
	SecurityMode string
}

func env(k, def string) string {
	if v, ok := os.LookupEnv(k); ok && v != "" {
		return v
	}
	return def
}

func envInt(k string, def int64) int64 {
	if v := os.Getenv(k); v != "" {
		if n, err := strconv.ParseInt(v, 10, 64); err == nil {
			return n
		}
	}
	return def
}

// slotName maps a StatefulSet pod name ("vpc-slot-1") to its slot ("r01").
func slotName(pod string) (string, error) {
	i := strings.LastIndexByte(pod, '-')
	n, err := strconv.Atoi(pod[i+1:])
	if i < 0 || err != nil || n < 0 || n > 99 {
		return "", fmt.Errorf("pod name %q has no ordinal", pod)
	}
	return fmt.Sprintf("r%02d", n), nil
}

func load() (*config, error) {
	c := &config{
		Domain:         env("VPC_DOMAIN", "api.private.vgallant.ai"),
		Listen:         env("VPC_LISTEN", ":8443"),
		PodIP:          os.Getenv("VPC_POD_IP"),
		Slots:          strings.Split(env("VPC_SLOTS", "r00,r01"), ","),
		Valkey:         env("VPC_VALKEY", "valkey.vpc.svc.cluster.local:6379"),
		ValkeyPassword: os.Getenv("VPC_VALKEY_PASSWORD"),
		Engine:         env("VPC_ENGINE", "http://127.0.0.1:8000"),
		AA:             env("VPC_AA", "http://127.0.0.1:8006"),
		GPUHelper:      strings.Fields(os.Getenv("VPC_GPU_HELPER")),
		EngineCmd:      strings.Fields(os.Getenv("VPC_ENGINE_CMD")),
		Release:        env("VPC_RELEASE", "dev"),
		Capacity:       envInt("VPC_CAPACITY", 0),
		MaxRunning:     int(envInt("VPC_MAX_RUNNING", 32)),
		ModelCreated:   envInt("VPC_MODEL_CREATED", 1764633600),
		ModelVersion:   env("VPC_MODEL_VERSION", "unversioned"),
		SecurityMode:   env("VPC_SECURITY_MODE", air.ModeEvaluation),
	}
	if c.SecurityMode != air.ModeProduction && c.SecurityMode != air.ModeEvaluation {
		return nil, errors.New("VPC_SECURITY_MODE must be production or evaluation")
	}
	if v := os.Getenv("VPC_MAIN_ROOTHASH"); v != "" {
		h, err := hex.DecodeString(v)
		if err != nil || len(h) != 32 {
			return nil, errors.New("VPC_MAIN_ROOTHASH must be 64 hex characters")
		}
		c.ModelHash = h
	}
	// The Valkey password comes from a mounted Secret file, so it is not
	// pinned in the agent policy (and so not published with initdata).
	// Valkey holds nothing the enclave trusts: the key list is signed and
	// peers are attested.
	if f := os.Getenv("VPC_VALKEY_PASSWORD_FILE"); f != "" {
		b, err := os.ReadFile(f)
		if err != nil {
			return nil, fmt.Errorf("valkey password file: %w", err)
		}
		c.ValkeyPassword = strings.TrimSpace(string(b))
	}
	c.Slot = os.Getenv("VPC_SLOT")
	if c.Slot == "" {
		s, err := slotName(env("VPC_POD_NAME", "vpc-slot-0"))
		if err != nil {
			return nil, err
		}
		c.Slot = s
	}
	pub, err := base64.StdEncoding.DecodeString(os.Getenv("VPC_KEYLIST_PUB"))
	if err != nil || len(pub) != ed25519.PublicKeySize {
		return nil, errors.New("VPC_KEYLIST_PUB must be a base64 Ed25519 public key")
	}
	c.KeylistPub = pub
	return c, nil
}

type server struct {
	cfg     *config
	log     *slog.Logger
	id      *tlsid.Identity
	keys    *keylist.Store
	rdb     *redis.Client
	px      *proxy.Proxy
	src     *evidence.Source
	table   *home.Table
	clock   *clockcheck.Checker
	fwd     atomic.Pointer[home.Forwarder]
	ready   atomic.Bool
	usage   chan proxy.Row
	anonRL  *buckets // keyless callers, per source address
	keyRL   sync.Map // subscription → *bucket
	release map[string]any
	airKey  ed25519.PrivateKey     // AIR receipt key, made in enclave memory
	airPQ   *mldsa.PrivateKey      // its ML-DSA-65 countersignature key, likewise
	airDoc  atomic.Pointer[[]byte] // GET /v1/air/attestation answer once the key is attested
	airHash string                 // its attestation_doc_hash, hex
}

// airDocKey holds an enclave's receipt document in Valkey under its
// attestation_doc_hash, so any enclave can hand out the document of the one
// that signed a receipt (a passed-on request is answered by its home
// enclave). Valkey is not trusted with it: the document verifies on its own.
const (
	airDocKey = "vpc:air:doc:"
	airDocTTL = 7 * 24 * time.Hour
)

func main() {
	// First, before any output: fds 1 and 2 become a pipe this process drains
	// itself, because nothing outside the enclave may (logsink package doc).
	if _, err := logsink.Capture(logsink.DefaultMax); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	log := slog.New(slog.NewJSONHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelInfo}))
	cfg, err := load()
	if err != nil {
		log.Error("config", "err", err)
		os.Exit(2)
	}
	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGTERM, syscall.SIGINT)
	defer stop()

	names := []string{cfg.Domain, cfg.Slot + "." + cfg.Domain}
	id, err := tlsid.New(names)
	if err != nil {
		log.Error("tls key", "err", err)
		os.Exit(1)
	}
	// Only chains from these CA roots are installed (VPC_CA_ROOTS: "public",
	// or "public,staging" for test deployments; measured with the spec).
	if id.Roots, err = tlsid.Roots(os.Getenv("VPC_CA_ROOTS")); err != nil {
		log.Error("ca roots", "err", err)
		os.Exit(2)
	}
	k := id.SPKIHash()
	log.Info("tls key made in enclave memory", "spki_sha256", hex.EncodeToString(k[:]), "names", names, "slot", cfg.Slot)

	_, airKey, err := ed25519.GenerateKey(rand.Reader)
	if err != nil {
		log.Error("air key", "err", err)
		os.Exit(1)
	}
	airPQ, err := mldsa.GenerateKey(mldsa.MLDSA65())
	if err != nil {
		log.Error("air pq key", "err", err)
		os.Exit(1)
	}

	rdb := redis.NewClient(&redis.Options{Addr: cfg.Valkey, Password: cfg.ValkeyPassword,
		DialTimeout: 2 * time.Second, ReadTimeout: 2 * time.Second, WriteTimeout: 2 * time.Second})
	line := gpuline.New(gpuline.Config{Capacity: cfg.Capacity, MaxRunning: cfg.MaxRunning})
	pubHash := sha256.Sum256(cfg.KeylistPub)
	s := &server{
		cfg: cfg, log: log, id: id, rdb: rdb, airKey: airKey, airPQ: airPQ,
		keys:   keylist.NewStore(cfg.KeylistPub, time.Now().Add(-keylistSkew)),
		src:    &evidence.Source{AAURL: cfg.AA, GPUHelper: cfg.GPUHelper, HC: &http.Client{Timeout: 60 * time.Second}},
		usage:  make(chan proxy.Row, 4096),
		anonRL: &buckets{rate: 2, burst: 20, max: 4096},
		release: map[string]any{
			"name":                  cfg.Release,
			"slot":                  cfg.Slot,
			"model":                 publicModel,
			"keylist_signer_sha256": hex.EncodeToString(pubHash[:]),
		},
	}
	if proxy.EffortLevel(defaultEffort) == "" {
		log.Error("bad default reasoning effort", "effort", defaultEffort)
		os.Exit(1)
	}
	s.px = &proxy.Proxy{
		Eng:  &upstream.Engine{BaseURL: cfg.Engine, HC: &http.Client{Transport: &http.Transport{MaxIdleConnsPerHost: 256, IdleConnTimeout: 90 * time.Second}}},
		Lim:  limits.New(rdb),
		Line: line, Slot: cfg.Slot,
		Report:       func(r proxy.Row) { s.report(r) },
		PublicModel:  publicModel,
		Aliases:      map[string]bool{"meta-models/Muse-Glimmer-1.5-30B": true, "meta-models/muse-glimmer-1.5-30b": true},
		OwnedBy:      modelOwner,
		ModelCreated: cfg.ModelCreated,
		MaxBody:      32 << 20,
		Budget:       524288, MaxOutput: 65536, QueueWait: 60 * time.Second, ImageTokens: 4096,
		Effort:  proxy.EffortLevel(defaultEffort),
		GPUWait: 5 * time.Minute, HopGPUWait: 60 * time.Second, KeepAlive: 15 * time.Second,
		Log: log,
	}
	s.table = &home.Table{RDB: rdb, Self: cfg.Slot, Addr: net.JoinHostPort(cfg.PodIP, portOf(cfg.Listen)),
		Slots: cfg.Slots, Busy: line.Busy, Log: log}

	// The replica also sets its clock from the time servers: the host sets a
	// TD's clock at boot, and large TDs have started over a minute off.
	s.clock = &clockcheck.Checker{Servers: strings.Fields(os.Getenv("VPC_NTS_SERVERS")), Step: clockcheck.StepClock, Log: log}
	go s.clock.Run(ctx)
	if len(cfg.EngineCmd) > 0 {
		go s.superviseEngine(ctx, stop)
	}
	go s.watchEngine(ctx)
	go s.pollKeylist(ctx)
	go s.drainUsage(ctx)
	go (&home.LineSync{RDB: rdb, Self: cfg.Slot, Waiting: line.Waiting, SetRanks: line.SetRanks, Log: log}).Run(ctx)
	go s.initForwarder(ctx)

	srv := &http.Server{
		Addr: cfg.Listen, Handler: s.routes(), TLSConfig: id.PublicServerConfig(),
		ReadHeaderTimeout: 10 * time.Second, IdleTimeout: 120 * time.Second,
		ErrorLog: slog.NewLogLogger(log.Handler(), slog.LevelWarn),
	}
	go func() {
		<-ctx.Done()
		sc, cancel := context.WithTimeout(context.Background(), 20*time.Second)
		defer cancel()
		_ = srv.Shutdown(sc)
	}()
	log.Info("listening", "addr", cfg.Listen)
	if err := srv.ListenAndServeTLS("", ""); err != nil && !errors.Is(err, http.ErrServerClosed) {
		log.Error("serve", "err", err)
		os.Exit(1)
	}
}

func portOf(listen string) string {
	_, p, err := net.SplitHostPort(listen)
	if err != nil {
		return "8443"
	}
	return p
}

// ---- vLLM child

// superviseEngine runs vLLM (the profile's serve.sh). If it exits, the
// terminator exits too, so the pod restarts as one unit.
func (s *server) superviseEngine(ctx context.Context, stop context.CancelFunc) {
	cmd := exec.Command(s.cfg.EngineCmd[0], s.cfg.EngineCmd[1:]...)
	cmd.Stdout, cmd.Stderr = os.Stdout, os.Stderr // the logsink pipe (main): vLLM never blocks on it
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true, Pdeathsig: syscall.SIGTERM}
	if err := cmd.Start(); err != nil {
		s.log.Error("engine start", "err", err)
		os.Exit(1)
	}
	s.log.Info("engine started", "pid", cmd.Process.Pid)
	done := make(chan error, 1)
	go func() { done <- cmd.Wait() }()
	select {
	case err := <-done:
		s.log.Error("engine exited", "err", err)
		os.Exit(1)
	case <-ctx.Done():
		_ = syscall.Kill(-cmd.Process.Pid, syscall.SIGTERM)
		select {
		case <-done:
		case <-time.After(30 * time.Second):
			_ = syscall.Kill(-cmd.Process.Pid, syscall.SIGKILL)
		}
	}
}

// watchEngine marks the slot ready once vLLM answers, then heartbeats it into
// the home table.
func (s *server) watchEngine(ctx context.Context) {
	tk := time.NewTicker(5 * time.Second)
	defer tk.Stop()
	for {
		rc, cancel := context.WithTimeout(ctx, 3*time.Second)
		ok := s.px.Eng.Ready(rc)
		cancel()
		if ok {
			s.airStart(ctx)
			s.ready.Store(true)
			s.log.Info("engine ready")
			s.table.Heartbeat(ctx)
			return
		}
		select {
		case <-ctx.Done():
			return
		case <-tk.C:
		}
	}
}

// ---- AIR receipts

// airStart binds the receipt keys into an attest-v1 quote (nonce =
// air.KeyNoncePQ(Ed25519 key, ML-DSA-65 key), so REPORTDATA covers the TLS
// key and both receipt keys)
// and turns receipts on. It retries until it succeeds: the slot is not
// ready, and takes no requests, before then.
func (s *server) airStart(ctx context.Context) {
	if s.cfg.ModelHash == nil {
		s.log.Warn("AIR receipts off: no VPC_MAIN_ROOTHASH")
		return
	}
	pub := s.airKey.Public().(ed25519.PublicKey)
	nonce := air.KeyNoncePQ(pub, s.airPQ.PublicKey())
	for {
		qctx, cancel := context.WithTimeout(ctx, 90*time.Second)
		res, err := s.src.Collect(qctx, s.id.SPKI(), nonce[:], s.release, true)
		cancel()
		if err == nil {
			err = s.airEnable(ctx, pub, nonce, res)
		}
		if err == nil {
			s.log.Info("AIR receipts on", "receipt_key", hex.EncodeToString(pub))
			return
		}
		s.log.Warn("AIR receipt key not attested yet", "err", err)
		select {
		case <-ctx.Done():
			return
		case <-time.After(10 * time.Second):
		}
	}
}

func (s *server) airEnable(ctx context.Context, pub ed25519.PublicKey, nonce [32]byte, res *evidence.Result) error {
	m, err := evidence.QuoteMeasurements(res.Quote)
	if err != nil {
		return err
	}
	mode := s.cfg.SecurityMode
	if m.Debug() {
		mode = air.ModeEvaluation // the host can read a debug TD's memory
	}
	docHash := sha256.Sum256(res.Quote)
	var mh [32]byte
	copy(mh[:], s.cfg.ModelHash)
	iss, err := air.NewIssuer(s.airKey, air.Claims{
		Issuer: s.cfg.Domain, ModelID: publicModel, ModelVersion: s.cfg.ModelVersion, ModelHash: mh,
		AttestationDocHash: docHash, Measurements: air.TDX(m.MRTD, m.RTMR),
		PolicyVersion: s.cfg.Release, SecurityMode: mode,
	})
	if err != nil {
		return err
	}
	iss.SetPQ(s.airPQ)
	doc, err := json.Marshal(map[string]any{
		"format":               air.KeyLabelPQ,
		"profile":              air.Profile,
		"receipt_key":          hex.EncodeToString(pub),
		"receipt_key_pq":       hex.EncodeToString(s.airPQ.PublicKey().Bytes()),
		"receipt_key_pq_alg":   air.AlgNamePQ,
		"key_nonce":            hex.EncodeToString(nonce[:]),
		"attestation_doc_hash": hex.EncodeToString(docHash[:]),
		"issuer":               s.cfg.Domain,
		"model": map[string]any{"id": publicModel, "version": s.cfg.ModelVersion,
			"hash": hex.EncodeToString(mh[:]), "hash_source": "dm-verity root hash of the model weights disk"},
		"policy_version": s.cfg.Release,
		"security_mode":  mode,
		"attestation":    res,
	})
	if err != nil {
		return err
	}
	if bytes.ContainsAny(doc, "\r\n") {
		return errors.New("air document is not one line")
	}
	s.airHash = hex.EncodeToString(docHash[:])
	s.airDoc.Store(&doc)
	s.px.Receipts.Store(&proxy.Receipts{Issuer: iss, Doc: doc})
	go s.airPublish(ctx, s.airHash, doc)
	return nil
}

// airPublish keeps this enclave's document in Valkey while it runs, and for
// airDocTTL after.
func (s *server) airPublish(ctx context.Context, hash string, doc []byte) {
	tk := time.NewTicker(time.Hour)
	defer tk.Stop()
	for {
		wctx, cancel := context.WithTimeout(ctx, 3*time.Second)
		if err := s.rdb.Set(wctx, airDocKey+hash, doc, airDocTTL).Err(); err != nil {
			s.log.Warn("air document not published", "err", err)
		}
		cancel()
		select {
		case <-ctx.Done():
			return
		case <-tk.C:
		}
	}
}

// airAttestation answers GET /v1/air/attestation: the receipt key, the
// attest-v1 evidence (TDX quote, event log, GPU evidence) whose nonce binds
// it, and the claims every receipt of this enclave repeats. It is fixed for
// the enclave's life, so anyone may fetch it without a limit; a fresh-nonce
// check of the same enclave is GET /v1/attestation (same TLS key).
func (s *server) airAttestation(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Access-Control-Allow-Origin", "*")
	if r.Method == http.MethodOptions {
		w.Header().Set("Access-Control-Allow-Methods", "GET")
		w.WriteHeader(204)
		return
	}
	doc := s.airDoc.Load()
	if want := r.URL.Query().Get("doc"); want != "" && (doc == nil || want != s.airHash) {
		if b, err := hex.DecodeString(want); err != nil || len(b) != 32 {
			httpx.Error(w, 400, "invalid_request_error", "invalid_doc", "doc must be an attestation_doc_hash: 64 hex characters.")
			return
		}
		gctx, cancel := context.WithTimeout(r.Context(), 3*time.Second)
		b, err := s.rdb.Get(gctx, airDocKey+strings.ToLower(want)).Bytes()
		cancel()
		if err != nil {
			httpx.Error(w, 404, "invalid_request_error", "doc_not_found", "No receipt document with that attestation_doc_hash is held here.")
			return
		}
		doc = &b
	}
	if doc == nil {
		httpx.RetryAfter(w, 30*time.Second)
		httpx.Error(w, 503, "server_error", "receipts_unavailable", "This enclave is not issuing receipts yet.")
		return
	}
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("Cache-Control", "public, max-age=300")
	_, _ = w.Write(*doc)
}

// ---- key list

func (s *server) pollKeylist(ctx context.Context) {
	tk := time.NewTicker(15 * time.Second)
	defer tk.Stop()
	for {
		rc, cancel := context.WithTimeout(ctx, 3*time.Second)
		raw, err := s.rdb.Get(rc, keylistKey).Bytes()
		cancel()
		if err == nil {
			s.installKeylist(raw, "valkey")
		} else if !errors.Is(err, redis.Nil) && ctx.Err() == nil {
			s.log.Warn("key list poll", "err", err)
		}
		select {
		case <-ctx.Done():
			return
		case <-tk.C:
		}
	}
}

func (s *server) installKeylist(raw []byte, from string) (bool, error) {
	ok, err := s.keys.Install(raw)
	if err != nil {
		s.log.Warn("key list refused", "from", from, "err", err)
		return false, err
	}
	if ok {
		info, _ := s.keys.Info()
		s.log.Info("key list installed", "from", from, "version", info.Version, "keys", info.Keys, "expires_at", info.ExpiresAt)
	}
	return ok, nil
}

// ---- usage

func (s *server) report(r proxy.Row) {
	select {
	case s.usage <- r:
	default:
		s.log.Warn("usage queue full, row dropped", "request_id", r.RequestID)
	}
}

// drainUsage writes one stream entry per request: subscription, slot, token
// counts and timings. Never content.
func (s *server) drainUsage(ctx context.Context) {
	for {
		select {
		case <-ctx.Done():
			return
		case r := <-s.usage:
			b, _ := json.Marshal(r)
			wc, cancel := context.WithTimeout(context.Background(), 3*time.Second)
			err := s.rdb.XAdd(wc, &redis.XAddArgs{Stream: usageStream, MaxLen: 500000, Approx: true, Values: []any{"row", b}}).Err()
			cancel()
			if err != nil {
				s.log.Warn("usage row not written", "request_id", r.RequestID, "err", err)
			}
		}
	}
}

// ---- peer attestation

// initForwarder reads this enclave's own measurements, which a peer must
// match before requests are passed to it. Outside an enclave (no Attestation
// Agent) requests are always served locally.
func (s *server) initForwarder(ctx context.Context) {
	var zero [32]byte
	d := evidence.Digest(s.id.SPKI(), zero[:])
	for i := 0; i < 12; i++ {
		q, _, err := s.src.TDX(ctx, d)
		if err == nil {
			m, err := evidence.QuoteMeasurements(q)
			if err == nil {
				s.fwd.Store(&home.Forwarder{Self: m, Verify: verifyQuote, Log: s.log,
					StreamHeaderWait: s.px.QueueWait + s.px.HopGPUWait + 30*time.Second})
				s.log.Info("own measurements read; home passing on",
					"mrtd", hex.EncodeToString(m.MRTD)[:16], "mrconfigid", hex.EncodeToString(m.MRConfigID)[:16])
				return
			}
			s.log.Error("own quote unreadable", "err", err)
			return
		}
		s.log.Warn("own quote not available yet", "err", err)
		select {
		case <-ctx.Done():
			return
		case <-time.After(10 * time.Second):
		}
	}
	s.log.Warn("no own quote; requests are always served here")
}

// verifyQuote is the broker's own quote check: the Intel DCAP chain at the
// TCB floor, and no debug TD.
func verifyQuote(raw []byte) error {
	return appraise.VerifyQuote(raw, &trust.RetryHTTPSGetter{Timeout: 30 * time.Second, MaxRetryDelay: 5 * time.Second, Getter: &trust.SimpleHTTPSGetter{}})
}

// ---- HTTP

func (s *server) routes() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("GET /{$}", func(w http.ResponseWriter, r *http.Request) {
		http.Redirect(w, r, "/playground", http.StatusFound)
	})
	mux.Handle("GET /keys/new", web.Page("keys-new.html", true))
	mux.Handle("GET /playground", web.Page("playground.html", false))
	mux.Handle("GET /static/", web.Static())
	mux.HandleFunc("GET /healthz", s.healthz)
	mux.HandleFunc("GET /v1/attestation", s.attestation)
	mux.HandleFunc("OPTIONS /v1/attestation", s.attestation)
	mux.HandleFunc("GET /v1/air/attestation", s.airAttestation)
	mux.HandleFunc("OPTIONS /v1/air/attestation", s.airAttestation)
	mux.Handle("GET /v1/models", apiCORS(s.auth(func(w http.ResponseWriter, r *http.Request, _ proxy.Caller) { s.px.Models(w, r) })))
	mux.Handle("GET /v1/models/{model...}", apiCORS(s.auth(func(w http.ResponseWriter, r *http.Request, _ proxy.Caller) { s.px.Model(w, r) })))
	mux.Handle("POST /v1/chat/completions", apiCORS(s.auth(s.chat)))
	mux.HandleFunc("OPTIONS /v1/models", preflight)
	mux.HandleFunc("OPTIONS /v1/models/{model...}", preflight)
	mux.HandleFunc("OPTIONS /v1/chat/completions", preflight)
	mux.HandleFunc("POST /v1/internal/keylist", s.postKeylist)
	mux.HandleFunc("GET /v1/internal/csr", s.getCSR)
	mux.HandleFunc("PUT /v1/internal/cert", s.putCert)
	mux.HandleFunc("/", func(w http.ResponseWriter, r *http.Request) {
		httpx.Error(w, 404, "invalid_request_error", "not_found", "Not found.")
	})
	return secure(mux)
}

// CORS for the OpenAI-compatible API (Fetch standard), so browser-based
// clients can call it. Any origin may: the API authenticates by a bearer
// key the client sends itself, never by cookies, so a foreign page gains
// nothing it does not already hold (credentials are never allowed). This
// matches other OpenAI-compatible APIs. The answer headers a client needs
// (request id, slot, AIR receipts, retry hints) are exposed.
const corsExpose = "x-request-id, X-Vpc-Slot, AIR-Receipt, AIR-Receipt-Id, AIR-Receipt-PQ, Retry-After, retry-after-ms"

// apiCORS marks every answer of an API route readable cross-origin,
// error answers (401, 429 …) included, so a browser client sees the error.
func apiCORS(h http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Access-Control-Allow-Origin", "*")
		w.Header().Set("Access-Control-Expose-Headers", corsExpose)
		h.ServeHTTP(w, r)
	})
}

// preflight answers a CORS preflight for an API route without a key (a
// browser never sends credentials on a preflight). "*" in Allow-Headers
// does not cover Authorization, so it is named, and so are the headers
// this API's clients send, for browsers without the wildcard (Safari
// before 16.4). Max-Age 7200 s is the longest Chromium honours.
func preflight(w http.ResponseWriter, r *http.Request) {
	hd := w.Header()
	hd.Set("Access-Control-Allow-Origin", "*")
	hd.Set("Access-Control-Allow-Methods", "GET, POST")
	hd.Set("Access-Control-Allow-Headers", "Authorization, Content-Type, AIR-Attestation, *")
	hd.Set("Access-Control-Max-Age", "7200")
	w.WriteHeader(http.StatusNoContent)
}

// secure adds the headers every answer carries.
func secure(h http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hd := w.Header()
		hd.Set("X-Content-Type-Options", "nosniff")
		hd.Set("Referrer-Policy", "no-referrer")
		hd.Set("Strict-Transport-Security", "max-age=31536000")
		if strings.HasPrefix(r.URL.Path, "/v1/") {
			hd.Set("Cache-Control", "no-store")
		}
		h.ServeHTTP(w, r)
	})
}

func (s *server) healthz(w http.ResponseWriter, r *http.Request) {
	info, has := s.keys.Info()
	st := 200
	if !s.ready.Load() || !s.clock.OK() {
		st = 503
	}
	httpx.JSON(w, st, map[string]any{"slot": s.cfg.Slot, "engine_ready": s.ready.Load(), "keylist": has,
		"keylist_version": info.Version, "ca_signed": s.id.CASigned(), "clock": s.clock.Last()})
}

func presentedKey(r *http.Request) string {
	if a := r.Header.Get("Authorization"); len(a) > 7 && strings.EqualFold(a[:7], "bearer ") {
		return strings.TrimSpace(a[7:])
	}
	return strings.TrimSpace(r.Header.Get("X-Api-Key"))
}

// auth checks the presented key against the signed key list.
func (s *server) auth(next func(http.ResponseWriter, *http.Request, proxy.Caller)) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		key := presentedKey(r)
		if key == "" {
			httpx.Error(w, 401, "invalid_request_error", "invalid_api_key", "No API key was sent. Send it as \"Authorization: Bearer sk-ci-...\".")
			return
		}
		e, st := s.keys.Lookup(key)
		switch st {
		case keylist.OK:
			next(w, r, proxy.Caller{Sub: e.Sub, Plan: e.Plan, Salt: proxy.CacheSalt(key), Arrived: time.Now()})
		case keylist.NoList, keylist.ListExpired:
			httpx.RetryAfter(w, 15*time.Second)
			httpx.Error(w, 503, "server_error", "keys_unavailable", "This server can't check keys right now. Try again shortly.")
		case keylist.Unpaid:
			httpx.Error(w, 401, "invalid_request_error", "invalid_api_key", "This key's subscription is not active. Check billing in the console.")
		case keylist.KeyExpired:
			httpx.Error(w, 401, "invalid_request_error", "invalid_api_key", "This key has expired. Use the subscription's current key.")
		default:
			httpx.Error(w, 401, "invalid_request_error", "invalid_api_key", "This API key is not recognised.")
		}
	}
}

// chat serves a chat completion here, or passes it to the subscription's
// home enclave.
func (s *server) chat(w http.ResponseWriter, r *http.Request, c proxy.Caller) {
	if !s.ready.Load() {
		httpx.RetryAfter(w, 30*time.Second)
		httpx.Error(w, 503, "server_error", "model_loading", "The model is still loading. Try again shortly.")
		return
	}
	// Key-list expiry and peer attestation judge time by this clock.
	if !s.clock.OK() {
		httpx.RetryAfter(w, 30*time.Second)
		httpx.Error(w, 503, "server_error", "clock_unverified", "The service could not verify its clock yet. Try again shortly.")
		return
	}
	raw, err := io.ReadAll(http.MaxBytesReader(w, r.Body, s.px.MaxBody))
	if err != nil {
		httpx.Error(w, 413, "invalid_request_error", "request_too_large", "Request body is too large.")
		return
	}
	if fwd := s.fwd.Load(); fwd != nil && r.Header.Get(home.HopHeader) == "" {
		hctx, cancel := context.WithTimeout(r.Context(), 2*time.Second)
		h, live, err := s.table.Home(hctx, c.Sub)
		cancel()
		switch {
		case err != nil:
			s.log.Warn("home table unavailable, serving here", "err", err)
		case h != "" && h != s.cfg.Slot:
			if sl, ok := live[h]; ok && !sl.Busy && sl.Addr != "" {
				if fwd.Pass(w, r, raw, sl.Addr, s.cfg.Slot) {
					return
				}
			}
		}
	}
	// A customer can set the hop header too; it only shortens their own wait.
	c.Hop = r.Header.Get(home.HopHeader) != ""
	w.Header().Set("X-Vpc-Slot", s.cfg.Slot)
	r.Body = io.NopCloser(bytes.NewReader(raw))
	s.px.ChatCompletions(w, r, c)
}

// attestation answers GET /v1/attestation?nonce=<64 hex>[&gpu=0]. Anyone may
// ask (customers' checkers, monitors, the brokers, peer enclaves). Keyless
// callers are limited per source address: the internet arrives through the
// host's TCP relay and shares one limit, while the brokers and the peer
// enclave call from their own pod addresses and keep their own. A request
// with a valid key is limited per subscription instead.
func (s *server) attestation(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Access-Control-Allow-Origin", "*")
	if r.Method == http.MethodOptions {
		w.Header().Set("Access-Control-Allow-Methods", "GET")
		w.Header().Set("Access-Control-Allow-Headers", "Authorization")
		w.WriteHeader(204)
		return
	}
	// Cheap checks first, so a malformed request spends no allowance.
	nonce, err := hex.DecodeString(r.URL.Query().Get("nonce"))
	if err != nil || len(nonce) != 32 {
		httpx.Error(w, 400, "invalid_request_error", "invalid_nonce", "Send a fresh random nonce of 32 bytes as 64 hex characters: ?nonce=...")
		return
	}
	var rl *bucket
	if key := presentedKey(r); key != "" {
		if e, st := s.keys.Lookup(key); st == keylist.OK {
			b, _ := s.keyRL.LoadOrStore(e.Sub, newBucket(1, 10))
			rl = b.(*bucket)
		}
	}
	if rl == nil {
		rl = s.anonRL.get(sourceAddr(r))
	}
	if !rl.take() {
		httpx.RetryAfter(w, 2*time.Second)
		httpx.Error(w, 429, "rate_limit_error", "rate_limited", "Too many attestation requests. Try again in a few seconds.")
		return
	}
	gpu := r.URL.Query().Get("gpu") != "0"
	ctx, cancel := context.WithTimeout(r.Context(), 60*time.Second)
	defer cancel()
	res, err := s.src.Collect(ctx, s.id.SPKI(), nonce, s.release, gpu)
	if err != nil {
		s.log.Warn("attestation failed", "err", err)
		httpx.Error(w, 503, "server_error", "attestation_unavailable", "Evidence could not be produced right now.")
		return
	}
	httpx.JSON(w, 200, res)
}

func (s *server) postKeylist(w http.ResponseWriter, r *http.Request) {
	raw, err := io.ReadAll(http.MaxBytesReader(w, r.Body, 8<<20))
	if err != nil {
		httpx.Error(w, 413, "invalid_request_error", "request_too_large", "Key list too large.")
		return
	}
	ok, err := s.installKeylist(raw, "post")
	switch {
	case errors.Is(err, keylist.ErrRollback):
		httpx.Error(w, 409, "invalid_request_error", "keylist_rollback", err.Error())
	case errors.Is(err, keylist.ErrExpired):
		httpx.Error(w, 400, "invalid_request_error", "keylist_expired", err.Error())
	case err != nil:
		httpx.Error(w, 400, "invalid_request_error", "keylist_invalid", err.Error())
	default:
		info, _ := s.keys.Info()
		httpx.JSON(w, 200, map[string]any{"installed": ok, "version": info.Version, "keys": info.Keys})
	}
}

func (s *server) getCSR(w http.ResponseWriter, r *http.Request) {
	der, err := s.id.CSR()
	if err != nil {
		httpx.Error(w, 500, "server_error", "csr", err.Error())
		return
	}
	w.Header().Set("Content-Type", "application/pkcs10")
	_, _ = w.Write(der)
}

func (s *server) putCert(w http.ResponseWriter, r *http.Request) {
	raw, err := io.ReadAll(http.MaxBytesReader(w, r.Body, 64<<10))
	if err != nil {
		httpx.Error(w, 413, "invalid_request_error", "request_too_large", "Chain too large.")
		return
	}
	if err := s.id.Install(raw); err != nil {
		httpx.Error(w, 400, "invalid_request_error", "cert_refused", err.Error())
		return
	}
	s.log.Info("certificate chain installed")
	httpx.JSON(w, 200, map[string]any{"installed": true})
}

// sourceAddr is the caller's IP address (no port).
func sourceAddr(r *http.Request) string {
	h, _, err := net.SplitHostPort(r.RemoteAddr)
	if err != nil {
		return r.RemoteAddr
	}
	return h
}

// buckets holds one token bucket per source address. If it ever holds max
// addresses, it starts over: every address gets a full bucket again, which
// at worst lets a flood from very many addresses through once.
type buckets struct {
	mu          sync.Mutex
	rate, burst float64
	max         int
	m           map[string]*bucket
}

func (bs *buckets) get(addr string) *bucket {
	bs.mu.Lock()
	defer bs.mu.Unlock()
	if bs.m == nil || len(bs.m) >= bs.max {
		bs.m = make(map[string]*bucket)
	}
	b := bs.m[addr]
	if b == nil {
		b = newBucket(bs.rate, bs.burst)
		bs.m[addr] = b
	}
	return b
}

// bucket is a token bucket (rate per second, burst).
type bucket struct {
	mu          sync.Mutex
	rate, burst float64
	tokens      float64
	last        time.Time
}

func newBucket(rate, burst float64) *bucket {
	return &bucket{rate: rate, burst: burst, tokens: burst, last: time.Now()}
}

func (b *bucket) take() bool {
	b.mu.Lock()
	defer b.mu.Unlock()
	now := time.Now()
	b.tokens = min(b.burst, b.tokens+now.Sub(b.last).Seconds()*b.rate)
	b.last = now
	if b.tokens < 1 {
		return false
	}
	b.tokens--
	return true
}
