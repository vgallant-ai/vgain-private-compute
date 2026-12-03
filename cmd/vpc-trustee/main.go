// vpc-trustee is the front of the Trustee enclave: Trustee runs in its own
// Confidential Containers pod, and its measurement is published.
//
// One pod, one TDX enclave, two containers: Trustee's gRPC Attestation
// Service (the upstream image, unmodified, pinned by digest), listening on
// 127.0.0.1 only, and this front. The front makes a TLS key in enclave memory
// and serves:
//
//   - gRPC on VPC_GRPC_LISTEN (:50005), TLS with that key: the Attestation
//     Service API. Policies a client sets are kept with its connection and
//     are only ever used for that connection's evaluations, so no other
//     client (or the host) can change the policy a broker's evidence is
//     judged by. Each evaluation installs its connection's policies and runs
//     under one lock; nothing else reaches the service.
//   - HTTPS on VPC_LISTEN (:50006), same key: GET /v1/attestation?nonce= (a
//     TDX quote binding this key and the nonce, attest-v1 as the replicas
//     and brokers) and GET /healthz.
//
// A broker attests the enclave before each appraisal (go-tdx-guest, Intel
// PCS, the Trustee release it accepts), then talks gRPC only over TLS pinned
// to the key the quote binds. The host can still refuse service; it can no
// longer answer in Trustee's place or change its policies.
//
// All settings come from the container spec, which the agent policy pins and
// initdata measures into MRCONFIGID.
package main

import (
	"context"
	"encoding/base64"
	"encoding/hex"
	"errors"
	"fmt"
	"log/slog"
	"net"
	"net/http"
	"os"
	"os/signal"
	"strings"
	"sync"
	"syscall"
	"time"

	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/credentials"
	"google.golang.org/grpc/credentials/insecure"
	"google.golang.org/grpc/peer"
	"google.golang.org/grpc/stats"
	"google.golang.org/grpc/status"

	"github.com/vgallant-ai/vgain-private-compute/internal/clockcheck"
	"github.com/vgallant-ai/vgain-private-compute/internal/evidence"
	"github.com/vgallant-ai/vgain-private-compute/internal/httpx"
	"github.com/vgallant-ai/vgain-private-compute/internal/logsink"
	"github.com/vgallant-ai/vgain-private-compute/internal/tlsid"
	"github.com/vgallant-ai/vgain-private-compute/internal/trustee/aspb"
)

func env(k, def string) string {
	if v := os.Getenv(k); v != "" {
		return v
	}
	return def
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
		log.Error("exit", "err", err)
		os.Exit(1)
	}
}

func run(log *slog.Logger) error {
	release := env("VPC_RELEASE", "dev")
	upstream := env("VPC_AS", "127.0.0.1:50004")
	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGTERM, syscall.SIGINT)
	defer stop()

	id, err := tlsid.New([]string{env("VPC_NAME", "vpc-trustee.vpc.svc.cluster.local")})
	if err != nil {
		return err
	}
	conn, err := grpc.NewClient(upstream, grpc.WithTransportCredentials(insecure.NewCredentials()))
	if err != nil {
		return err
	}
	defer conn.Close()
	// Intel's collateral is judged by this clock (the broker also re-checks
	// every quote itself).
	clock := &clockcheck.Checker{Servers: strings.Fields(os.Getenv("VPC_NTS_SERVERS")), Log: log}
	go clock.Run(ctx)
	f := &front{as: aspb.NewAttestationServiceClient(conn), conns: map[string]map[string]string{}, log: log, clock: clock}

	gl, err := net.Listen("tcp", env("VPC_GRPC_LISTEN", ":50005"))
	if err != nil {
		return err
	}
	gs := grpc.NewServer(grpc.Creds(credentials.NewTLS(id.ServerConfig())), grpc.StatsHandler(f),
		grpc.MaxRecvMsgSize(8<<20), grpc.ConnectionTimeout(20*time.Second))
	aspb.RegisterAttestationServiceServer(gs, f)
	go func() { _ = gs.Serve(gl) }()

	src := &evidence.Source{AAURL: env("VPC_AA", "http://127.0.0.1:8006"), HC: &http.Client{Timeout: 60 * time.Second}}
	mux := http.NewServeMux()
	mux.HandleFunc("GET /healthz", func(w http.ResponseWriter, r *http.Request) {
		c, err := net.DialTimeout("tcp", upstream, 2*time.Second)
		if err != nil {
			httpx.Error(w, 503, "server_error", "not_ready", "The attestation service is not up yet.")
			return
		}
		c.Close()
		k := id.SPKIHash()
		st := 200
		if !clock.OK() {
			st = 503
		}
		httpx.JSON(w, st, map[string]any{"status": "ok", "role": "trustee", "release": release,
			"spki_sha256": hex.EncodeToString(k[:]), "clock": clock.Last()})
	})
	mux.HandleFunc("GET /v1/attestation", func(w http.ResponseWriter, r *http.Request) {
		nonce, err := hex.DecodeString(r.URL.Query().Get("nonce"))
		if err != nil || len(nonce) != 32 {
			httpx.Error(w, 400, "invalid_request_error", "invalid_nonce", "Send ?nonce= with 32 bytes as 64 hex characters.")
			return
		}
		cctx, cancel := context.WithTimeout(r.Context(), 60*time.Second)
		defer cancel()
		res, err := src.Collect(cctx, id.SPKI(), nonce, map[string]any{"release": release, "role": "trustee"}, false)
		if err != nil {
			log.Warn("evidence", "err", err)
			httpx.Error(w, 503, "server_error", "attestation_unavailable", "Evidence could not be produced right now.")
			return
		}
		httpx.JSON(w, 200, res)
	})
	hs := &http.Server{Addr: env("VPC_LISTEN", ":50006"), Handler: mux, TLSConfig: id.ServerConfig(),
		ReadHeaderTimeout: 10 * time.Second, IdleTimeout: 60 * time.Second}
	go func() {
		<-ctx.Done()
		gs.Stop()
		sc, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		_ = hs.Shutdown(sc)
	}()
	log.Info("trustee front up", "release", release, "upstream", upstream)
	if err := hs.ListenAndServeTLS("", ""); !errors.Is(err, http.ErrServerClosed) {
		return err
	}
	return nil
}

// Limits on what one connection may store.
const (
	maxPolicies   = 8
	maxPolicySize = 64 << 10
)

// classes maps a verification request's TEE to the policy class Trustee
// v0.23.0 appraises it with (<policy id>_<class>). Other TEEs are refused.
var classes = map[string]string{"tdx": "cpu", "nvidia": "gpu"}

type front struct {
	aspb.UnimplementedAttestationServiceServer
	as    aspb.AttestationServiceClient
	log   *slog.Logger
	clock *clockcheck.Checker

	eval sync.Mutex // one evaluation at a time: install policies, evaluate

	mu    sync.Mutex
	conns map[string]map[string]string // connection → policy id → policy (base64url)
}

func connKey(ctx context.Context) (string, error) {
	p, ok := peer.FromContext(ctx)
	if !ok || p.Addr == nil {
		return "", status.Error(codes.Internal, "no peer")
	}
	return p.Addr.String(), nil
}

// SetAttestationPolicy keeps the policy with this connection only.
func (f *front) SetAttestationPolicy(ctx context.Context, in *aspb.SetPolicyRequest) (*aspb.SetPolicyResponse, error) {
	k, err := connKey(ctx)
	if err != nil {
		return nil, err
	}
	if in.GetPolicyId() == "" || len(in.GetPolicy()) > maxPolicySize {
		return nil, status.Error(codes.InvalidArgument, "a policy needs an id and at most 64 KiB")
	}
	if _, err := base64.RawURLEncoding.DecodeString(in.GetPolicy()); err != nil {
		return nil, status.Error(codes.InvalidArgument, "the policy must be base64url without padding")
	}
	f.mu.Lock()
	defer f.mu.Unlock()
	m := f.conns[k]
	if m == nil {
		m = map[string]string{}
		f.conns[k] = m
	}
	if _, ok := m[in.GetPolicyId()]; !ok && len(m) >= maxPolicies {
		return nil, status.Error(codes.ResourceExhausted, "too many policies on this connection")
	}
	m[in.GetPolicyId()] = in.GetPolicy()
	return &aspb.SetPolicyResponse{}, nil
}

// AttestationEvaluate installs the policies this connection set and
// evaluates, under the lock.
func (f *front) AttestationEvaluate(ctx context.Context, in *aspb.AttestationRequest) (*aspb.AttestationResponse, error) {
	if !f.clock.OK() {
		return nil, status.Error(codes.Unavailable, "clock not verified")
	}
	k, err := connKey(ctx)
	if err != nil {
		return nil, err
	}
	if len(in.GetPolicyIds()) != 1 || len(in.GetVerificationRequests()) == 0 {
		return nil, status.Error(codes.InvalidArgument, "one policy id and at least one verification request")
	}
	pid := in.GetPolicyIds()[0]
	f.mu.Lock()
	mine := f.conns[k]
	need := map[string]string{}
	for _, r := range in.GetVerificationRequests() {
		c, ok := classes[r.GetTee()]
		if !ok {
			f.mu.Unlock()
			return nil, status.Errorf(codes.InvalidArgument, "TEE %q is not offered", r.GetTee())
		}
		p, ok := mine[pid+"_"+c]
		if !ok {
			f.mu.Unlock()
			return nil, status.Errorf(codes.FailedPrecondition, "set policy %s_%s on this connection first", pid, c)
		}
		need[pid+"_"+c] = p
	}
	f.mu.Unlock()

	f.eval.Lock()
	defer f.eval.Unlock()
	for id, p := range need {
		if _, err := f.as.SetAttestationPolicy(ctx, &aspb.SetPolicyRequest{PolicyId: id, Policy: p}); err != nil {
			return nil, err
		}
	}
	return f.as.AttestationEvaluate(ctx, in)
}

// stats.Handler: forget a connection's policies when it ends.

type connCtxKey struct{}

func (f *front) TagConn(ctx context.Context, i *stats.ConnTagInfo) context.Context {
	if i.RemoteAddr == nil {
		return ctx
	}
	return context.WithValue(ctx, connCtxKey{}, i.RemoteAddr.String())
}

func (f *front) HandleConn(ctx context.Context, s stats.ConnStats) {
	if _, end := s.(*stats.ConnEnd); !end {
		return
	}
	if k, ok := ctx.Value(connCtxKey{}).(string); ok {
		f.mu.Lock()
		delete(f.conns, k)
		f.mu.Unlock()
	}
}

func (f *front) TagRPC(ctx context.Context, _ *stats.RPCTagInfo) context.Context { return ctx }
func (f *front) HandleRPC(context.Context, stats.RPCStats)                       {}
