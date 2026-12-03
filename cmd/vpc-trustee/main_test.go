package main

import (
	"context"
	"encoding/base64"
	"fmt"
	"log/slog"
	"net"
	"sync"
	"testing"
	"time"

	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/credentials"
	"google.golang.org/grpc/credentials/insecure"
	"google.golang.org/grpc/status"

	"github.com/vgallant-ai/vgain-private-compute/internal/clockcheck"
	"github.com/vgallant-ai/vgain-private-compute/internal/tlsid"
	"github.com/vgallant-ai/vgain-private-compute/internal/trustee/aspb"
)

// fakeAS keeps policies like the Attestation Service and answers an
// evaluation with the text of the <id>_cpu policy it holds at that moment.
type fakeAS struct {
	aspb.UnimplementedAttestationServiceServer
	mu       sync.Mutex
	policies map[string]string
}

func (a *fakeAS) SetAttestationPolicy(_ context.Context, in *aspb.SetPolicyRequest) (*aspb.SetPolicyResponse, error) {
	a.mu.Lock()
	a.policies[in.GetPolicyId()] = in.GetPolicy()
	a.mu.Unlock()
	return &aspb.SetPolicyResponse{}, nil
}

func (a *fakeAS) AttestationEvaluate(_ context.Context, in *aspb.AttestationRequest) (*aspb.AttestationResponse, error) {
	time.Sleep(time.Millisecond) // widen the window another client could use
	a.mu.Lock()
	defer a.mu.Unlock()
	p, err := base64.RawURLEncoding.DecodeString(a.policies[in.GetPolicyIds()[0]+"_cpu"])
	if err != nil {
		return nil, err
	}
	return &aspb.AttestationResponse{AttestationToken: string(p)}, nil
}

func serve(t *testing.T, srv *grpc.Server) string {
	t.Helper()
	l, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	go func() { _ = srv.Serve(l) }()
	t.Cleanup(srv.Stop)
	return l.Addr().String()
}

func setup(t *testing.T) (*front, string, [32]byte) {
	t.Helper()
	as := grpc.NewServer()
	aspb.RegisterAttestationServiceServer(as, &fakeAS{policies: map[string]string{}})
	up, err := grpc.NewClient(serve(t, as), grpc.WithTransportCredentials(insecure.NewCredentials()))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { up.Close() })
	id, err := tlsid.New([]string{"vpc-trustee.test"})
	if err != nil {
		t.Fatal(err)
	}
	f := &front{as: aspb.NewAttestationServiceClient(up), conns: map[string]map[string]string{}, log: slog.Default(), clock: goodClock(t)}
	gs := grpc.NewServer(grpc.Creds(credentials.NewTLS(id.ServerConfig())), grpc.StatsHandler(f))
	aspb.RegisterAttestationServiceServer(gs, f)
	return f, serve(t, gs), id.SPKIHash()
}

func dial(t *testing.T, addr string, pin [32]byte) (aspb.AttestationServiceClient, *grpc.ClientConn) {
	t.Helper()
	c, err := grpc.NewClient(addr, grpc.WithTransportCredentials(credentials.NewTLS(tlsid.PinnedClientConfig(pin, nil))))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { c.Close() })
	return aspb.NewAttestationServiceClient(c), c
}

func b64(s string) string { return base64.RawURLEncoding.EncodeToString([]byte(s)) }

func eval(ctx context.Context, c aspb.AttestationServiceClient, tee string) (string, error) {
	r, err := c.AttestationEvaluate(ctx, &aspb.AttestationRequest{PolicyIds: []string{"vpc"},
		VerificationRequests: []*aspb.IndividualAttestationRequest{{Tee: tee}}})
	return r.GetAttestationToken(), err
}

// Two clients use the same policy id; each evaluation runs under the policy
// its own connection set, however the calls interleave.
func TestPoliciesStayWithTheirConnection(t *testing.T) {
	f, addr, pin := setup(t)
	ctx := context.Background()
	var wg sync.WaitGroup
	errs := make(chan error, 2)
	for _, who := range []string{"broker-a", "attacker"} {
		c, _ := dial(t, addr, pin)
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := 0; i < 40; i++ {
				want := fmt.Sprintf("%s policy %d", who, i)
				if _, err := c.SetAttestationPolicy(ctx, &aspb.SetPolicyRequest{PolicyId: "vpc_cpu", Policy: b64(want)}); err != nil {
					errs <- err
					return
				}
				got, err := eval(ctx, c, "tdx")
				if err != nil {
					errs <- err
					return
				}
				if got != want {
					errs <- fmt.Errorf("%s evaluated under %q, want %q", who, got, want)
					return
				}
			}
		}()
	}
	wg.Wait()
	close(errs)
	for err := range errs {
		t.Fatal(err)
	}
	deadline := time.Now().Add(5 * time.Second)
	for {
		f.mu.Lock()
		n := len(f.conns)
		f.mu.Unlock()
		if n == 2 {
			break
		}
		if time.Now().After(deadline) {
			t.Fatalf("%d connections tracked, want 2 open ones", n)
		}
		time.Sleep(10 * time.Millisecond)
	}
}

func TestEndedConnectionForgotten(t *testing.T) {
	f, addr, pin := setup(t)
	ctx := context.Background()
	c, cc := dial(t, addr, pin)
	if _, err := c.SetAttestationPolicy(ctx, &aspb.SetPolicyRequest{PolicyId: "vpc_cpu", Policy: b64("p")}); err != nil {
		t.Fatal(err)
	}
	cc.Close()
	deadline := time.Now().Add(5 * time.Second)
	for {
		f.mu.Lock()
		n := len(f.conns)
		f.mu.Unlock()
		if n == 0 {
			return
		}
		if time.Now().After(deadline) {
			t.Fatalf("%d connections still tracked after close", n)
		}
		time.Sleep(10 * time.Millisecond)
	}
}

func TestRefusals(t *testing.T) {
	_, addr, pin := setup(t)
	ctx := context.Background()
	c, _ := dial(t, addr, pin)
	// No policy set on this connection: refused, even if another connection set one.
	other, _ := dial(t, addr, pin)
	if _, err := other.SetAttestationPolicy(ctx, &aspb.SetPolicyRequest{PolicyId: "vpc_cpu", Policy: b64("lax")}); err != nil {
		t.Fatal(err)
	}
	if _, err := eval(ctx, c, "tdx"); status.Code(err) != codes.FailedPrecondition {
		t.Fatalf("evaluate without own policy: %v, want FailedPrecondition", err)
	}
	if _, err := c.SetAttestationPolicy(ctx, &aspb.SetPolicyRequest{PolicyId: "vpc_cpu", Policy: b64("strict")}); err != nil {
		t.Fatal(err)
	}
	// GPU evidence needs the connection's own _gpu policy.
	if _, err := eval(ctx, c, "nvidia"); status.Code(err) != codes.FailedPrecondition {
		t.Fatalf("nvidia without _gpu policy: %v, want FailedPrecondition", err)
	}
	if _, err := eval(ctx, c, "sample"); status.Code(err) != codes.InvalidArgument {
		t.Fatalf("sample TEE: %v, want InvalidArgument", err)
	}
	if _, err := c.SetAttestationPolicy(ctx, &aspb.SetPolicyRequest{PolicyId: "vpc_cpu", Policy: "not base64!"}); status.Code(err) != codes.InvalidArgument {
		t.Fatalf("bad policy encoding: %v, want InvalidArgument", err)
	}
	if _, err := c.GetAttestationChallenge(ctx, &aspb.ChallengeRequest{}); status.Code(err) != codes.Unimplemented {
		t.Fatalf("challenge: %v, want Unimplemented", err)
	}
	// A client pinned to another key never reaches the API.
	var wrong [32]byte
	wrong[0] = 1
	w, _ := dial(t, addr, wrong)
	cctx, cancel := context.WithTimeout(ctx, 5*time.Second)
	defer cancel()
	if _, err := w.SetAttestationPolicy(cctx, &aspb.SetPolicyRequest{PolicyId: "vpc_cpu", Policy: b64("x")}); status.Code(err) != codes.Unavailable {
		t.Fatalf("wrong pin: %v, want Unavailable", err)
	}
	if got, err := eval(ctx, c, "tdx"); err != nil || got != "strict" {
		t.Fatalf("own policy: %q %v", got, err)
	}
}

func goodClock(t *testing.T) *clockcheck.Checker {
	t.Helper()
	c := &clockcheck.Checker{Servers: []string{"a"}, Quorum: 1,
		Query: func(context.Context, string) (time.Duration, error) { return 0, nil }}
	if err := c.Check(context.Background()); err != nil {
		t.Fatal(err)
	}
	return c
}

// Until the clock is verified, the front evaluates nothing.
func TestUnverifiedClockRefuses(t *testing.T) {
	f := &front{conns: map[string]map[string]string{}, log: slog.Default(), clock: &clockcheck.Checker{}}
	_, err := f.AttestationEvaluate(context.Background(), &aspb.AttestationRequest{})
	if status.Code(err) != codes.Unavailable {
		t.Fatalf("err %v, want Unavailable", err)
	}
}
