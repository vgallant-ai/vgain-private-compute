//go:build unix

package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"strings"
	"testing"

	"github.com/google/logger"
)

// TestReserveStdout runs itself as a child that logs through go-tdx-guest's
// logger (set up on stdout, as go-tdx-guest's init does) after
// reserveStdout: the child's stdout must hold only the JSON.
func TestReserveStdout(t *testing.T) {
	if os.Getenv("VPC_AUDIT_STDOUT_CHILD") == "1" {
		logger.Init("", false, false, os.Stdout)
		out, err := reserveStdout()
		if err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(3)
		}
		logger.Warning("Using embedded Intel certificate for TDX attestation root of trust")
		fmt.Println("stray line")
		fmt.Fprintln(out, `{"result": "PASS"}`)
		os.Exit(0)
	}
	cmd := exec.Command(os.Args[0], "-test.run=^TestReserveStdout$")
	cmd.Env = append(os.Environ(), "VPC_AUDIT_STDOUT_CHILD=1")
	var stdout, stderr bytes.Buffer
	cmd.Stdout, cmd.Stderr = &stdout, &stderr
	if err := cmd.Run(); err != nil {
		t.Fatalf("child: %v\n%s", err, stderr.String())
	}
	var rep struct{ Result string }
	if err := json.Unmarshal(stdout.Bytes(), &rep); err != nil || rep.Result != "PASS" {
		t.Fatalf("stdout is not the report alone: %q (%v)", stdout.String(), err)
	}
	if !strings.Contains(stderr.String(), "embedded Intel certificate") || !strings.Contains(stderr.String(), "stray line") {
		t.Fatalf("library output did not reach stderr: %q", stderr.String())
	}
}
