//go:build linux

package logsink

import (
	"fmt"
	"log/slog"
	"os"
	"os/exec"
	"strings"
	"testing"
	"time"
)

// The production failure, reproduced: stdout and stderr are pipes that nobody
// reads. A process that has called Capture must still finish, however much it
// and its children write.
func TestCaptureSurvivesAnUnreadStdout(t *testing.T) {
	if os.Getenv("LOGSINK_CHILD") == "1" {
		captured()
		return
	}
	cmd := exec.Command(os.Args[0], "-test.run=^TestCaptureSurvivesAnUnreadStdout$")
	cmd.Env = append(os.Environ(), "LOGSINK_CHILD=1")
	out, err := cmd.StdoutPipe() // never read
	if err != nil {
		t.Fatal(err)
	}
	cmd.Stderr = cmd.Stdout
	status, err := os.CreateTemp(t.TempDir(), "status")
	if err != nil {
		t.Fatal(err)
	}
	cmd.ExtraFiles = []*os.File{status} // fd 3: the child's report
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	done := make(chan error, 1)
	go func() { done <- cmd.Wait() }()
	select {
	case err := <-done:
		b, _ := os.ReadFile(status.Name())
		if err != nil || !strings.HasPrefix(string(b), "ok") {
			t.Fatalf("child: %v, report %q", err, b)
		}
		t.Logf("child: %s", b)
	case <-time.After(60 * time.Second):
		cmd.Process.Kill()
		t.Fatal("child blocked writing to an unread stdout")
	}
	out.Close()
}

func captured() {
	report := os.NewFile(3, "status")
	s, err := Capture(DefaultMax)
	if err != nil {
		fmt.Fprintf(report, "capture: %v", err)
		os.Exit(1)
	}
	log := slog.New(slog.NewJSONHandler(os.Stdout, nil))
	line := strings.Repeat("x", 180)
	for i := 0; i < 20_000; i++ { // ~4.5 MB through slog on stdout and stderr
		log.Info("line", "i", i, "pad", line)
		fmt.Fprintln(os.Stderr, line)
	}
	// A child inherits fds 1 and 2 and writes 8 MB to each.
	c := exec.Command("sh", "-c", "head -c 8388608 /dev/zero; head -c 8388608 /dev/zero >&2")
	c.Stdout, c.Stderr = os.Stdout, os.Stderr
	if err := c.Run(); err != nil {
		fmt.Fprintf(report, "child: %v", err)
		os.Exit(1)
	}
	fmt.Fprintf(report, "ok, dropped %d bytes", s.Dropped())
	os.Exit(0)
}
