//go:build linux

package logsink

import (
	"fmt"
	"os"

	"golang.org/x/sys/unix"
)

// Capture points fds 1 and 2 at a pipe this process drains into a Sink of
// max bytes, which forwards to the original stdout. Everything that writes
// there goes through it: slog handlers on os.Stdout or os.Stderr, libraries
// that log on their own (go-tdx-guest logs to stdout), the runtime, and child
// processes, which inherit the new fds 1 and 2. Call it first in main, before
// any output and before starting a child.
func Capture(max int) (*Sink, error) {
	orig, err := unix.FcntlInt(1, unix.F_DUPFD_CLOEXEC, 3) // the real stdout, kept for the Sink
	if err != nil {
		return nil, fmt.Errorf("logsink: keep stdout: %w", err)
	}
	var p [2]int
	if err := unix.Pipe2(p[:], unix.O_CLOEXEC); err != nil { // blocking both ends
		unix.Close(orig)
		return nil, fmt.Errorf("logsink: pipe: %w", err)
	}
	for _, fd := range []int{1, 2} {
		if err := unix.Dup3(p[1], fd, 0); err != nil { // no CLOEXEC: children inherit it
			unix.Close(orig)
			unix.Close(p[0])
			unix.Close(p[1])
			return nil, fmt.Errorf("logsink: dup onto fd %d: %w", fd, err)
		}
	}
	unix.Close(p[1])
	s := New(os.NewFile(uintptr(orig), "stdout"), max)
	r := os.NewFile(uintptr(p[0]), "logsink")
	go func() {
		buf := make([]byte, 64<<10)
		for {
			n, err := r.Read(buf)
			if n > 0 {
				s.Write(buf[:n]) // copies; never blocks
			}
			if err != nil {
				return // only if every write end is closed: fds 1 and 2 keep it open
			}
		}
	}()
	return s, nil
}
