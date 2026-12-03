//go:build unix

package main

import (
	"os"

	"golang.org/x/sys/unix"
)

// reserveStdout keeps the process's stdout for the JSON report alone.
// go-tdx-guest's verify package sets up its logger on stdout in its init and
// logs a warning on every quote check ("Using embedded Intel certificate"),
// which would land in front of the report. This points file descriptor 1 at
// stderr, so whatever a library prints goes there, and returns a file for the
// original stdout.
func reserveStdout() (*os.File, error) {
	fd, err := unix.Dup(1)
	if err != nil {
		return nil, err
	}
	if err := unix.Dup2(2, 1); err != nil {
		unix.Close(fd)
		return nil, err
	}
	return os.NewFile(uintptr(fd), "stdout"), nil
}
