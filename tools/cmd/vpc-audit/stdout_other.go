//go:build !unix

package main

import "os"

// reserveStdout: see stdout_unix.go. Elsewhere library output stays on stdout.
func reserveStdout() (*os.File, error) { return os.Stdout, nil }
