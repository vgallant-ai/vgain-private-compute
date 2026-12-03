// vpc-manifest builds the release manifest of each committed release
// (releases/<release>/release.json) as an in-toto Statement v1: the values a
// quote of that release must carry and how each was obtained.
// GitHub Actions runs it on the release commit and signs each output
// keylessly; anyone can run it at the same commit and compare bytes.
//
//	vpc-manifest -out manifests                     # every release, from git HEAD
//	vpc-manifest -commit $GITHUB_SHA -repository $GITHUB_SERVER_URL/$GITHUB_REPOSITORY -out manifests
//	vpc-manifest releases/<release>/release.json       # one, to stdout
package main

import (
	"bytes"
	"flag"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"

	"github.com/vgallant-ai/vgain-private-compute/tools/internal/manifest"
)

func main() {
	repo := flag.String("repo", "", "repository root (default: the enclosing git work tree)")
	commit := flag.String("commit", "", "the commit being built (default: git HEAD)")
	repository := flag.String("repository", "", "the repository URL the manifest names ($GITHUB_SERVER_URL/$GITHUB_REPOSITORY)")
	out := flag.String("out", "", "write <release>.json for every release into this directory")
	flag.Parse()
	o := manifest.Options{Repo: *repo, Commit: *commit, Repository: *repository}
	if err := run(o, *out, flag.Args()); err != nil {
		fmt.Fprintln(os.Stderr, "vpc-manifest:", err)
		os.Exit(1)
	}
}

func run(o manifest.Options, out string, files []string) error {
	if o.Repo == "" {
		b, err := exec.Command("git", "rev-parse", "--show-toplevel").Output()
		if err != nil {
			return fmt.Errorf("not in a git work tree (use -repo): %w", err)
		}
		o.Repo = string(bytes.TrimSpace(b))
	}
	if len(files) == 0 {
		var err error
		if files, err = filepath.Glob(filepath.Join(o.Repo, "releases", "*", "release.json")); err != nil {
			return err
		}
		if len(files) == 0 {
			return fmt.Errorf("%s: no releases/*/release.json", o.Repo)
		}
	}
	if len(files) > 1 && out == "" {
		return fmt.Errorf("%d releases: use -out", len(files))
	}
	if out != "" {
		if err := os.MkdirAll(out, 0o755); err != nil {
			return err
		}
	}
	for _, f := range files {
		rel, err := manifest.ReadRelease(f)
		if err != nil {
			return err
		}
		if want := filepath.Base(filepath.Dir(f)); want != rel.Release {
			return fmt.Errorf("%s: names release %q, but sits in releases/%s", f, rel.Release, want)
		}
		st, _, err := manifest.Build(o, rel)
		if err != nil {
			return fmt.Errorf("%s: %w", rel.Release, err)
		}
		b, err := manifest.Marshal(st)
		if err != nil {
			return err
		}
		if out == "" {
			_, err = os.Stdout.Write(b)
			return err
		}
		p := filepath.Join(out, rel.Release+".json")
		if err := os.WriteFile(p, b, 0o644); err != nil {
			return err
		}
		fmt.Printf("%s  %-7s  MRCONFIGID %s…\n", p, rel.Kind, rel.TD.MRConfigID[:16])
	}
	return nil
}
