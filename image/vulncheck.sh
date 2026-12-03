#!/bin/bash
# vulncheck.sh <package>...: refuse to build an image whose Go code can reach a
# known vulnerability. Run it from the module root with the Go that builds the
# image on PATH. govulncheck follows the packages' calls into every module they
# use and into that Go's standard library, and checks them against Go's
# vulnerability database (https://vuln.go.dev). A reachable vulnerability stops
# the build (exit 3); advisories for code that is never called are listed but
# do not stop it.
set -euo pipefail
V=v1.10.0
GVC=${GOVULNCHECK:-govulncheck}
if ! "$GVC" -version 2>/dev/null | grep -q "govulncheck@$V"; then
  echo "vulncheck: need govulncheck $V on PATH (go install golang.org/x/vuln/cmd/govulncheck@$V)"; exit 1
fi
# govulncheck loads the code with the Go it was built with, so that Go must
# be the line the image is built with (an older one cannot read newer code).
B=$(go version "$(command -v "$GVC")" | awk '{print $2}'); G=$(go env GOVERSION)
if [ "${B%.*}" != "${G%.*}" ]; then
  echo "vulncheck: govulncheck was built with $B; build it with $G"; exit 1
fi
echo "== govulncheck $* (built with $G)"
"$GVC" "$@" || { echo "vulncheck: a known vulnerability is reachable: not built"; exit 3; }
