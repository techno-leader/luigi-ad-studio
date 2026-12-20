#!/usr/bin/env bash
# Local CI: the same checks the GitHub workflow ran, on this machine, at no Actions-minute cost.
# Runs tests, ruff, bandit and pip-audit against the committed HEAD, then posts the result as a commit status
# ("local-ci/<host>") so the pull request shows a check. Hosted Actions are disabled for this repository
# (the ci workflow is disabled in GitHub because the private-repo quota hit 90% on 20 Nov 2026, mostly on macOS runners, which bill at 10x).
#
#   scripts/ci_local.sh            run checks and post the status for HEAD
#   scripts/ci_local.sh --no-post  run checks only
set -uo pipefail

cd "$(dirname "$0")/.."
PY="${LUIGI_CI_PY:-.venv/bin/python}"
POST=1
[ "${1:-}" = "--no-post" ] && POST=0

if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
  echo "ci_local: uncommitted changes; commit first so the status matches what was tested" >&2
  exit 2
fi
SHA="$(git rev-parse HEAD)"
HOST="$(hostname -s 2>/dev/null || echo local)"
CTX="local-ci/${HOST}"
LOG="$(mktemp -t luigi-ci.XXXXXX)"

post() {
  [ "$POST" = 1 ] || return 0
  gh api -X POST "repos/{owner}/{repo}/statuses/${SHA}" \
    -f state="$1" -f context="$CTX" -f description="$2" >/dev/null || echo "ci_local: could not post status" >&2
}

post pending "running tests, ruff, bandit, pip-audit"
fail=""
run() { echo "== $*"; "$@" 2>&1 | tee -a "$LOG"; [ "${PIPESTATUS[0]}" = 0 ] || fail="${fail:+$fail, }$1 $2"; }

run "$PY" -m pytest -m "not live" -q
run "$PY" -m ruff check luigi tests
run "$PY" -m bandit -q -r luigi
run "$PY" -m pip_audit -r requirements-lock.txt --require-hashes --disable-pip

if [ -z "$fail" ]; then
  post success "tests, ruff, bandit, pip-audit passed on ${HOST}"
  echo "ci_local: PASS ${SHA:0:7} (${CTX})"
else
  post failure "failed: ${fail}"
  echo "ci_local: FAIL ${SHA:0:7}: ${fail} (log ${LOG})" >&2
  exit 1
fi
