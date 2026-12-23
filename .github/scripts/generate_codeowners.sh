#!/usr/bin/env bash
# Regenerate .github/CODEOWNERS from the <maintainer> emails in every package.xml,
# followed by .github/CODEOWNERS-manual. Run by pre-commit; do not edit CODEOWNERS by hand.
set -euo pipefail
export LC_ALL=C
cd "$(git rev-parse --show-toplevel)"
trap 'rm -f .github/CODEOWNERS.tmp' EXIT

{
    echo "### Automatically generated from package.xml ###"
    git ls-files --cached --others --exclude-standard -- 'package.xml' '*/package.xml' | sort | while read -r pkg; do
        [ -f "$pkg" ] || continue # deleted but not yet staged
        emails=$(grep -oP '<maintainer\s[^>]*email="\K[^"]+' "$pkg" | sort -u | tr '\n' ' ' || true)
        if [ -z "$emails" ]; then
            echo "error: no <maintainer email=...> in $pkg" >&2
            exit 1
        fi
        echo "$(dirname "$pkg")/** ${emails% }"
    done
    echo
    echo "### Copied from .github/CODEOWNERS-manual ###"
    cat .github/CODEOWNERS-manual
} >.github/CODEOWNERS.tmp
mv .github/CODEOWNERS.tmp .github/CODEOWNERS
