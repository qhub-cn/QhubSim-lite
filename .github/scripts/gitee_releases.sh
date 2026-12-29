#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copy the GitHub releases that the mirror on Gitee lacks: title, notes and files.
#
#   GITEE_TOKEN=... GH_TOKEN=... bash .github/scripts/gitee_releases.sh <owner/repo>
#
# The repository has the same name on both sides, and its tags are on Gitee already. A release
# or a file that is there is left as it is, so a run that stopped half-way is completed by the
# next one. GITEE_TOKEN is a Gitee token with the scope `projects`.
set -euo pipefail
[ $# -eq 1 ] || { echo "usage: bash .github/scripts/gitee_releases.sh <owner/repo>" >&2; exit 2; }
REPO=$1
API="https://gitee.com/api/v5/repos/$REPO/releases"
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

# The token goes to curl on stdin, so it is on no command line.
gitee() {
    printf 'header = "Authorization: Bearer %s"\n' "$GITEE_TOKEN" |
        curl --config - --silent --show-error --fail-with-body --max-time 600 "$@"
}

for tag in $(gh release list --repo "$REPO" --exclude-drafts --limit 100 --json tagName \
                 --jq 'reverse | .[].tagName'); do
    id=$(gitee "$API?per_page=100" | jq -r --arg tag "$tag" '.[] | select(.tag_name == $tag) | .id')
    if [ -z "$id" ]; then
        gh release view "$tag" --repo "$REPO" --json name,body,isPrerelease > "$TMP/release.json"
        jq -j .body "$TMP/release.json" > "$TMP/notes.md"
        id=$(gitee "$API" --data-urlencode "tag_name=$tag" --data-urlencode "target_commitish=$tag" \
                 --data-urlencode "name=$(jq -r .name "$TMP/release.json")" \
                 --data-urlencode "body@$TMP/notes.md" \
                 --data "prerelease=$(jq -r .isPrerelease "$TMP/release.json")" | jq -r .id)
        echo "$tag: created"
    fi
    gitee "$API/$id/attach_files?per_page=100" | jq -r '.[].name' > "$TMP/there"
    mkdir "$TMP/$tag"
    gh release download "$tag" --repo "$REPO" --dir "$TMP/$tag"
    for file in "$TMP/$tag"/*; do
        name=$(basename "$file")
        if ! grep -qxF "$name" "$TMP/there"; then
            gitee "$API/$id/attach_files" --form "file=@$file" > /dev/null
            echo "$tag: uploaded $name"
        fi
    done
done
echo "releases on Gitee: up to date"
