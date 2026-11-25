#!/bin/sh
# Assemble the sensor package. Runs in the rogue-sensor-build container (`just sensor-package`), with /src (read-only)
# holding the git-archived package inputs plus sensor/bin/rogue-capture, the Python download cache at /cache and the
# output directory at /out. EXPECT_SCRUBBER is the scrubber version of the model release the package is built for
# (the default release's pin in rogue_authorship/release.py): the build fails when the bundled rogue_data.scrub
# reports another SCRUBBER_VERSION, because the server would store every event of such a sensor as unscored.
# Deterministic for the same
# inputs: sorted entries, every mtime SOURCE_DATE_EPOCH, owner 0:0, gzip -n. No bytecode: marshal output of modules
# the compiling interpreter has imported varies between runs, so it would break that; `rogue-sensor` runs with -B.
set -eu
: "${VERSION:?}" "${ARCH:?}" "${SOURCE_DATE_EPOCH:?}" "${COMMIT:?}" "${EXPECT_SCRUBBER:?}"
. /src/sensor/package/python.lock
case $ARCH in
    arm64) url=$PYTHON_ARM64_URL sha=$PYTHON_ARM64_SHA256 ;;
    *) echo "no pinned Python for $ARCH" >&2; exit 1 ;;
esac
umask 022

# --- Python runtime: download once into the cache, verify the pinned sha256 every time.
archive=/cache/$(basename "$url" | sed 's/%2B/+/g')
if [ ! -f "$archive" ]; then
    curl -fsSL --proto '=https' --tlsv1.2 -o "$archive.part" "$url"
    mv "$archive.part" "$archive"
fi
echo "$sha  $archive" | sha256sum -c --quiet - || { echo "Python runtime checksum mismatch: $archive" >&2; exit 1; }

name=rogue-sensor-$VERSION
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
stage=$work/$name
mkdir -p "$stage/bin" "$stage/lib/rogue_data"
tar -C "$stage" -xzf "$archive"
py=$stage/python
pyver=$(ls "$py/lib" | sed -n 's/^python\(3\.[0-9]*\)$/\1/p')
stdlib=$py/lib/python$pyver

# Drop what the agent never uses: Tk, IDLE, pip, tests, headers, the static and shared libpython (python3 is linked
# statically), and the dev scripts.
rm -rf "$py/include" "$py/share" "$py/lib/pkgconfig" "$py/lib"/itcl* "$py/lib"/tcl* "$py/lib"/tk* "$py/lib"/thread* \
    "$py/lib"/libtcl* "$py/lib"/libtk* "$py/lib"/libpython3* "$stdlib"/config-* "$stdlib"/test "$stdlib"/idlelib \
    "$stdlib"/tkinter \
    "$stdlib"/turtledemo "$stdlib"/turtle.py "$stdlib"/ensurepip "$stdlib"/lib2to3 "$stdlib"/pydoc_data \
    "$stdlib"/site-packages/pip* "$stdlib"/lib-dynload/_tkinter* "$stdlib"/lib-dynload/_test* \
    "$stdlib"/lib-dynload/xxlimited* "$py/bin"/idle3* "$py/bin"/pip* "$py/bin"/pydoc3* "$py/bin"/*-config
find "$stdlib" -name tests -type d -prune -exec rm -rf {} +
find "$py" -name __pycache__ -type d -prune -exec rm -rf {} +

# --- The agent: rogue_sensor and the training scrubber (rogue_data/scrub.py, stdlib only) as a plain package dir on
# the bundled Python's path. rogue_data/__init__.py imports only pathlib; nothing else of rogue_data is shipped.
tar -C /src/src --exclude=__pycache__ -cf - rogue_sensor | tar -C "$stage/lib" -xf -
for f in __init__.py scrub.py; do
    cp "/src/src/rogue_data/$f" "$stage/lib/rogue_data/$f"
done
echo "../../../../lib" >"$stdlib/site-packages/rogue.pth"

# --- Binaries, units, scripts.
cp /src/sensor/bin/rogue-capture "$stage/bin/rogue-capture"
pkg=/src/sensor/package
cp "$pkg/rogue-sensor" "$stage/bin/rogue-sensor"
cp "$pkg/install.sh" "$pkg/uninstall.sh" "$pkg/README" "$stage/"
cp -R "$pkg/systemd" "$stage/systemd"
chmod 0755 "$stage/bin/rogue-capture" "$stage/bin/rogue-sensor" "$stage/install.sh" "$stage/uninstall.sh"

# --- Smoke test on the bundled Python, then the VERSION file.
"$py/bin/python3" -I -B -c '
import json, getpass, shlex, socket, sqlite3, ssl, tomllib, urllib.request, uuid, zlib
import rogue_sensor.cli, rogue_sensor.agent
from rogue_data.scrub import scrub
text, found = scrub("export AWS_ACCESS_KEY_ID=AKIA" + "IOSFODNN7EXAMPLE")
assert "IOSFODNN7EXAMPLE" not in text and found["aws_access_key"] == 1, "the bundled scrubber does not redact"
'
scrubber=$("$py/bin/python3" -I -B -c 'from rogue_data.scrub import SCRUBBER_VERSION; print(SCRUBBER_VERSION)')
if [ "$scrubber" != "$EXPECT_SCRUBBER" ]; then
    echo "the bundled scrubber is $scrubber, the model release expects $EXPECT_SCRUBBER: refusing to package" >&2
    exit 1
fi
proto=$("$py/bin/python3" -I -B -c 'from rogue_sensor.capture_proto import PROTO; print(PROTO)')
cat >"$stage/VERSION" <<EOF
version=$VERSION
arch=$ARCH
commit=$COMMIT
capture_proto=$proto
scrubber=$scrubber
python=$PYTHON_VERSION
EOF

find "$stage" -type d -exec chmod 0755 {} +
find "$stage" -type f -perm -u+x -exec chmod 0755 {} +
find "$stage" -type f ! -perm -u+x -exec chmod 0644 {} +

out=/out/$name-linux-$ARCH.tar.gz
tar -C "$work" --sort=name --format=gnu --mtime="@$SOURCE_DATE_EPOCH" --owner=0 --group=0 --numeric-owner \
    -cf - "$name" | gzip -9n >"$out.tmp"
mv "$out.tmp" "$out"
cd /out
find . -maxdepth 1 -name 'rogue-sensor-*-linux-*.tar.gz' ! -name "${out##*/}" -exec rm -f {} +
sha256sum "${out##*/}" >SHA256SUMS.tmp
mv SHA256SUMS.tmp SHA256SUMS
echo "$out $(du -h "$out" | cut -f1) $(sha256sum "$out" | cut -d' ' -f1)"
