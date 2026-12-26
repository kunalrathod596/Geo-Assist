#!/usr/bin/env bash
# Build the RHEL 8.6 bundle and prove it runs in a clean Rocky 8.6 container.
#   ./packaging/rhel8/build.sh        ->  dist/geoassist-<version>-rhel8.tar.gz
# Extra arguments go to "docker build".
set -euo pipefail
cd "$(dirname "$0")/../.."

version=$(sed -n 's/^version = "\(.*\)"/\1/p' pyproject.toml)
name="geoassist-${version}-rhel8.tar.gz"
mkdir -p dist

echo "== 1/3 build and test (10 minutes or so the first time)"
DOCKER_BUILDKIT=1 docker build "$@" -f packaging/rhel8/Dockerfile --output type=local,dest=dist .
mv dist/geoassist-rhel8.tar.gz "dist/$name"

echo "== 2/3 run it in a clean rockylinux:8.6, no network, no Python"
docker run --rm --network none -v "$PWD/dist:/dist:ro" rockylinux:8.6 bash -euc "
    cd /tmp && tar xzf '/dist/$name'
    ./geoassist/geoassist --version
    ./geoassist/geoassist ng demo demo.sgy
    ./geoassist/geoassist ng run demo.sgy -o out
    test -s out/NG_SUMMARY.md && test -s out/ng_maps.png"

echo "== 3/3 checksum"
(cd dist && sha256sum "$name" | tee "$name.sha256")
echo "ready: dist/$name"
