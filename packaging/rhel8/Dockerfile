# Builds a self-contained geoassist for RHEL 8.6 (glibc 2.28).
# Python 3.12 and binutils come from conda-forge, so no Rocky package repository
# is used and glibc stays at the 8.6 version.  Run it with build.sh.
FROM mambaorg/micromamba:2.3.2 AS mamba

FROM rockylinux:8.6 AS build
COPY --from=mamba /usr/bin/micromamba /usr/local/bin/micromamba
RUN micromamba create -y -q -p /opt/py -c conda-forge --override-channels \
        python=3.12 pip binutils \
    && micromamba clean -a -y -q
ENV PATH=/opt/py/bin:$PATH MPLBACKEND=Agg PIP_NO_CACHE_DIR=1 PIP_ROOT_USER_ACTION=ignore
WORKDIR /src
COPY pyproject.toml README.md ./
COPY src src
COPY tests tests
COPY examples examples
COPY packaging packaging
# wheels only: a package without a ready-made glibc 2.28 wheel should fail here
RUN pip install -q --only-binary=:all: "pyinstaller>=6.10,<7" "setuptools>=64" wheel \
    && pip install -q --only-binary=:all: --no-build-isolation ".[las,test]" \
    && pip freeze --exclude geoassist > /src/build-versions.txt
RUN pytest -q
RUN pyinstaller --noconfirm --log-level WARN --onedir --name geoassist \
        --collect-submodules geoassist --collect-binaries segyio \
        --exclude-module tkinter --exclude-module pytest \
        packaging/rhel8/entry.py \
    && cp build-versions.txt dist/geoassist/ \
    && python packaging/rhel8/check_glibc.py dist/geoassist 2.28
RUN mkdir /out && tar -C dist -czf /out/geoassist-rhel8.tar.gz geoassist

FROM scratch
COPY --from=build /out/ /
