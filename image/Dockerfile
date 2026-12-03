# VGAIN Private Compute replica image. Built by build-release.sh, which
# prepares rootfs/ (stock vLLM venv plus the reviewed fixes, the profile, the
# terminator). Pushed and deployed by digest only; the digest is what the
# agent policy pins and initdata measures. The OS packages come from Ubuntu's
# signed archive; their exact versions are written to /opt/vpc/PACKAGES.
ARG BASE
FROM ${BASE}
RUN apt-get update \
 && apt-get install -y --no-install-recommends cryptsetup-bin dmsetup gcc g++ libc6-dev ca-certificates \
 && rm -rf /var/lib/apt/lists/* /var/cache/apt/* /var/log/apt /var/log/dpkg.log \
 && mkdir -p /opt/vpc && dpkg-query -W -f '${Package}=${Version}\n' > /opt/vpc/PACKAGES
COPY rootfs/ /
ENV PYTHONDONTWRITEBYTECODE=1
ENTRYPOINT ["/opt/vpc/entrypoint.sh"]
