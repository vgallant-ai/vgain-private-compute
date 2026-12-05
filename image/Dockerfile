# VGAIN Private Compute replica image. Built by build-release.sh on top of the
# vLLM project's own published image, pinned by digest (BASE), with:
#   - two OS packages for dm-verity (veritysetup, dmsetup) from Ubuntu's
#     signed archive; every package's exact version goes to /opt/vpc/PACKAGES;
#   - one reviewed source fix to vLLM (image/vllm-cc-fixes.patch), compiled
#     to bytecode tied to the file's bytes;
#   - /opt/vpc: the profile, the terminator, the GPU helper, the entry point.
# Nothing else in the vLLM image changes. Pushed and deployed by digest only;
# the digest is what the agent policy pins and initdata measures.
ARG BASE
FROM ${BASE}
RUN apt-get update \
 && apt-get install -y --no-install-recommends cryptsetup-bin dmsetup \
 && rm -rf /var/lib/apt/lists/* /var/cache/apt/* /var/log/apt /var/log/dpkg.log \
 && mkdir -p /opt/vpc && dpkg-query -W -f '${Package}=${Version}\n' > /opt/vpc/PACKAGES
COPY rootfs/ /
COPY conf_compute_utils.py /usr/local/lib/python3.14/dist-packages/vllm/v1/conf_compute_utils.py
RUN python3 -I -m compileall -q --invalidation-mode checked-hash \
      /usr/local/lib/python3.14/dist-packages/vllm/v1/conf_compute_utils.py
ENV PYTHONDONTWRITEBYTECODE=1
ENTRYPOINT ["/opt/vpc/entrypoint.sh"]
