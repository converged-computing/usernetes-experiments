FROM ubuntu:20.04

# docker build -t ghcr.io/converged-computing/usernetes-amd:ubuntu-20-04 .

ENV DEBIAN_FRONTEND=noninteractive \
    ROCM_PATH=/opt/rocm \
    PATH=/opt/rocm/bin:$PATH \
    LD_LIBRARY_PATH=/opt/rocm/lib:/opt/rocm/lib64 \
    # This env var tells PyTorch which GPU to target if detection fails
    HSA_OVERRIDE_GFX_VERSION=10.3.0

COPY cspca.llnl.gov.cer.pem /usr/local/share/ca-certificates/
COPY cspca.cer.pem /usr/local/share/ca-certificates/
COPY PAN-cspca.llnl.gov.crt /usr/local/share/ca-certificates/
RUN apt-get update && apt-get install -y ca-certificates && update-ca-certificates && apt-get purge -y --auto-remove && apt-get clean

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates wget gnupg2 python3-pip python3-dev libnuma1 libtinfo5 \
    && mkdir -p /etc/apt/keyrings \
    && wget -q -O - https://repo.radeon.com/rocm/rocm.gpg.key | gpg --dearmor -o /etc/apt/keyrings/rocm.gpg \
    && echo "deb [arch=amd64 signed-by=/etc/apt/keyrings/rocm.gpg] https://repo.radeon.com/rocm/apt/5.4 focal main" | tee /etc/apt/sources.list.d/rocm.list \  
    && apt-get update && apt-get install -y --no-install-recommends \
    hip-runtime-amd \
    rocblas \
    miopen-hip \
    rccl \
    rocfft \
    rocrand \
    rocsolver \
    rocsparse \
    libelf-dev \
    rocm-smi-lib \
    hsa-rocr rocm-device-libs \
    && apt-get purge -y --auto-remove wget gnupg2 \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/* /tmp/* /root/.cache \
    && find /opt -name "*.a" -delete \
    && rm -rf /opt/*/share/doc /opt/*/llvm/bin /opt/*/share/man /opt/*/include \
    && find /opt/*/lib/rocblas/library/ -type f ! -name "*gfx1030*" -delete \
    && rm -f /opt/*/lib/rocfft_kernel_cache.db

RUN ln -s /usr/bin/python3 /usr/bin/python && cp /usr/lib/x86_64-linux-gnu/libelf.so /opt/rocm/lib/libelf.so.1
WORKDIR /workspace
