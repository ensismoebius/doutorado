# A whole Slurm cluster in one container: login node, one compute node and the accounting. For trying the path
# install -> send -> follow -> fetch without an account anywhere; local_slurm.sh builds and starts it.
# On purpose it is NOT like GridUnesp: no modules, no conda, no job-nanny, an ssh key instead of a password.
FROM ubuntu:24.04
ENV DEBIAN_FRONTEND=noninteractive
# The first line is the cluster; the second is what cluster/README.md asks of a system without conda, which on
# Ubuntu cmake/UbuntuDependencies.cmake would install itself, given root.
RUN apt-get update && apt-get install -y --no-install-recommends \
      slurm-wlm slurmdbd mariadb-server munge openssh-server rsync ca-certificates procps \
      pkg-config cmake ninja-build autoconf automake libtool m4 libopenblas-dev libomp-dev libfftw3-dev libhdf5-dev \
      libeigen3-dev ccache python3 python3-venv python3-dev git build-essential libsqlite3-dev zlib1g-dev \
    && rm -rf /var/lib/apt/lists/*
# the image comes with a user 1000, the number the caller usually has
RUN userdel -r ubuntu
# torch without the CUDA wheels
RUN printf '[global]\nextra-index-url = https://download.pytorch.org/whl/cpu\n' > /etc/pip.conf
COPY start.sh /start.sh
CMD ["bash", "/start.sh"]
