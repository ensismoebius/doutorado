#!/usr/bin/env bash
# start.sh -- PID 1 of the local Slurm container (Dockerfile): writes the configuration for the processors it was
# given, starts munge, the accounting, the scheduler, the node and sshd, and stays with sshd.
# From local_slurm.sh: CLUSTER_USER, CLUSTER_UID, CLUSTER_CPUS and /authorized_key. The container shares the network of
# its machine, so everything listens on 127.0.0.1 only (NoInAddrAny, and a data base reached by its socket).
set -euo pipefail
: "${CLUSTER_USER:?}" "${CLUSTER_UID:?}" "${CLUSTER_CPUS:?}"
id "$CLUSTER_USER" >/dev/null 2>&1 || useradd -m -u "$CLUSTER_UID" -s /bin/bash "$CLUSTER_USER"
home="/home/$CLUSTER_USER"
install -d -m 700 -o "$CLUSTER_USER" -g "$CLUSTER_USER" "$home/.ssh"
install -m 600 -o "$CLUSTER_USER" -g "$CLUSTER_USER" /authorized_key "$home/.ssh/authorized_keys"
# docker makes the folders above a mounted one as root
for d in "$home" "$home/Documentos" "$home/Documentos/academico" "$home/Documentos/academico/UNESP" "$home/Documentos/academico/UNESP/doutorado"; do
  if [[ -d "$d" ]]; then chown "$CLUSTER_USER:$CLUSTER_USER" "$d"; fi
done

name="$(hostname)"
mkdir -p /etc/slurm /var/spool/slurmctld /var/spool/slurmd /var/log/slurm /run/munge /run/sshd /run/mysqld
chown slurm:slurm /var/spool/slurmctld /var/log/slurm
chown munge:munge /run/munge
chown mysql:mysql /run/mysqld
# config_overrides: the memory written here is what jobs may ask for, not what this machine has (the thesis's jobs
# ask 16 GB and use about 2).
cat > /etc/slurm/slurm.conf <<CONF
ClusterName=local
SlurmctldHost=$name(127.0.0.1)
CommunicationParameters=NoInAddrAny,NoCtldInAddrAny
SlurmUser=slurm
AuthType=auth/munge
StateSaveLocation=/var/spool/slurmctld
SlurmdSpoolDir=/var/spool/slurmd
SlurmctldLogFile=/var/log/slurm/slurmctld.log
SlurmdLogFile=/var/log/slurm/slurmd.log
ProctrackType=proctrack/linuxproc
TaskPlugin=task/none
SelectType=select/cons_tres
SelectTypeParameters=CR_CPU
SlurmdParameters=config_overrides
ReturnToService=2
AccountingStorageType=accounting_storage/slurmdbd
AccountingStorageHost=localhost
JobAcctGatherType=jobacct_gather/linux
NodeName=$name NodeAddr=127.0.0.1 CPUs=$CLUSTER_CPUS RealMemory=64000 State=UNKNOWN
PartitionName=day Nodes=$name Default=YES MaxTime=1-00:00:00 State=UP
PartitionName=week Nodes=$name MaxTime=7-00:00:00 State=UP
CONF
# slurmd insists on a cgroup plugin; v1 with nothing to enforce touches no cgroup, which a container could not write
echo "CgroupPlugin=cgroup/v1" > /etc/slurm/cgroup.conf
install -m 600 -o slurm -g slurm /dev/stdin /etc/slurm/slurmdbd.conf <<CONF
AuthType=auth/munge
DbdHost=localhost
SlurmUser=slurm
StorageType=accounting_storage/mysql
StorageHost=localhost
StorageUser=slurm
StoragePass=local
StorageLoc=slurm_acct_db
LogFile=/var/log/slurm/slurmdbd.log
CONF

runuser -u munge -- munged
mysqld_safe --skip-networking >/var/log/mysql-start.log 2>&1 &
for _ in {1..60}; do mysqladmin ping >/dev/null 2>&1 && break; sleep 1; done
mysql -e "CREATE DATABASE IF NOT EXISTS slurm_acct_db; CREATE USER IF NOT EXISTS slurm@localhost IDENTIFIED BY 'local'; GRANT ALL ON slurm_acct_db.* TO slurm@localhost;"
slurmdbd
for _ in {1..60}; do sacctmgr -n show cluster >/dev/null 2>&1 && break; sleep 1; done
sacctmgr -n -i add cluster local >/dev/null 2>&1 || true   # already there after a restart
slurmctld
slurmd
echo "[local-slurm] ready"
exec /usr/sbin/sshd -D -e -p 2222 -o ListenAddress=127.0.0.1 -o PasswordAuthentication=no
