"""Slurm's commands answered from memory, for the tests of the grid."""
import time


class FakeSlurm:
    """Stands for sbatch, squeue, sacct and scancel; `full` says how many offers are refused first."""

    def __init__(self, full=0, refuse=""):
        self.full, self.refuse, self.jobs, self.offers = full, refuse, {}, 0
        self.cron = ""

    def __call__(self, command, env=None, cwd=None, timeout=120):
        if command[0] == "sbatch":
            self.offers += 1
            if self.offers <= self.full:
                return 1, "", "sbatch: error: Slurm temporarily unable to accept job, sleeping and retrying"
            if self.refuse:
                return 1, "", self.refuse
            job = str(100 + len(self.jobs))
            self.jobs[job] = dict(state="RUNNING", args=command, env=env, start=time.strftime("%Y-%m-%dT%H:%M:%S"))
            return 0, job + "\n", ""
        if command[0] == "sacct":
            return 0, "".join(f"{j}_0|{v['state']}|{v.get('elapsed', '01:00')}|{v['start']}|{v.get('end', '2020-01-02T00:00:00')}|0:0|n1|{v.get('limit', 1440)}\n" for j, v in self.jobs.items() if j in command[-1].split(",")), ""
        if command[0] == "scancel":
            self.jobs[command[-1]]["state"] = "CANCELLED by 1"
        if command[0] == "squeue" and "%F|%i|%j|%P|%T|%M|%r|%S" in command:
            return 0, "".join(f"{j}|{j}_0|n|short|{v['state']}|1:00|None|N/A\n" for j, v in self.jobs.items() if v["state"] == "RUNNING"), ""
        if command[0] == "crontab":
            if command[1] == "-l":
                return (0, self.cron, "") if self.cron else (1, "", "no crontab for someone")
            self.cron = "" if command[1] == "-r" else open(command[1], encoding="utf-8").read()
        if command[0] == "scontrol":
            return 0, "MaxJobCount             = 10000\n", ""
        if command[0] == "sinfo":
            return 0, "short*|1-00:00:00\nmedium|7-00:00:00\n", ""
        return 0, "", ""
