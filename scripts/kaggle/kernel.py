"""Entry point executed on Kaggle (GPU).

The project code is attached as a private Kaggle dataset, LOL and LOL-v2 as
public datasets. This script links everything into the layout the project
expects and runs train.py for the configs listed in RUNS.

RUNS / EXTRA are filled in by scripts/kaggle/push.py before pushing.
"""
import glob
import os
import shutil
import subprocess
import sys

RUNS = []      # e.g. [["configs/v2_lolv1.yaml", "iters=60000"]]
EXTRA = {}
BUILD_ID = ""   # code version this kernel expects, empty = do not check

WORK = "/kaggle/working/project"


def find_one(pattern):
    hits = sorted(glob.glob(pattern, recursive=True))
    if not hits:
        raise SystemExit(f"not found: {pattern}")
    return hits[0]


def link_pairs(src_low, src_high, dst_root, split, strip=("low", "normal")):
    lo_dir = os.path.join(dst_root, split, "low")
    hi_dir = os.path.join(dst_root, split, "high")
    os.makedirs(lo_dir, exist_ok=True)
    os.makedirs(hi_dir, exist_ok=True)

    def clean(name):
        for p in strip:
            if name.startswith(p) and name[len(p):len(p) + 1].isdigit():
                return name[len(p):]
        return name

    for d, out in ((src_low, lo_dir), (src_high, hi_dir)):
        for f in os.listdir(d):
            if f.lower().endswith(".png"):
                dst = os.path.join(out, clean(f))
                if not os.path.exists(dst):
                    os.symlink(os.path.join(d, f), dst)


def locate_code():
    hits = glob.glob("/kaggle/input/**/train.py", recursive=True)
    if hits:
        return os.path.dirname(sorted(hits)[0])
    # archive was not auto-extracted
    arc = find_one("/kaggle/input/**/project.tar.gz")
    os.makedirs("/kaggle/tmp_code", exist_ok=True)
    subprocess.run(["tar", "-xzf", arc, "-C", "/kaggle/tmp_code"], check=True)
    return os.path.dirname(find_one("/kaggle/tmp_code/**/train.py"))


def main():
    code = locate_code()
    if os.path.exists(WORK):
        shutil.rmtree(WORK)
    shutil.copytree(code, WORK)
    os.chdir(WORK)
    found = open("BUILD_ID").read().strip() if os.path.exists("BUILD_ID") else ""
    print(f"code build {found!r}, expected {BUILD_ID!r}", flush=True)
    if BUILD_ID and found != BUILD_ID:
        raise SystemExit("Kaggle mounted an old version of the code dataset, push again")
    sys.path.insert(0, os.path.join(WORK, "vendor"))
    os.environ["PYTHONPATH"] = os.path.join(WORK, "vendor") + os.pathsep + WORK

    # LOL v1
    our485 = os.path.dirname(os.path.dirname(find_one("/kaggle/input/**/our485/low")))
    os.makedirs("data", exist_ok=True)
    if not os.path.exists("data/LOL"):
        os.symlink(our485, "data/LOL")

    # LOL-v2 (only if a run needs it)
    if any("lolv2" in r[0] for r in RUNS):
        real = os.path.dirname(find_one("/kaggle/input/**/Real_captured/Train"))
        syn = os.path.dirname(find_one("/kaggle/input/**/Synthetic/Train"))
        for split, s in (("Train", "train"), ("Test", "test")):
            link_pairs(f"{real}/{split}/Low", f"{real}/{split}/Normal", "data/LOLv2_real", s)
            link_pairs(f"{syn}/{split}/Low", f"{syn}/{split}/Normal", "data/LOLv2_syn", s)

    subprocess.run(["nvidia-smi"], check=False)
    for cfg, *sets in RUNS:
        extra = []
        for a in [a for a in sets if a.startswith("resume=")]:
            sets.remove(a)
            extra = ["--resume", a.split("=", 1)[1]]
        cmd = [sys.executable, "train.py", "--config", cfg, *extra,
               "--set", "out_dir=/kaggle/working/checkpoints", *sets]
        env = dict(os.environ, MALLOC_ARENA_MAX="2")
        name = next((a.split("=", 1)[1] for a in sets if a.startswith("name=")), None)
        if name is None:
            import yaml
            name = yaml.safe_load(open(cfg))["name"]
        last = f"/kaggle/working/checkpoints/{name}/last.pth"
        for attempt in range(4):
            print(">>", " ".join(cmd), flush=True)
            r = subprocess.run(cmd, env=env)
            if r.returncode == 0:
                break
            print(f"run failed with code {r.returncode}", flush=True)
            if not os.path.exists(last):
                raise SystemExit(r.returncode)
            # restart from the last checkpoint of this session
            cmd = [sys.executable, "train.py", "--config", cfg, "--resume", last,
                   "--set", "out_dir=/kaggle/working/checkpoints", *sets]

    shutil.rmtree(WORK, ignore_errors=True)


if __name__ == "__main__":
    main()
