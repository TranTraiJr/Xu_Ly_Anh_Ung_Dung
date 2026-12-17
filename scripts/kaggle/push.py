"""Package the project and start a training run on Kaggle GPU.

    python scripts/kaggle/push.py --runs configs/v2_lolv1.yaml
    python scripts/kaggle/push.py --runs "configs/v2_lolv2.yaml iters=80000"
    python scripts/kaggle/push.py --status
    python scripts/kaggle/push.py --pull checkpoints

Both the code dataset and the kernel are private.
"""
import argparse
import json
import os
import shutil
import subprocess
import tarfile
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
KAGGLE = os.path.join(ROOT, ".venv", "bin", "kaggle")
CODE_SLUG = "xlaud-code"
KERNEL_SLUG = "xlaud-train"
DATA_SOURCES = ["soumikrakshit/lol-dataset", "tanhyml/lol-v2-dataset"]
INCLUDE = ["train.py", "src", "configs", "weights", "resume"]


def kaggle(*args, check=True):
    print("$ kaggle", " ".join(args))
    r = subprocess.run([KAGGLE, *args], capture_output=True, text=True)
    print(r.stdout.strip(), r.stderr.strip())
    if check and r.returncode != 0:
        raise SystemExit(r.returncode)
    return r


def username():
    r = subprocess.run([KAGGLE, "config", "view"], capture_output=True, text=True)
    for line in r.stdout.splitlines():
        if "username:" in line:
            return line.split(":", 1)[1].strip()
    raise SystemExit("kaggle username not found")


def wait_ready(user, timeout=1800):
    """A new dataset version needs a few minutes of processing; a kernel
    pushed before that silently mounts the previous version."""
    t0 = time.time()
    time.sleep(20)
    while time.time() - t0 < timeout:
        r = subprocess.run([KAGGLE, "datasets", "status", f"{user}/{CODE_SLUG}"], capture_output=True, text=True)
        st = r.stdout.strip().lower()
        print("dataset status:", st, flush=True)
        if st == "ready":
            return
        time.sleep(30)
    raise SystemExit("code dataset not ready, kernel not pushed")


def push_code(user, msg, build_id):
    import lpips
    stage = tempfile.mkdtemp(prefix="xlaud_code_")
    arc = os.path.join(stage, "project.tar.gz")
    with open(os.path.join(ROOT, "BUILD_ID"), "w") as f:
        f.write(build_id)
    with tarfile.open(arc, "w:gz") as tar:
        tar.add(os.path.join(ROOT, "BUILD_ID"), arcname="project/BUILD_ID")
        for item in INCLUDE:
            if not os.path.exists(os.path.join(ROOT, item)):
                continue
            tar.add(os.path.join(ROOT, item), arcname=f"project/{item}",
                    filter=lambda t: None if "__pycache__" in t.name else t)
        tar.add(os.path.dirname(lpips.__file__), arcname="project/vendor/lpips",
                filter=lambda t: None if "__pycache__" in t.name else t)
    meta = {"title": CODE_SLUG, "id": f"{user}/{CODE_SLUG}", "licenses": [{"name": "other"}]}
    with open(os.path.join(stage, "dataset-metadata.json"), "w") as f:
        json.dump(meta, f)
    exists = subprocess.run([KAGGLE, "datasets", "status", f"{user}/{CODE_SLUG}"],
                            capture_output=True, text=True).returncode == 0
    if exists:
        kaggle("datasets", "version", "-p", stage, "-m", msg)
    else:
        kaggle("datasets", "create", "-p", stage)   # private by default
    shutil.rmtree(stage)
    os.remove(os.path.join(ROOT, "BUILD_ID"))
    wait_ready(user)


def push_kernel(user, runs, build_id, slug=KERNEL_SLUG):
    stage = tempfile.mkdtemp(prefix="xlaud_kernel_")
    with open(os.path.join(ROOT, "scripts", "kaggle", "kernel.py")) as f:
        src = f.read()
    parsed = [r.split() for r in runs]
    src = src.replace("RUNS = []", f"RUNS = {json.dumps(parsed)}", 1)
    src = src.replace('BUILD_ID = ""', f'BUILD_ID = "{build_id}"', 1)
    with open(os.path.join(stage, "kernel.py"), "w") as f:
        f.write(src)
    meta = {
        "id": f"{user}/{slug}", "title": slug, "code_file": "kernel.py",
        "language": "python", "kernel_type": "script", "is_private": True,
        "enable_gpu": True, "enable_internet": False,
        "dataset_sources": [f"{user}/{CODE_SLUG}", *DATA_SOURCES],
        "competition_sources": [], "kernel_sources": [],
    }
    with open(os.path.join(stage, "kernel-metadata.json"), "w") as f:
        json.dump(meta, f, indent=1)
    kaggle("kernels", "push", "-p", stage)
    shutil.rmtree(stage)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=[])
    ap.add_argument("--msg", default="update")
    ap.add_argument("--skip_code", action="store_true")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--pull", default=None, help="download kernel output into this folder")
    ap.add_argument("--kernel", default=KERNEL_SLUG, help="kernel name, a second one runs in parallel")
    args = ap.parse_args()
    user = username()

    if args.status:
        kaggle("kernels", "status", f"{user}/{args.kernel}", check=False)
        return
    if args.pull:
        os.makedirs(args.pull, exist_ok=True)
        kaggle("kernels", "output", f"{user}/{args.kernel}", "-p", args.pull, "-o")
        return
    build_id = ""
    if not args.skip_code:
        build_id = time.strftime("%Y%m%d-%H%M%S")
        push_code(user, args.msg, build_id)
    if args.runs:
        push_kernel(user, args.runs, build_id, args.kernel)


if __name__ == "__main__":
    main()
