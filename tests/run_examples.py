"""Runs every gallery example in a fresh kernel. Needs the internet and the practice files: python tests/run_examples.py"""
import json, os, sys, time
from pathlib import Path
from jupyter_client.manager import start_new_kernel
R = Path(__file__).resolve().parent.parent
os.environ.update(STUDIO_KERNEL="1", PYTHONPATH=str(R), TF_CPP_MIN_LOG_LEVEL="3")
km, kc = start_new_kernel(kernel_name="python3", cwd="/tmp"); bad = 0


def run(code):
    got = {"err": None, "out": "", "charts": [], "state": None}
    def hook(m):
        c = m["content"]
        if m["msg_type"] == "error": got["err"] = f"{c['ename']}: {c['evalue']}"
        if m["msg_type"] == "stream" and c["name"] == "stdout": got["out"] += c["text"]
        if m["msg_type"] == "display_data":
            for k, v in c["data"].items():
                if "weather.chart" in k: got["charts"].append(v["kind"])
                if "weather.session" in k: got["state"] = v
    kc.execute_interactive(code, timeout=400, output_hook=hook, allow_stdin=False); return got


run("import numpy as np\nimport weather\nfrom weather import *")
for x in json.loads((R / "studio" / "data" / "examples.json").read_text()):
    if len(sys.argv) > 1 and sys.argv[1].lower() not in x["name"].lower(): continue
    run("clear()"); t = time.time(); g = run(x["code"]); n = sum(len(p["layers"]) for p in (g["state"] or {"panels": []})["panels"]); ok = not g["err"] and (n or g["charts"]); bad += not ok
    print("ok  " if ok else "FAIL", f"{time.time() - t:5.1f}s", x["name"], "|", n, "layers", g["charts"], g["out"].strip()[:90], g["err"] or "", flush=True)
km.shutdown_kernel(now=True); sys.exit(bad > 0)
