"""The Python helper of YOLOscope.

YOLOscope runs in a browser, which cannot run PyTorch. This helper does that work on your laptop or on your GPU pod, and
serves YOLOscope page itself, so that the two can talk:

    pip install ultralytics pycocotools          # once; add timm if you use timm backbones
    python bench_server.py                       # in the folder of YOLOscope, next to index.html

Then open the address it prints. With the helper, YOLOscope checks every change in Ultralytics, opens best.pt files,
measures any CNN as a backbone, and trains and tests networks.

On a GPU pod, start it there and reach it from your laptop through SSH:

    python bench_server.py --no-browser          # on the pod
    ssh -L 8000:localhost:8000 user@your-pod      # on the laptop, then open the printed address on the laptop

Safety: by default the helper only answers this computer, and every request needs the secret token in the address it
prints. It runs Python code that you put into YOLOscope (your own modules and backbones): use it only on your machines.
"""
import argparse
import hashlib
import hmac
import json
import mimetypes
import os
import re
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

HERE = Path(__file__).resolve().parent
VERSION = 2
MAX_BODY = 2 * 1024**3  # a .pt file can be large
SAFE_NAME = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]{0,120}$")


def versions():
    out = {"python": sys.version.split()[0], "helper": VERSION}
    for name in ("torch", "torchvision", "ultralytics", "timm", "thop", "pycocotools"):
        try:
            module = __import__(name)
            out[name] = getattr(module, "__version__", "yes")
        except Exception:
            out[name] = None
    try:
        import torch

        out["device"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    except Exception:
        out["device"] = "unknown"
    return out


class Worker:
    """A Python process that keeps PyTorch and one pack loaded, so that each request is quick."""

    def __init__(self, pack):
        self.pack, self.lock = pack, threading.Lock()
        self.proc = subprocess.Popen([sys.executable, "-u", str(HERE / "bench_worker.py")], cwd=pack, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=None, text=True, bufsize=1)
        hello = self.proc.stdout.readline()
        if not hello:
            raise RuntimeError("the worker could not start: see the messages in the helper window")
        self.info = json.loads(hello)

    def ask(self, req):
        with self.lock:
            if self.proc.poll() is not None:
                raise RuntimeError("the worker stopped: see the messages in the helper window")
            self.proc.stdin.write(json.dumps(req) + "\n")
            self.proc.stdin.flush()
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError("the worker stopped while working: see the messages in the helper window")
            return json.loads(line)

    def stop(self):
        try:
            self.proc.kill()
        except Exception:
            pass


class Helper:
    def __init__(self, work, token, roots=()):
        self.work, self.token = work, token
        self.roots = [Path(r).expanduser().resolve() for r in roots if Path(r).expanduser().is_dir()]
        self.workers, self.order, self.lock = {}, [], threading.Lock()
        self.jobs = {}
        for d in ("packs", "uploads", "files", "jobs", "probe"):
            (work / d).mkdir(parents=True, exist_ok=True)

    # --- packs: the files that YOLOscope writes for Ultralytics, one folder per distinct set ---
    def pack(self, files):
        if not isinstance(files, dict) or not files:
            raise ValueError("no files were sent")
        for name in files:
            parts = name.split("/")
            if len(parts) > 2 or not all(SAFE_NAME.match(p) for p in parts):
                raise ValueError(f"unsafe file name: {name}")
        digest = hashlib.sha1(json.dumps(sorted((k, v) for k, v in files.items() if not k.startswith("models/")), ensure_ascii=False).encode()).hexdigest()[:16]
        folder = self.work / "packs" / digest
        for name, text in files.items():
            p = folder / name
            p.parent.mkdir(parents=True, exist_ok=True)
            if not p.exists() or p.read_text(encoding="utf-8") != text:
                p.write_text(text, encoding="utf-8")
        return folder

    def worker(self, folder):
        with self.lock:
            w = self.workers.get(folder)
            if w and w.proc.poll() is not None:
                w = None
            if not w:
                w = self.workers[folder] = Worker(folder)
            if folder in self.order:
                self.order.remove(folder)
            self.order.append(folder)
            while len(self.order) > 2:  # keep two packs loaded at most
                old = self.order.pop(0)
                self.workers.pop(old).stop()
            return w

    # --- requests ---
    def build(self, req):
        folder = self.pack(req["files"])
        name = req["yaml"]
        if name not in req["files"]:
            raise ValueError("the model file is not in the pack")
        return self.worker(folder).ask({"do": "build", "yaml": str(folder / name), "imgsz": int(req.get("imgsz", 640))})

    def models(self):
        """Every model file that this Ultralytics has, read from its own folder: no download."""
        import importlib.util

        spec = importlib.util.find_spec("ultralytics")
        if not spec or not spec.origin:
            raise ValueError("Ultralytics is not installed for this Python")
        root = Path(spec.origin).parent / "cfg" / "models"
        items = [{"group": f.parent.name, "file": f.name, "text": f.read_text(encoding="utf-8")} for f in sorted(root.glob("*/*.yaml")) if SAFE_NAME.match(f.name)]
        return {"ultralytics": versions().get("ultralytics", ""), "models": items}

    def measure(self, req):
        folder = self.pack(req["files"])
        name = req["yaml"]
        if name not in req["files"]:
            raise ValueError("the model file is not in the pack")
        scale = str(req.get("scale") or "")
        if not re.fullmatch(r"[A-Za-z0-9]{0,4}", scale):
            raise ValueError("the size must be a letter such as n, s, m, l or x")
        trace = [int(i) for i in req.get("trace", [])][:600]
        return self.worker(folder).ask({"do": "measure", "yaml": str(folder / name), "scale": scale, "trace": trace, "imgsz": int(req.get("imgsz", 640))})

    def upload(self, body, name):
        if not SAFE_NAME.match(name or ""):
            name = "upload.bin"
        uid = uuid.uuid4().hex
        p = self.work / "uploads" / uid / name
        p.parent.mkdir(parents=True)
        p.write_bytes(body)
        return {"upload": uid}

    def export(self, req):
        uid = req.get("upload", "")
        if not re.fullmatch(r"[0-9a-f]{32}", uid):
            raise ValueError("unknown upload")
        found = list((self.work / "uploads" / uid).glob("*"))
        if not found:
            raise ValueError("unknown upload")
        folder = self.pack(req["files"])
        r = self.worker(folder).ask({"do": "export", "weights": str(found[0]), "imgsz": int(req.get("imgsz", 640))})
        if r.get("ok"):
            fid = uuid.uuid4().hex
            shutil.copy(r["onnx"], self.work / "files" / fid)
            r = {"ok": True, "file": fid, "names": r["names"]}
        shutil.rmtree(self.work / "uploads" / uid, ignore_errors=True)
        return r

    def probe(self, req):
        spec = str(req.get("spec", "")).strip()
        folder = Path(tempfile.mkdtemp(dir=self.work / "probe"))
        if req.get("code") is not None:
            stem, cls = req.get("module", ""), req.get("cls", "")
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,60}", stem) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,60}", cls):
                raise ValueError("the file name and the class name must be made of letters, digits and _")
            (folder / f"{stem}.py").write_text(req["code"], encoding="utf-8")
            spec = f"{stem}.py:{cls}"
        elif not re.fullmatch(r"(timm:|torchvision:)?[A-Za-z0-9_.-]{1,80}", spec):
            raise ValueError("write a torchvision name, or timm: and a timm name")
        cmd = [sys.executable, str(HERE / "probe_backbone.py"), spec, "--out", "backbone.json"]
        if req.get("label"):
            cmd += ["--label", str(req["label"])[:60]]
        p = subprocess.run(cmd, cwd=folder, capture_output=True, text=True, timeout=900)
        try:
            if p.returncode:
                return {"ok": False, "error": (p.stdout + p.stderr).strip()[-1500:]}
            return {"ok": True, "backbone": json.loads((folder / "backbone.json").read_text(encoding="utf-8")), "log": p.stdout[-1500:]}
        finally:
            shutil.rmtree(folder, ignore_errors=True)

    # --- files on this computer, for YOLOscope's file choosers ---
    def place(self, path):
        """A path inside one of the shared folders, or an error."""
        p = Path(os.path.expanduser(str(path))).resolve()
        if not any(p == r or r in p.parents for r in self.roots):
            raise ValueError(f"{p} is outside the folders that the helper shares: {', '.join(map(str, self.roots))}")
        return p

    def ls(self, path):
        if not path:
            return {"path": "", "parent": None, "dirs": [str(r) for r in self.roots], "files": [], "roots": True}
        p = self.place(path)
        if not p.is_dir():
            raise ValueError(f"{p} is not a folder")
        dirs, files = [], []
        for e in sorted(p.iterdir(), key=lambda e: e.name.lower()):
            if e.name.startswith("."):
                continue
            try:
                if e.is_dir():
                    dirs.append(e.name)
                elif e.is_file():
                    files.append({"name": e.name, "size": e.stat().st_size})
            except OSError:
                continue
            if len(dirs) + len(files) >= 20000:
                break
        parent = str(p.parent) if p not in self.roots else ""
        return {"path": str(p), "parent": parent, "dirs": dirs, "files": files}

    def walk(self, path, exts):
        p = self.place(path)
        out = []
        for f in sorted(p.rglob("*")):
            if f.is_file() and not any(x.startswith(".") for x in f.relative_to(p).parts) and (not exts or f.suffix.lower().lstrip(".") in exts):
                out.append({"rel": str(f.relative_to(p)).replace(os.sep, "/"), "size": f.stat().st_size})
                if len(out) >= 20000:
                    break
        return {"path": str(p), "files": out}

    def read(self, path):
        p = self.place(path)
        if not p.is_file():
            raise ValueError(f"{p} is not a file")
        if p.stat().st_size > MAX_BODY:
            raise ValueError("the file is too large")
        return p.read_bytes()

    # --- training jobs ---
    def train(self, req):
        data = Path(os.path.expanduser(str(req.get("data", "")))).resolve()
        if not data.is_file():
            raise ValueError(f"the dataset file {data} does not exist on the helper's computer")
        jid = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
        folder = self.work / "jobs" / jid
        for name, text in req["files"].items():
            parts = name.split("/")
            if len(parts) > 2 or not all(SAFE_NAME.match(p) for p in parts):
                raise ValueError(f"unsafe file name: {name}")
            (folder / name).parent.mkdir(parents=True, exist_ok=True)
            (folder / name).write_text(text, encoding="utf-8")
        cmd = [sys.executable, "-u", "train.py", "--data", str(data), "--seeds", *[str(int(s)) for s in req.get("seeds", [0])]]
        only = [o for o in req.get("only", []) if SAFE_NAME.match(o)]
        if only:
            cmd += ["--only", *only]
        if req.get("test") in ("last", "best"):
            cmd += ["--test", req["test"]]
        env = {**os.environ}
        if req.get("pretrained_backbone") is False:
            env["BENCH_PRETRAINED"] = "0"
        log = open(folder / "job.log", "w", encoding="utf-8")
        log.write(f"$ {' '.join(cmd)}\n")
        log.flush()
        proc = subprocess.Popen(cmd, cwd=folder, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        self.jobs[jid] = {"proc": proc, "folder": folder, "started": time.time(), "name": str(req.get("name", ""))[:80], "data": str(data)}
        return {"job": jid}

    def job(self, jid):
        j = self.jobs.get(jid)
        if not j:
            raise ValueError("unknown job")
        f, code = j["folder"], j["proc"].poll()
        log = (f / "job.log").read_text(encoding="utf-8", errors="replace")
        log = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", log)
        lines = [l.split("\r")[-1] for l in log.splitlines() if l.strip()]
        runs = {p.parent.name: p.read_text(encoding="utf-8") for p in sorted((f / "runs").glob("*/results.csv"))}
        results = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted((f / "results").glob("*-seed*.json")) if not p.stem.endswith("-test")}
        tests = sorted(p.name for p in (f / "results").glob("*-test.json")) + (["test-truth.json"] if (f / "results" / "test-truth.json").exists() else [])
        return {"state": "running" if code is None else "done" if code == 0 else "stopped" if code < 0 or j.get("stopped") else "failed", "code": code, "log": lines[-40:], "runs": runs, "results": results, "tests": tests, "name": j["name"], "data": j["data"], "seconds": round(time.time() - j["started"])}

    def job_file(self, jid, name):
        j = self.jobs.get(jid)
        if not j or not SAFE_NAME.match(name or ""):
            raise ValueError("unknown file")
        p = j["folder"] / "results" / name
        if not p.is_file():
            raise ValueError("unknown file")
        return p.read_bytes()

    def stop(self, jid):
        j = self.jobs.get(jid)
        if not j:
            raise ValueError("unknown job")
        if j["proc"].poll() is None:
            j["stopped"] = True
            try:
                os.killpg(j["proc"].pid, signal.SIGTERM)
            except Exception:
                j["proc"].terminate()
        return {"stopped": True}

    def close(self):
        for w in self.workers.values():
            w.stop()
        for j in self.jobs.values():
            if j["proc"].poll() is None:
                j["proc"].terminate()


def make_handler(helper, site, hosts):
    class Handler(BaseHTTPRequestHandler):
        server_version = "BenchHelper"

        def log_message(self, fmt, *args):  # quiet: only errors are printed
            pass

        def allowed_host(self):
            host = (self.headers.get("Host") or "").rsplit(":", 1)[0].strip("[]").lower()
            return hosts is None or host in hosts

        def send(self, code, body, kind="application/json"):
            data = body if isinstance(body, (bytes, bytearray)) else json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(data)

        def authorised(self):
            given = self.headers.get("X-Bench-Token", "")
            return hmac.compare_digest(given.encode(), helper.token.encode())

        def body(self):
            n = int(self.headers.get("Content-Length") or 0)
            if n > MAX_BODY:
                raise ValueError("the request is too large")
            return self.rfile.read(n)

        def do_GET(self):
            if not self.allowed_host():
                return self.send(403, {"error": "this address is not allowed"})
            url = urlparse(self.path)
            if url.path.startswith("/api/"):
                if not self.authorised():
                    return self.send(401, {"error": "wrong or missing token"})
                try:
                    if url.path == "/api/hello":
                        return self.send(200, {"ok": True, **versions(), "jobs": sorted(helper.jobs), "roots": [str(r) for r in helper.roots]})
                    q = {k: v[0] for k, v in parse_qs(url.query).items()}
                    if url.path == "/api/models":
                        return self.send(200, {"ok": True, **helper.models()})
                    if url.path == "/api/ls":
                        return self.send(200, {"ok": True, **helper.ls(q.get("path", ""))})
                    if url.path == "/api/walk":
                        return self.send(200, {"ok": True, **helper.walk(q.get("path", ""), {e for e in q.get("ext", "").lower().split(",") if e})})
                    if url.path == "/api/read":
                        return self.send(200, helper.read(q.get("path", "")), "application/octet-stream")
                    m = re.fullmatch(r"/api/job/([\w-]+)", url.path)
                    if m:
                        return self.send(200, {"ok": True, **helper.job(m.group(1))})
                    m = re.fullmatch(r"/api/job/([\w-]+)/file", url.path)
                    if m:
                        return self.send(200, helper.job_file(m.group(1), parse_qs(url.query).get("name", [""])[0]), "application/octet-stream")
                    m = re.fullmatch(r"/api/file/([0-9a-f]{32})", url.path)
                    if m and (helper.work / "files" / m.group(1)).is_file():
                        data = (helper.work / "files" / m.group(1)).read_bytes()
                        (helper.work / "files" / m.group(1)).unlink()
                        return self.send(200, data, "application/octet-stream")
                    return self.send(404, {"error": "unknown request"})
                except Exception as e:
                    return self.send(400, {"ok": False, "error": str(e)})
            # YOLOscope page and its files
            rel = url.path.lstrip("/") or "index.html"
            p = (site / rel).resolve()
            if site not in p.parents and p != site or not p.is_file() or p.name.startswith(".") or p.suffix == ".py":
                return self.send(404, b"not found", "text/plain")
            kind = mimetypes.guess_type(p.name)[0] or "application/octet-stream"
            if p.suffix == ".js":
                kind = "text/javascript"
            elif p.suffix == ".wasm":
                kind = "application/wasm"
            return self.send(200, p.read_bytes(), kind)

        def do_POST(self):
            if not self.allowed_host():
                return self.send(403, {"error": "this address is not allowed"})
            if not self.authorised():
                return self.send(401, {"error": "wrong or missing token"})
            url = urlparse(self.path)
            try:
                if url.path == "/api/upload":
                    return self.send(200, {"ok": True, **helper.upload(self.body(), self.headers.get("X-Name", ""))})
                req = json.loads(self.body() or b"{}")
                m = re.fullmatch(r"/api/job/([\w-]+)/stop", url.path)
                if m:
                    return self.send(200, {"ok": True, **helper.stop(m.group(1))})
                do = {"/api/build": helper.build, "/api/measure": helper.measure, "/api/export": helper.export, "/api/probe": helper.probe, "/api/train": helper.train}.get(url.path)
                if not do:
                    return self.send(404, {"error": "unknown request"})
                r = do(req)
                return self.send(200, r if "ok" in r else {"ok": True, **r})
            except Exception as e:
                return self.send(400, {"ok": False, "error": str(e)})

    return Handler


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--port", type=int, default=8000)
    a.add_argument("--host", default="127.0.0.1", help="127.0.0.1 answers this computer only (default). 0.0.0.0 answers the network: only behind a pod's own proxy")
    a.add_argument("--work", default=str(Path.home() / ".bench-helper"), help="folder for packs, uploads and training jobs")
    a.add_argument("--site", default=str(HERE), help="folder of YOLOscope page (index.html)")
    a.add_argument("--token", help="a fixed token instead of a new random one")
    a.add_argument("--no-browser", action="store_true", help="do not open a browser (for pods)")
    a.add_argument("--files", nargs="*", help="folders whose files YOLOscope may open (default: /workspace if it exists, else your home folder)")
    a = a.parse_args()
    site = Path(a.site).resolve()
    if not (site / "index.html").is_file():
        raise SystemExit(f"index.html is not in {site}. Run this from YOLOscope folder, or give --site.")
    token = a.token or secrets.token_urlsafe(18)
    roots = a.files or (["/workspace"] if Path("/workspace").is_dir() else [str(Path.home())])
    helper = Helper(Path(a.work).expanduser().resolve(), token, roots)
    hosts = None if a.host not in ("127.0.0.1", "localhost", "::1") else {"localhost", "127.0.0.1", "::1"}
    server = ThreadingHTTPServer((a.host, a.port), make_handler(helper, site, hosts))
    url = f"http://localhost:{a.port}/#token={token}"
    v = versions()
    print(f"YOLOscope helper: Python {v['python']}, torch {v['torch']}, Ultralytics {v['ultralytics']}, {v['device']}")
    if not v["ultralytics"] or not v["torch"]:
        print("Ultralytics or PyTorch is missing: pip install ultralytics")
    if a.host not in ("127.0.0.1", "localhost", "::1"):
        print(f"WARNING: answering the network on {a.host}. Anyone who has the token can run code on this machine.")
    print(f"YOLOscope may open files in: {', '.join(map(str, helper.roots)) or 'no folder'}")
    print(f"\nOpen YOLOscope at:\n  {url}\n\nKeep this window open. Stop with Ctrl+C.", flush=True)
    if not a.no_browser:
        try:
            webbrowser.open(url)
        except Exception:
            pass
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        helper.close()
        server.server_close()


if __name__ == "__main__":
    main()
