"""Weather Studio: one Python kernel, shared by the buttons, the notebook and the blocks. Local only."""
import asyncio, contextlib, json, os, re, secrets, shutil, sys, tempfile, webbrowser
from pathlib import Path
import nbformat, uvicorn
from jupyter_client import AsyncKernelManager
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Mount, Route, WebSocketRoute
from starlette.staticfiles import StaticFiles
from starlette.websockets import WebSocketDisconnect

ROOT = Path(__file__).resolve().parent.parent
RUN = Path(os.environ.get("STUDIO_RUN", ROOT / ".run"))
PORT = int(os.environ.get("STUDIO_PORT", 8780))
BOOKS = Path(os.environ.get("STUDIO_NOTEBOOKS", ROOT / "notebooks"))
SESSION = "application/vnd.weather.session+json"
SETUP = "%matplotlib inline\nimport numpy as np\nimport weather\nfrom weather import *"
EMPTY = {"panels": [], "active": None, "granules": {}}


def token():
    p = RUN / "token"; RUN.mkdir(parents=True, exist_ok=True)
    if not p.exists():
        fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600); os.write(fd, secrets.token_hex(16).encode()); os.close(fd)
    return p.read_text().strip()


TOKEN = token()


class Hub:
    """Sends every kernel message to every open page, and remembers what is on screen for pages that open later."""
    def __init__(self): self.km = self.kc = None; self.pages, self.state, self.busy, self.setup, self.lock = set(), EMPTY, False, None, asyncio.Lock()

    async def start(self):
        self.km = AsyncKernelManager(kernel_name="python3")
        if os.name != "nt":                                            # private sockets, not open TCP ports
            d = Path(tempfile.mkdtemp(prefix="studio")); self.km.transport, self.km.ip, self.dir = "ipc", str(d / "k"), d
        self.km.kernel_cmd = [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"]
        env = {**os.environ, "STUDIO_KERNEL": "1", "PYTHONPATH": os.pathsep.join([str(ROOT), os.environ.get("PYTHONPATH", "")]), "TF_CPP_MIN_LOG_LEVEL": "2"}
        BOOKS.mkdir(exist_ok=True)
        await self.km.start_kernel(env=env, cwd=str(BOOKS))
        await self.ready()

    async def ready(self):
        self.kc = self.km.client(); self.kc.start_channels(); await self.kc.wait_for_ready(timeout=60)
        self.tasks = [asyncio.create_task(self.pump(self.kc.get_iopub_msg)), asyncio.create_task(self.pump(self.kc.get_shell_msg))]
        self.setup = self.kc.execute(SETUP, silent=False, store_history=False)

    async def stop_client(self):
        for t in self.tasks: t.cancel()
        self.kc.stop_channels()

    async def restart(self):
        async with self.lock:
            await self.stop_client(); await self.km.restart_kernel(now=True); self.state = EMPTY; await self.ready()
        await self.send({"type": "restarted"}); await self.send({"type": "session", "state": self.state})

    async def send(self, m):
        t = json.dumps(m, default=str)
        for w in list(self.pages):
            try: await w.send_text(t)
            except Exception: self.pages.discard(w)

    async def pump(self, get):
        while True:
            try: m = await get()
            except asyncio.CancelledError: raise
            except Exception: await asyncio.sleep(0.05); continue
            k, c, pid = m["msg_type"], m["content"], m["parent_header"].get("msg_id")
            if k == "status": self.busy = c["execution_state"] == "busy"
            if k == "display_data" and SESSION in c["data"]:
                self.state = c["data"][SESSION]; await self.send({"type": "session", "state": self.state}); continue
            if k in ("status", "stream", "display_data", "update_display_data", "execute_result", "error", "execute_input", "clear_output", "execute_reply", "complete_reply", "inspect_reply"):
                if pid != self.setup or k == "error": await self.send({"type": "kernel", "kind": k, "id": pid, "content": c})


hub = Hub()


async def socket(ws):
    await ws.accept()
    try:
        if not secrets.compare_digest(str(await asyncio.wait_for(ws.receive_text(), 10)), TOKEN): return await ws.close(4403)
        hub.pages.add(ws)
        await ws.send_text(json.dumps({"type": "hello", "busy": hub.busy})); await ws.send_text(json.dumps({"type": "session", "state": hub.state}))
        while True:
            m = await ws.receive_json(); op = m.get("op")
            if op == "run":
                async with hub.lock: i = hub.kc.execute(m["code"], silent=False, store_history=m.get("history", True), allow_stdin=False, stop_on_error=False)
                await ws.send_text(json.dumps({"type": "sent", "ref": m["ref"], "id": i}))
            elif op == "complete":
                i = hub.kc.complete(m["code"], m["pos"]); await ws.send_text(json.dumps({"type": "sent", "ref": m["ref"], "id": i}))
            elif op == "interrupt": await hub.km.interrupt_kernel()
            elif op == "restart": await hub.restart()
    except (WebSocketDisconnect, asyncio.TimeoutError, KeyError, ValueError): pass
    finally: hub.pages.discard(ws)


async def blob(r):
    h = r.path_params["h"]; p = RUN / "blobs" / h
    if not re.fullmatch(r"[0-9a-f]{24}", h) or not p.exists(): return Response("not found", 404)
    return FileResponse(p, media_type="application/octet-stream", headers={"Cache-Control": "max-age=31536000, immutable"})


async def catalog(r): return FileResponse(ROOT / "studio" / "data" / "catalog.json")
async def examples(r):
    """The gallery, with the practice files each example still needs on this computer."""
    from weather.data import SAMPLES, _samples
    x = json.loads((ROOT / "studio" / "data" / "examples.json").read_text()); gone = {k for k, p in _samples.items() if not (SAMPLES / p).exists()}
    return JSONResponse([{**e, "missing": sorted(gone & set(re.findall(r"sample\('(\w+)'\)", e["code"])))} for e in x])
async def radars(r): return FileResponse(ROOT / "studio" / "data" / "radars.json")
async def balloons(r): return FileResponse(ROOT / "studio" / "data" / "balloons.json")


async def files(r):
    p = Path(r.query_params.get("path") or "~").expanduser()
    if p.is_file(): return JSONResponse({"file": str(p)})
    try: items = sorted((x for x in p.iterdir() if not x.name.startswith(".")), key=lambda x: (not x.is_dir(), x.name.lower()))
    except OSError as e: return JSONResponse({"error": f"Can't open {p}: {e.strerror}"}, 400)
    return JSONResponse({"path": str(p), "parent": str(p.parent), "items": [{"name": x.name, "path": str(x), "dir": x.is_dir()} for x in items]})


async def page(r):
    """What only the page knows, kept for save_project(): windows, notebook and cameras. GET gives back what open_project() found."""
    if r.method == "GET":
        p = RUN / "opened.json"; return FileResponse(p, media_type="application/json") if p.exists() else JSONResponse({})
    b = await r.body(); json.loads(b); tmp = RUN / f"page.{secrets.token_hex(4)}"; tmp.write_bytes(b); tmp.replace(RUN / "page.json"); return JSONResponse({"saved": True})


async def projects(r):
    BOOKS.mkdir(exist_ok=True)
    return JSONResponse([{"name": p.name, "path": str(p), "mb": round(p.stat().st_size / 1e6, 1)} for p in sorted(BOOKS.glob("*.weather"), key=lambda p: -p.stat().st_mtime)])


def book(name):
    if not re.fullmatch(r"[^/\\\0]{1,120}\.ipynb", name) or name.startswith("."): raise ValueError("Use a simple name ending in .ipynb")
    return BOOKS / name


async def books(r):
    BOOKS.mkdir(exist_ok=True)
    return JSONResponse([p.name for p in sorted(BOOKS.glob("*.ipynb"), key=lambda p: -p.stat().st_mtime)])


async def notebook(r):
    """Standard .ipynb files, so these notebooks also open in Jupyter and Jupyter's open here."""
    try: p = book(r.path_params["name"])
    except ValueError as e: return JSONResponse({"error": str(e)}, 400)
    if r.method == "GET":
        if not p.exists(): return JSONResponse({"error": "No notebook with that name"}, 404)
        nb = nbformat.read(p, 4)
        return JSONResponse({"cells": [{"type": c.cell_type, "source": c.source, "blocks": c.metadata.get("studio_blocks"), "outputs": c.get("outputs", [])} for c in nb.cells]})
    d = await r.json(); nb = nbformat.v4.new_notebook(metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
    for c in d["cells"]:
        n = nbformat.v4.new_markdown_cell(c["source"]) if c["type"] == "markdown" else nbformat.v4.new_code_cell(c["source"], outputs=[nbformat.from_dict(o) for o in c.get("outputs", [])])
        if c.get("blocks"): n.metadata["studio_blocks"] = c["blocks"]
        nb.cells.append(n)
    try: nbformat.validate(nb)
    except nbformat.ValidationError as e: return JSONResponse({"error": f"Not saved: {e.message[:200]}"}, 400)
    tmp = p.with_suffix(".tmp"); nbformat.write(nb, tmp); tmp.replace(p)
    return JSONResponse({"saved": p.name})


class Guard:
    """Only this machine, only with the token. The kernel runs any code it is given, so nothing else may reach it."""
    def __init__(self, app): self.app = app
    async def __call__(self, scope, receive, send):
        if scope["type"] in ("http", "websocket"):
            h = {k.decode().lower(): v.decode() for k, v in scope["headers"]}; ok = {f"127.0.0.1:{PORT}", f"localhost:{PORT}"}
            good = h.get("host") in ok and ("origin" not in h or h["origin"].split("://")[-1] in ok)
            if scope["type"] == "http" and scope["path"].startswith("/api/"): good = good and secrets.compare_digest(h.get("x-token", ""), TOKEN)
            if not good:
                if scope["type"] == "http": return await Response("Open the full link printed when Studio started.", 403)(scope, receive, send)
                return await send({"type": "websocket.close", "code": 4403})
        await self.app(scope, receive, send)


@contextlib.asynccontextmanager
async def life(app):
    for p in [*(RUN / "blobs").glob("*"), RUN / "page.json", RUN / "opened.json"]: p.unlink(missing_ok=True)
    await hub.start(); print(f"\n  Weather Studio: http://127.0.0.1:{PORT}/#{TOKEN}\n", flush=True)
    yield
    await hub.stop_client(); await hub.km.shutdown_kernel(now=False)
    if getattr(hub, 'dir', None): shutil.rmtree(hub.dir, ignore_errors=True)


app = Starlette(lifespan=life, middleware=[Middleware(Guard)], routes=[
    WebSocketRoute("/api/ws", socket), Route("/api/blob/{h}", blob), Route("/api/catalog", catalog), Route("/api/examples", examples), Route("/api/radars", radars), Route("/api/balloons", balloons), Route("/api/files", files), Route("/api/page", page, methods=["GET", "PUT"]), Route("/api/projects", projects),
    Route("/api/notebooks", books), Route("/api/notebooks/{name}", notebook, methods=["GET", "PUT"]), Mount("/", StaticFiles(directory=ROOT / "studio" / "static", html=True, check_dir=False))])


def main():
    if "--open" in sys.argv: webbrowser.open(f"http://127.0.0.1:{PORT}/#{TOKEN}")
    uvicorn.run(app, host="127.0.0.1", port=PORT, log_level="warning")


if __name__ == "__main__": main()
