"""Starts the data engine, McIDAS-V's readers without their interface, and talks to it. Arrays come back as files that numpy maps directly."""
import atexit, json, os, platform, secrets, shutil, socket, subprocess, threading, time, urllib.request
from pathlib import Path
import numpy as np

platform.processor()          # this starts a program, and Python remembers the answer. Libraries ask for it later, when starting programs may no longer be safe: see spawn()
ROOT = Path(__file__).resolve().parent.parent
DIST = Path(os.environ.get("STUDIO_ENGINE", ROOT.parent / "mcidasv" / "dist"))
RUN = Path(os.environ.get("STUDIO_RUN", ROOT / ".run"))
JAVA = os.environ.get("STUDIO_JAVA", "java")


def spawn(command, **k):
    """Starts a program without copying this process first. PROJ, once used in a thread that has ended, crashes such a copy before the program can begin."""
    exe = shutil.which(command[0])
    if not exe: raise EngineError(f"There is no program called {command[0]} on this computer. The data engine needs Java: see Install in README.md, or set STUDIO_JAVA to it")
    return subprocess.Popen([exe, *command[1:]], close_fds=False, **k)          # a full path, no folder change and close_fds=False make Python use posix_spawn


class EngineError(RuntimeError):
    """A problem reported by the data engine."""


class Engine:
    def __init__(self):
        self._lock, self._proc, self._url, self._token = threading.Lock(), None, None, None

    def _classpath(self):
        jars = sorted(DIST.glob("mcidasv-*.jar")) + sorted(DIST.glob("local-idv-*.jar"))
        if not jars:
            raise EngineError(f"This needs the data engine (a McIDAS-V build), which is not in {DIST}. See Install in README.md, or set STUDIO_ENGINE to its dist folder.")
        return os.pathsep.join([str(ROOT / "build" / "engine"), *map(str, jars), str(DIST / "*")])

    def ready(self):
        """Whether there is an engine to start."""
        return any(DIST.glob("mcidasv-*.jar"))

    def start(self):
        with self._lock:
            if self._proc and self._proc.poll() is None:
                return
            cp, classes = self._classpath(), ROOT / "build" / "engine"
            src = ROOT / "engine" / "src" / "Engine.java"
            if not (classes / "Engine.class").exists() or (classes / "Engine.class").stat().st_mtime < src.stat().st_mtime:
                classes.mkdir(parents=True, exist_ok=True)
                r = spawn([JAVA + "c", "-nowarn", "-d", str(classes), "-cp", cp, str(src)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True); said = r.communicate()[0]
                if r.returncode:
                    raise EngineError("The engine did not compile:\n" + said[-2000:])
            with socket.socket() as s:
                s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
            self._out = out = RUN / "arrays" / str(port); out.mkdir(parents=True, exist_ok=True)               # one folder each, so two engines never mix files
            self._token, self._url = secrets.token_hex(16), f"http://127.0.0.1:{port}/"
            log = open(out / "engine.log", "w")
            # UTC matters: HYDRA2 parses granule times in the JVM's default zone
            self._proc = spawn([JAVA, "-Djava.awt.headless=true", "-Duser.timezone=UTC", f"-Dmcv.userpath={RUN}", f"-Dmcv.logpath={RUN / 'mcidasv.log'}", "-Xmx" + os.environ.get("STUDIO_HEAP", "6g"), "-cp", cp, "Engine", str(port), str(out)],
                                          env={**os.environ, "STUDIO_TOKEN": self._token}, stdout=log, stderr=log, stdin=subprocess.DEVNULL)
            atexit.register(self.stop)
            for _ in range(120):
                time.sleep(0.1)
                try:
                    self._post("ping", {}); return
                except (OSError, EngineError):
                    if self._proc.poll() is not None:
                        break
            raise EngineError(f"The engine did not start. See {out / 'engine.log'}")

    def stop(self):
        if self._proc and self._proc.poll() is None:
            self._proc.terminate(); self._proc.wait(10); shutil.rmtree(self._out, ignore_errors=True)

    def _post(self, op, args):
        req = urllib.request.Request(self._url + op, data=json.dumps(args).encode(), headers={"X-Token": self._token})
        r = json.load(urllib.request.urlopen(req, timeout=600))
        if "error" in r:
            raise EngineError(r["error"])
        return r["ok"]

    def __call__(self, op, **args):
        self.start()
        return self._post(op, args)


engine = Engine()


def read(path, shape):
    """Loads an engine array and removes its file."""
    a = np.fromfile(path, dtype="<f4").reshape(shape)
    os.unlink(path)
    return a
