"""Stand-ins for the B2 resource tests: a job engine whose stages call a capability through contract.run, and
capabilities with a GPU, a CPU and a hosted backend (loaded by workers through LUIGI_JOB_ENGINES)."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from luigi import net
from luigi.edit import backends as B
from luigi.edit.contract import Capability, Output, run
from luigi.jobs import Engine

HOSTED = B.Backend("fal", "key:FAL_KEY")


def _mark(ctx, name):
    with open(ctx.dir / "runs.txt", "a") as f:
        f.write(name + "\n")


def runs(job_dir: Path) -> list[str]:
    p = Path(job_dir) / "runs.txt"
    return p.read_text().split() if p.exists() else []


class _Base(Capability):
    version = "1"
    defaults = {"tag": "", "tracker": "big", "width": 512, "height": 512, "sleep": 0.0, "child": False, "send": ""}

    def execute(self, inputs, params, backend, work):
        if params["child"]:  # a long ML-like child process the watchdog can stop
            p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
            t0 = time.time()
            while p.poll() is None and time.time() - t0 < 25:
                time.sleep(0.1)
            if p.returncode not in (0, None):
                from luigi.edit.contract import CapabilityError

                raise CapabilityError(f"{self.name}: worker stopped (exit {p.returncode})")
        if params["send"]:
            net._egress("upload", params["send"], "PUT", 1234)
        time.sleep(float(params["sleep"]))
        out = work / "out.json"
        out.write_text(json.dumps({"cap": self.name, "backend": backend.name, "params": params}))
        return Output(files={"out": out}, metrics={"backend": backend.name, "tracker": params["tracker"], "width": params["width"]})


class GpuCap(_Base):
    name = "b2gpu"
    backends = (B.LOCAL_MPS, B.LOCAL_CPU)


class HeavyCap(_Base):
    name = "matte_b2"  # treated as heavy GPU through scheduler.HEAVY_GPU (the test adds it)
    backends = (B.LOCAL_MPS, B.LOCAL_CPU)


class HostedCap(_Base):
    name = "b2hosted"
    backends = (HOSTED,)


class LocalCap(_Base):
    name = "b2local"
    backends = (B.LOCAL,)


class NestCap(_Base):
    """Calls b2gpu inside its own GPU work, as colour calls faces."""
    name = "b2nest"
    backends = (B.LOCAL_MPS, B.LOCAL_CPU)

    def execute(self, inputs, params, backend, work):
        inner = run("b2gpu", {"src": inputs["src"]}, {"tag": "inner"})
        out = super().execute(inputs, params, backend, work)
        out.metrics["inner"] = inner.backend
        return out


class ResEngine(Engine):
    """Stages a, b, c; options["calls"][stage] = [capability, params] to run in that stage."""

    kind = "test.res"

    def stages(self, options):
        return ["a", "b", "c"]

    def run_stage(self, name, ctx):
        _mark(ctx, name)
        call = (ctx.options.get("calls") or {}).get(name)
        out = {"stage": name}
        if call:
            src = Path(ctx.options["src"])
            r = run(call[0], {"src": src}, call[1])
            out.update(r.metrics)
        return out


def engines() -> str:
    return "test.res=b2_engines:ResEngine"


def pythonpath() -> str:
    here = Path(__file__).parent
    return os.pathsep.join([str(here), str(here.parent)])
