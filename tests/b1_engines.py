"""Stand-in job engines for the B1 job tests (loaded by workers through LUIGI_JOB_ENGINES)."""
import time

from luigi.jobs import Engine


def _mark(ctx, name):
    with open(ctx.dir / "runs.txt", "a") as f:
        f.write(name + "\n")


def runs(job_dir):
    p = job_dir / "runs.txt"
    return p.read_text().split() if p.exists() else []


class SleepEngine(Engine):
    kind = "test.sleep"

    def stages(self, options):
        return ["a", "b", "c"]

    def run_stage(self, name, ctx):
        _mark(ctx, name)
        ctx.story(f"{'abc'.index(name) + 1} of 3: stage {name}")
        (ctx.dir / f"{name}.txt").write_text(name)
        ctx.preview(ctx.dir / f"{name}.txt", f"preview after {name}")
        time.sleep(float(ctx.options.get("sleep", {}).get(name, 0)))
        return {"stage": name, "rev": ctx.revision, "sha": ctx.sha256}


class PaidEngine(Engine):
    kind = "test.paid"

    def stages(self, options):
        return ["prep", "generate", "finish"]

    def run_stage(self, name, ctx):
        _mark(ctx, name)
        if name == "generate":
            led = ctx.ledger()
            rid = led.reserve(0.5, "fake:gen key123")
            with open(ctx.dir / "submissions.txt", "a") as f:
                f.write("submitted\n")
            if ctx.options.get("request"):
                led.submitted(rid, {"status_url": "https://queue.example/req/1"})
            time.sleep(float(ctx.options.get("sleep", 0)))
            led.settle(rid, "fake gen", 0.5, provider="fake")
        return {"stage": name}

    def poll(self, row, ctx):
        return {"usd": 0.5} if ctx.options.get("pollable") else None


class AskEngine(Engine):
    kind = "test.ask"

    def stages(self, options):
        return ["ask", "after"]

    def run_stage(self, name, ctx):
        _mark(ctx, name)
        if name == "ask":
            hook = ctx.decide("hook", "Which hook?", ["A", "B"], default="A", blocking=False)
            end = ctx.decide("endcard", "Which end card?", ["logo", "offer"], blocking=True)
            return {"hook": hook, "end": end}
        return {"done": True}
