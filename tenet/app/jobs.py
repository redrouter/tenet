"""Persistent CLI subprocess queue. Only one server may own a runs directory."""

import asyncio
import fcntl
import json
import os
import re
import shlex
import signal
import sysconfig
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from .progress import PREFIX

CLI = (str(Path(sysconfig.get_path("scripts")) / "tenet"),)
TERMINAL = {"done", "failed", "cancelled", "interrupted"}


def now():
    return datetime.now(UTC).isoformat()


class JobManager:
    def __init__(self, runs_dir="runs", workers=1):
        if workers < 1:
            raise ValueError("workers must be positive")
        self.root = Path(runs_dir)
        self.workers = workers
        self.jobs = {}
        self.processes = {}
        self.active = {}
        self.cleanups = set()
        self.closing = False
        self.queue = asyncio.Queue()
        self.tasks = []
        self.lock = None
        self.commands = set()
        self.discovery_error = None

    def folder(self, job):
        return self.root / job["id"]

    def save(self, job):
        path = self.folder(job) / "job.json"
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(job) + "\n")
        temporary.replace(path)

    def event(self, job, kind, **data):
        with (self.folder(job) / "events.jsonl").open("a") as stream:
            stream.write(json.dumps(dict(type=kind, **data)) + "\n")

    def state(self, job, state):
        job["state"] = state
        self.save(job)
        self.event(job, "state", state=state)

    async def start(self):
        self.root.mkdir(parents=True, exist_ok=True)
        self.lock = (self.root / ".app.lock").open("a")
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self.lock.close()
            raise RuntimeError("Another app owns this runs directory") from None
        for path in sorted(self.root.glob("*/job.json")):
            job = json.loads(path.read_text())
            if job.get("id") != path.parent.name:
                raise ValueError(f"Job id does not match directory: {path.parent.name}")
            self.jobs[job["id"]] = job
            if job.get("pgid"):
                await self.stop_group(job["pgid"])
                job["pgid"] = None
                job["finished"] = job.get("finished") or now()
                self.save(job)
            if job["state"] == "running":
                job["finished"] = now()
                self.state(job, "interrupted")
        for job in sorted(self.jobs.values(), key=lambda j: j["created"]):
            if job["state"] == "queued":
                self.queue.put_nowait((job["id"], job.get("attempt", 1)))
        try:
            self.commands = await self.known_commands()
        except (OSError, RuntimeError) as exc:
            self.discovery_error = str(exc)
        self.closing = False
        self.tasks = [asyncio.create_task(self.worker()) for _ in range(self.workers)]

    async def close(self):
        # Wake idle workers only. Active workers must finish spawning and reaping.
        self.closing = True
        for task in self.tasks:
            if task not in self.active.values():
                task.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)
        await asyncio.gather(*self.cleanups, return_exceptions=True)
        if self.lock:
            self.lock.close()

    async def known_commands(self):
        """Ask the installed CLI, rather than maintain a second command registry."""
        process = await asyncio.create_subprocess_exec(
            *CLI, "--help", stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
        )
        try:
            stdout, _ = await asyncio.wait_for(process.communicate(), timeout=10)
        except TimeoutError:
            process.kill()
            await process.wait()
            raise RuntimeError("tenet --help timed out") from None
        if process.returncode:
            raise RuntimeError("tenet --help failed")
        help_text = stdout.decode(errors="replace")
        # argparse choices, or Click/Typer's Commands section.
        groups = re.findall(r"^\s{2,}\{([a-zA-Z0-9_, -]+)\}", help_text, re.M)
        if groups:
            return {name.strip() for group in groups for name in group.split(",")}
        section = re.split(r"\nCommands:\s*\n", help_text)
        if len(section) == 2:
            return set(re.findall(r"^  ([a-z][a-z0-9-]*)\s", section[1], re.M))
        raise RuntimeError("Cannot discover commands from tenet --help")

    async def submit(self, argv, label=None):
        if self.discovery_error:
            raise RuntimeError(self.discovery_error)
        if not argv or argv[0] not in self.commands:
            raise ValueError("argv must start with a known tenet command (without leading tenet)")
        argv = list(argv)
        if "--json" not in argv:
            argv.insert(argv.index("--") if "--" in argv else len(argv), "--json")
        job = dict(id=uuid4().hex, label=label, argv=argv,
                   command=shlex.join(["tenet", *argv]), state="queued", created=now(),
                   started=None, finished=None, exit_code=None, progress=None,
                   attempt=1, pgid=None)
        self.folder(job).mkdir()
        for name in ("stdout.json", "stderr.log", "events.jsonl"):
            (self.folder(job) / name).touch()
        self.jobs[job["id"]] = job
        self.state(job, "queued")
        self.queue.put_nowait((job["id"], job.get("attempt", 1)))
        return job

    @staticmethod
    def group_alive(pgid, *, killed=False):
        try:
            os.killpg(pgid, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            # macOS can deny probes while a killed leader awaits reaping.
            # Before a successful SIGKILL, assume descendants are still alive.
            return not killed

    async def stop_group(self, pgid):
        # The leader may have exited while descendants still own pipes or a GPU.
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGKILL):
            deadline = loop.time() + 2
            sent = False
            while True:
                if not sent:
                    try:
                        os.killpg(pgid, sig)
                        sent = True
                    except ProcessLookupError:
                        return
                    except PermissionError:
                        pass  # Probe for exit and retry until the deadline.
                if not self.group_alive(pgid, killed=sent and sig == signal.SIGKILL):
                    return
                if loop.time() >= deadline:
                    break
                await asyncio.sleep(0.02)
        if not sent:
            raise RuntimeError(f"Permission denied stopping process group {pgid}")
        raise RuntimeError(f"Process group {pgid} is still stopping")

    async def cancel(self, job):
        process = self.processes.get(job["id"])
        if job["state"] == "queued":
            job["finished"] = now()
            self.state(job, "cancelled")
        elif job["state"] == "running" and (process is None or process.returncode is None):
            self.state(job, "cancelled")
        # The worker owns group shutdown and reaping, even during spawn.
        while job["state"] == "cancelled" and job["id"] in self.active:
            await asyncio.sleep(0.01)
        return job

    def requeue(self, job):
        if job["state"] not in {"failed", "cancelled", "interrupted"}:
            raise ValueError("Only failed, cancelled or interrupted jobs can be requeued")
        if job["id"] in self.active or job["id"] in self.processes:
            raise ValueError("Job process is still stopping; retry shortly")
        attempt = job.get("attempt", 1)
        (self.folder(job) / "events.jsonl").replace(
            self.folder(job) / f"events.{attempt}.jsonl")
        job.pop("error", None)
        job.update(started=None, finished=None, exit_code=None, progress=None,
                   attempt=attempt + 1)
        self.state(job, "queued")
        self.queue.put_nowait((job["id"], job.get("attempt", 1)))
        return job

    async def stderr(self, job, stream):
        # Read chunks so long CLI log lines cannot overflow StreamReader's line limit.
        pending = b""
        with (self.folder(job) / "stderr.log").open("wb") as log:
            while chunk := await stream.read(8192):
                log.write(chunk)
                log.flush()
                pending += chunk
                while b"\n" in pending or len(pending) > 65536:
                    line, sep, rest = pending.partition(b"\n")
                    if not sep:
                        line, rest = pending[:65536], pending[65536:]
                    pending = rest
                    self.log_line(job, line)
            if pending:
                self.log_line(job, pending)

    def log_line(self, job, line):
        text = line.decode(errors="replace")
        if text.startswith(PREFIX):
            try:
                data = json.loads(text[len(PREFIX):])
                if (isinstance(data["step"], int) and isinstance(data["total"], int)
                        and isinstance(data["message"], str)):
                    job["progress"] = {key: data[key] for key in ("step", "total", "message")}
                    self.save(job)
                    self.event(job, "progress", **job["progress"])
                    return
            except (ValueError, KeyError, TypeError):
                pass
        self.event(job, "log", message=text)

    async def worker(self):
        while not self.closing:
            job_id, attempt = await self.queue.get()
            job = self.jobs[job_id]
            try:
                if job["state"] != "queued" or job.get("attempt", 1) != attempt:
                    continue
                job["started"] = now()
                self.state(job, "running")
                self.active[job_id] = asyncio.current_task()
                await self.run(job)
            except Exception as exc:
                self.event(job, "log", message=f"Job failed: {exc}")
                job["finished"] = now()
                self.state(job, "failed")
            finally:
                self.active.pop(job_id, None)
                self.queue.task_done()

    async def reap(self, job, process, reader):
        await process.wait()
        try:
            await asyncio.wait_for(reader, timeout=2)
        finally:
            self.processes.pop(job["id"])
            job.update(pgid=None, exit_code=process.returncode, finished=now())
            self.save(job)

    async def retry_cleanup(self, job, process, reader):
        # Each stop_group attempt has bounded SIGINT and SIGKILL retry windows.
        while True:
            await asyncio.sleep(0.25)
            try:
                await self.stop_group(process.pid)
                break
            except RuntimeError:
                if self.closing:
                    # Leave the group recorded for startup recovery.
                    reader.cancel()
                    await asyncio.gather(reader, return_exceptions=True)
                    return
        await self.reap(job, process, reader)

    async def run(self, job):
        with (self.folder(job) / "stdout.json").open("wb") as output:
            process = await asyncio.create_subprocess_exec(
                *CLI, *job["argv"], stdout=output, stderr=asyncio.subprocess.PIPE,
                env={**os.environ, "TENET_JOB_ID": job["id"]}, start_new_session=True,
            )
            self.processes[job["id"]] = process
            job["pgid"] = process.pid
            self.save(job)
            reader = asyncio.create_task(self.stderr(job, process.stderr))
            # Process.wait() can wait for inherited pipes after the leader exits.
            while not self.closing and process.returncode is None and job["state"] == "running":
                await asyncio.sleep(0.02)
            try:
                await self.stop_group(process.pid)
            except RuntimeError as exc:
                action = "Cancellation" if job["state"] == "cancelled" else "Cleanup"
                job["error"] = f"{action} failed: {exc}"
                self.event(job, "log", message=job["error"])
                self.state(job, "failed")
                task = asyncio.create_task(self.retry_cleanup(job, process, reader))
                self.cleanups.add(task)
                task.add_done_callback(self.cleanups.discard)
                return
            await self.reap(job, process, reader)
        if job["state"] == "cancelled":
            return
        if self.closing:
            self.state(job, "interrupted")
            return
        valid_json = False
        if process.returncode == 0:
            try:
                valid_json = isinstance(json.loads(
                    (self.folder(job) / "stdout.json").read_text()), dict)
            except (OSError, ValueError):
                pass
            if not valid_json:
                self.event(job, "log", message="Command did not produce a JSON envelope")
        self.state(job, "done" if process.returncode == 0 and valid_json else "failed")
