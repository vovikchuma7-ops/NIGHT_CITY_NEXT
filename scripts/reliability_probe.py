"""Isolated reliability experiment. No model, user profile or production DB.

Run from the repository root with Python 3.11, websockets >=15 and uvicorn
with websockets-sansio support. The optional DBOS mode requires
DBOS 3.9.0 on the probe's import path only. Each launch creates a new run.
The failure injector exits only the dedicated child spawned for a crash case.
"""
import argparse
import asyncio
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import secrets
import socket
import sqlite3
import sys
import threading
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
CRASH = 73


def log(folder, name, event):
    with (folder / f"{name}.log").open("a", encoding="utf8") as stream:
        stream.write(event + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def events(folder, name):
    path = folder / f"{name}.log"
    return path.read_text(encoding="utf8").splitlines() if path.exists() else []


def effect(folder, name):
    """Compare blind retry against a verified, create-only local artifact."""
    log(folder, name, "enter-B")
    if name == "guarded":
        path = folder / "result.bin"
        expected = b"guarded:revision-1:input-42"
        try:
            with path.open("xb") as stream:
                stream.write(expected)
                stream.flush()
                os.fsync(stream.fileno())
        except FileExistsError:
            if path.read_bytes() != expected:
                raise ValueError("unknown artifact")
            log(folder, name, "reused")
            return
    log(folder, name, "B")


def fail_here(folder, name, phase):
    if phase == "crash" and name in ("blind", "guarded", "checkpoint"):
        if mp.parent_process() is None:
            raise RuntimeError("not a child")
        os._exit(CRASH)


def dbos_executor(folder, phase, gates):
    from dbos import DBOS, SetWorkflowID

    DBOS(config={
        "name": "night-city-probe", "application_version": "lab-1",
        "system_database_url": "sqlite:///" + (folder / "system.sqlite").as_posix(),
        "enable_otlp": False, "max_executor_threads": 4, "log_level": "WARNING",
    })

    @DBOS.step()
    def first(name):
        log(folder, name, "A")
        if name in gates and name != "boundary" and not gates[name].wait(25):
            raise TimeoutError(name)
        log(folder, name, "end-A")
        return "input-42"

    @DBOS.step()
    def second(name, token):
        if token != "input-42":
            raise ValueError(token)
        effect(folder, name)
        fail_here(folder, name, phase)

    @DBOS.workflow()
    def job(name):
        token = first(name)
        if name == "checkpoint":
            fail_here(folder, name, phase)
        if name == "boundary" and not gates[name].is_set():
            # Test-only barrier between two durable steps.
            log(folder, name, "checkpoint")
            if not gates[name].wait(25):
                raise TimeoutError(name)
        second(name, token)
        return name

    def submit(name):
        with SetWorkflowID(name):
            queue.enqueue(job, name)

    async def status(name):
        item = await DBOS.get_workflow_status_async(name)
        return item.status if item else "missing"

    DBOS.launch()
    queue = DBOS.register_queue("heavy", global_concurrency=1, polling_interval_sec=0.1)
    return SimpleNamespace(submit=submit, status=status, stop=DBOS.cancel_workflow,
                           resume=lambda name: DBOS.resume_workflow(name, queue_name="heavy"),
                           close=DBOS.destroy)


async def wait_for(check, timeout=15):
    async with asyncio.timeout(timeout):
        while not check():
            await asyncio.sleep(0.04)


async def experiment(folder, db, phase, case, gates):
    import uvicorn
    from fastapi import FastAPI
    from websockets.asyncio.client import connect
    from jarvis.core.events import Event, EventKind
    from jarvis.server.ws import websocket_endpoint

    result = {}

    async def completed(name):
        async with asyncio.timeout(15):
            while await db.status(name) != "SUCCESS":
                await asyncio.sleep(0.05)

    async def handle(text, attachments=None):
        if text not in {"blind", "guarded", "detach", "stop", "pause", "queued",
                        "checkpoint", "waiting", "wire-stop"}:
            raise ValueError(text)
        try:
            if db:
                await asyncio.to_thread(db.submit, text)
                while True:
                    status = await db.status(text)
                    if status in ("SUCCESS", "CANCELLED", "ERROR"):
                        log(folder, text, status)
                        break
                    await asyncio.sleep(0.05)
            else:
                log(folder, text, "A")
                if text in gates:
                    await wait_for(gates[text].is_set, 25)
                log(folder, text, "end-A")
                if text == "checkpoint":
                    fail_here(folder, text, phase)
                effect(folder, text)
                fail_here(folder, text, phase)
        except asyncio.CancelledError:
            log(folder, text, "observer-cancelled")
            raise
        yield Event(EventKind.DONE)

    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    app.state.orchestrator = SimpleNamespace(handle_user_message=handle)
    app.state.memory = app.state.agents = None
    app.state.cfg = SimpleNamespace(A=SimpleNamespace(name="probe"),
                                    model=SimpleNamespace(provider="local", model="fixture"))
    route = "/" + secrets.token_hex(20)
    app.websocket(route)(websocket_endpoint)
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    url = f"ws://127.0.0.1:{sock.getsockname()[1]}{route}"
    server = uvicorn.Server(uvicorn.Config(app, log_level="warning", access_log=False,
                                            lifespan="off", ws="websockets-sansio"))
    serving = asyncio.create_task(server.serve(sockets=[sock]))
    await wait_for(lambda: server.started or serving.done())
    if serving.done():
        await serving
        raise RuntimeError("server stopped")

    async def receive(ws, kind, contains=""):
        async with asyncio.timeout(10):
            while True:
                msg = json.loads(await ws.recv())
                if msg["type"] == kind and contains in msg.get("text", ""):
                    return msg.get("text", "")
                if msg["type"] == "error":
                    raise RuntimeError(msg)

    async def start(ws, name):
        await receive(ws, "info")
        await ws.send(json.dumps({"type": "chat", "text": name}))
        await receive(ws, "user")

    try:
        if phase == "recover":
            if db:
                # No resubmission. Launch must recover the pending job.
                await completed(case)
                if case == "checkpoint":
                    await completed("waiting")
                result["recovered"] = True
                result["before_retry"] = events(folder, case)
                await asyncio.to_thread(db.submit, case)
                await asyncio.sleep(0.5)
                result["resubmit_status"] = await db.status(case)
            else:
                await asyncio.sleep(1)
                result["before_retry"] = events(folder, case)
                result["recovered"] = result["before_retry"].count("enter-B") > int(case != "checkpoint")
                async with connect(url, proxy=None) as ws:
                    await start(ws, case)
                    await receive(ws, "done")
            if case == "checkpoint":
                result["waiting"] = events(folder, "waiting")
        elif phase == "crash":
            async with connect(url, proxy=None) as ws, connect(url, proxy=None) as other:
                await start(ws, case)
                if case == "checkpoint":
                    await wait_for(lambda: "A" in events(folder, case))
                    if db:
                        # Separate SDK submission, not a second chat turn.
                        await asyncio.to_thread(db.submit, "waiting")
                        if await db.status("waiting") != "ENQUEUED":
                            raise RuntimeError("not queued")
                    else:
                        await start(other, "waiting")
                        await receive(other, "info", "очереди")
                    log(folder, case, "waiting-queued")
                    gates[case].set()
                await receive(ws, "done")
                raise RuntimeError("fault not reached")
        else:
            async with connect(url, proxy=None) as ws:
                await start(ws, "detach")
                await wait_for(lambda: "A" in events(folder, "detach"))
            await wait_for(lambda: "observer-cancelled" in events(folder, "detach"))
            gates["detach"].set()
            if db:
                await completed("detach")
            result["after_disconnect"] = events(folder, "detach")

            async with connect(url, proxy=None) as ws, connect(url, proxy=None) as other:
                await start(ws, "stop")
                await wait_for(lambda: "A" in events(folder, "stop"))
                await start(other, "queued")
                await receive(other, "info", "очереди")
                if events(folder, "queued"):
                    raise RuntimeError("second client bypassed turn lock")
                if db:
                    await asyncio.to_thread(db.stop, "stop")
                await ws.send('{"type":"cancel"}')
                await receive(ws, "info", "user request")
                gates["stop"].set()
                await receive(other, "done")
                result["stop_status"] = await db.status("stop") if db else "cancel acknowledged"
                result["stop"] = events(folder, "stop")
                result["queued"] = events(folder, "queued")

            async with connect(url, proxy=None) as ws:
                await start(ws, "pause")
                await wait_for(lambda: "A" in events(folder, "pause"))
                for action in ("pause", "resume"):
                    await ws.send(json.dumps({"type": action}))
                    result[action + "_wire"] = await receive(ws, "error")
                if db:
                    # Cooperative pause experiment using SDK cancel + resume.
                    await asyncio.to_thread(db.stop, "pause")
                gates["pause"].set()
                await receive(ws, "done")
                if db:
                    await wait_for(lambda: "end-A" in events(folder, "pause"))
                    await asyncio.sleep(0.5)
                    result["before_resume"] = [await db.status("pause"), events(folder, "pause")]
                    await asyncio.to_thread(db.resume, "pause")
                    await completed("pause")
                result["pause"] = events(folder, "pause")
            if db:
                async with connect(url, proxy=None) as ws:
                    await start(ws, "wire-stop")
                    await wait_for(lambda: "A" in events(folder, "wire-stop"))
                    await ws.send('{"type":"cancel"}')
                    await receive(ws, "info", "user request")
                    gates["wire-stop"].set()
                    await completed("wire-stop")
                    result["wire_only_cancel"] = events(folder, "wire-stop")
                await asyncio.to_thread(db.submit, "boundary")
                await wait_for(lambda: "checkpoint" in events(folder, "boundary"))
                await asyncio.to_thread(db.stop, "boundary")
                gates["boundary"].set()
                await asyncio.sleep(0.6)
                result["paused_boundary"] = [await db.status("boundary"), events(folder, "boundary")]
                await asyncio.to_thread(db.resume, "boundary")
                await completed("boundary")
                result["resumed_boundary"] = events(folder, "boundary")
    finally:
        server.should_exit = True
        await asyncio.wait_for(serving, 5)
    return result


def child(folder, engine, phase, case):
    sys.path.insert(0, str(ROOT))
    os.chdir(folder)
    gates = {name: threading.Event() for name in ("detach", "stop", "pause", "boundary", "wire-stop")}
    if phase == "crash":
        gates["checkpoint"] = threading.Event()
    db = dbos_executor(folder, phase, gates) if engine == "dbos" else None
    try:
        result = asyncio.run(experiment(folder, db, phase, case, gates))
    finally:
        if db:
            db.close()
    if db:
        with sqlite3.connect(folder / "system.sqlite") as conn:
            result["journal"] = conn.execute("pragma journal_mode").fetchone()[0]
            result["integrity"] = conn.execute("pragma integrity_check").fetchone()[0]
    (folder / "observed.json").write_text(json.dumps(result, indent=2), encoding="utf8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("engine", choices=["current", "dbos"])
    args = parser.parse_args()
    out = ROOT / "backups" / ("probe-" + args.engine + "-" + secrets.token_hex(6))
    out.mkdir(parents=True)
    print(out, flush=True)
    report = {"engine": args.engine, "sqlite": sqlite3.sqlite_version}
    if args.engine == "dbos":
        from importlib.metadata import version
        report["dbos"] = version("dbos")
    ctx = mp.get_context("spawn")
    for case in ("controls", "checkpoint", "blind", "guarded"):
        folder = out / case
        folder.mkdir()
        record = report[case] = {}
        for phase in (["controls"] if case == "controls" else ["crash", "recover"]):
            proc = ctx.Process(target=child, args=(folder, args.engine, phase, case))
            tick = time.monotonic()
            proc.start()
            proc.join(65)
            if proc.is_alive():
                proc.terminate()
                proc.join()
                raise TimeoutError(phase)
            record[phase] = {"exit": proc.exitcode, "seconds": round(time.monotonic()-tick, 3),
                             "events": events(folder, case)}
            print(case, phase, record[phase], flush=True)
            if proc.exitcode != (CRASH if phase == "crash" else 0):
                raise RuntimeError(phase)
        record.update(json.loads((folder / "observed.json").read_text(encoding="utf8")))
        if case == "guarded":
            record["sha256"] = hashlib.sha256((folder / "result.bin").read_bytes()).hexdigest()
            if record["recover"]["events"].count("B") != 1 or "reused" not in record["recover"]["events"]:
                raise RuntimeError("artifact was not safely reconciled")
        if args.engine == "dbos" and record["integrity"] != "ok":
            raise RuntimeError("SQLite integrity check failed")
        (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    # A completed experiment can document failures of the system under test.
    # Never report process exit 0 as acceptance of an engine.
    controls = report["controls"]
    report["observed"] = {
        "disconnect_completed": "B" in controls["after_disconnect"],
        "chat_cancel_blocked_B": "B" not in controls.get("wire_only_cancel", controls["stop"]),
        "second_client_completed": controls["queued"].count("B") == 1,
        "checkpoint_recovered": report["checkpoint"]["recovered"],
        "waiting_completed": report["checkpoint"]["waiting"].count("B") == 1,
        "checkpoint_A_calls": report["checkpoint"]["recover"]["events"].count("A"),
        "blind_B_writes": report["blind"]["recover"]["events"].count("B"),
        "guarded_B_writes": report["guarded"]["recover"]["events"].count("B"),
    }
    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
