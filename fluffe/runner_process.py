"""
runner_process.py -- runs the series in its own process.

Why a separate process: the motion loop sends a set-point to the arm every
few milliseconds. In the GUI's process, drawing plots and tables would
compete with that loop for Python's interpreter lock and make the timing
uneven. A child process has its own interpreter, so the GUI can be as busy
as it likes.

RunnerHandle is the GUI's side:
    start(request)     launch the child (a Series-, Zero-, Move- or FlumeRequest)
    poll()             -> list of (kind, data) events since the last call
    stop() / estop()   set the flags the runner checks
    answer(id, yes)    reply to an "ask" event
The child stops gracefully by itself if the GUI process disappears.

`inline=True` runs the runner in a thread of the current process instead
(same interface); useful for debugging.
"""

from __future__ import annotations

import multiprocessing as mp
import queue
import threading
import time

from .runner import (Control, FlumeRequest, FlumeRunner, MoveRequest, MoveRunner,
                     NeutralRequest, NeutralRunner, SeriesRunner, ZeroRequest,
                     ZeroRunner)

_JOBS = {ZeroRequest: ZeroRunner, MoveRequest: MoveRunner, FlumeRequest: FlumeRunner,
         NeutralRequest: NeutralRunner}


def _serve(request, events, commands, stop, estop, watch_parent):
    """Body of the child process (or thread)."""
    answers = {}
    ask_id = [0]

    def emit(kind, data):
        events.put((kind, data))

    def ask(title, text):
        """Send the question to the GUI and wait for the reply."""
        ask_id[0] += 1
        qid = ask_id[0]
        emit("ask", {"id": qid, "title": title, "text": text})
        while qid not in answers:
            if stop.is_set() or estop.is_set():
                return False
            try:
                kind, key, value = commands.get(timeout=0.1)
                if kind == "answer":
                    answers[key] = value
            except queue.Empty:
                pass
        return answers.pop(qid)

    if watch_parent:
        def watchdog():     # GUI gone -> wind down gracefully
            parent = mp.parent_process()
            while parent is not None and parent.is_alive():
                time.sleep(1.0)
            stop.set()
        threading.Thread(target=watchdog, daemon=True).start()

    job = _JOBS.get(type(request), SeriesRunner)
    job(request, emit, Control(stop, estop, ask)).run()


class RunnerHandle:
    def __init__(self, inline: bool = False):
        self.inline = inline
        self._worker = None
        if inline:
            self._events, self._commands = queue.Queue(), queue.Queue()
            self._stop, self._estop = threading.Event(), threading.Event()
        else:
            ctx = mp.get_context("spawn")
            self._events, self._commands = ctx.Queue(), ctx.Queue()
            self._stop, self._estop = ctx.Event(), ctx.Event()
            self._ctx = ctx

    def start(self, request) -> None:
        if self.running:
            raise RuntimeError("a job is already running")
        self._stop.clear()
        self._estop.clear()
        args = (request, self._events, self._commands, self._stop, self._estop,
                not self.inline)
        if self.inline:
            self._worker = threading.Thread(target=_serve, args=args, daemon=True)
        else:
            self._worker = self._ctx.Process(target=_serve, args=args, daemon=True)
        self._worker.start()

    @property
    def running(self) -> bool:
        return self._worker is not None and self._worker.is_alive()

    def poll(self) -> list:
        out = []
        while True:
            try:
                out.append(self._events.get_nowait())
            except queue.Empty:
                return out

    def stop(self) -> None:
        self._stop.set()

    def estop(self) -> None:
        self._estop.set()

    def answer(self, ask_id: int, value: bool) -> None:
        self._commands.put(("answer", ask_id, bool(value)))

    def join(self, timeout=None) -> None:
        if self._worker is not None:
            self._worker.join(timeout)
