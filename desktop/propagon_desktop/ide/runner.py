"""Runs a program or the console, in the app or in any Python environment (standard library only).

``runner.py run FILE BOX PATHS ARGS...`` runs a program; ``runner.py console BOX PATHS`` answers pieces of
code and keeps their variables. BOX is a folder through which the window and this process talk: the
output goes to ``output.txt``, figures to ``figure_*.png``; ``in/`` receives input, one file per message.
"""
import ast
import builtins
import json
import os
import sys
import threading
import time
import traceback
import warnings

SHOWN = 200                                        # variables in the window
HIDDEN = ("module", "function", "type", "builtin_function_or_method", "ABCMeta")      # kinds that are not listed


class Box:
    def __init__(self, folder):
        self.folder, self.n = folder, 0
        os.makedirs(os.path.join(folder, "in"), exist_ok=True)

    def read(self, wait=True):
        """The next message, or None when there is none and ``wait`` is false."""
        f = os.path.join(self.folder, "in", f"{self.n}.json")
        while not os.path.exists(f):
            if not wait:
                return None
            time.sleep(0.03)
        with open(f, encoding="utf-8") as h:
            m = json.load(h)
        self.n += 1
        return m

    def tell(self, **state):
        f = os.path.join(self.folder, "state.json")
        with open(f + ".new", "w", encoding="utf-8") as h:
            json.dump(state, h)
        for _ in range(50):                        # Windows refuses while the window reads the old one
            try:
                return os.replace(f + ".new", f)
            except PermissionError:
                time.sleep(0.02)


def _streams(folder):
    if sys.stdout is None:                         # a Windows app without a console
        sys.stdout = sys.stderr = open(os.path.join(folder, "output.txt"), "a", encoding="utf-8", buffering=1)
    else:
        for s in (sys.stdout, sys.stderr):
            s.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
    if sys.platform == "win32":                    # lets processes of the program find its functions in the packaged app too
        from multiprocessing import spawn
        spawn.WINEXE = False


def _paths(text):
    for p in json.loads(text):                     # behind the environment's own packages, which win
        if p not in sys.path:
            sys.path.append(p)
    warnings.filterwarnings("ignore", message="FigureCanvasAgg is non-interactive")      # its figure appears in the window


def _asker(box):
    def ask(prompt=""):
        print(prompt, end="", flush=True)
        box.tell(asking=str(prompt))
        try:
            text = box.read()["text"]
        finally:
            box.tell(asking=None)
        print(text)
        return text
    return ask


def _figures(folder, first=1):
    """Save the open figures of matplotlib and close them; returns the next number."""
    plt = sys.modules.get("matplotlib.pyplot")
    if plt:
        for i in plt.get_fignums():
            plt.figure(i).savefig(os.path.join(folder, f"figure_{first}.png"), dpi=150)
            first += 1
        plt.close("all")
    return first


def _hint(e):
    if isinstance(e, ModuleNotFoundError):
        name = (e.name or "").split(".")[0]
        print(f"\nThis environment has no package {name!r}. Choose or create an environment with it: Environments, above the editor.")


def _own_trace(e):
    """The traceback without the lines of this file."""
    tb = e.__traceback__
    while tb and tb.tb_frame.f_code.co_filename in (__file__, "<frozen runpy>", _own_trace.__code__.co_filename):
        tb = tb.tb_next
    traceback.print_exception(type(e), e, tb)


def _place(file, _seen={}):
    """One name for a file, however it is written."""
    if file not in _seen:
        _seen[file] = os.path.normcase(os.path.realpath(file)) if not file.startswith("<") else file
    return _seen[file]


def _codes(code):
    yield code
    for c in code.co_consts:
        if hasattr(c, "co_code"):
            yield from _codes(c)


def _lines(code):
    import dis
    return {n for _, n in dis.findlinestarts(code) if n}


class Debugger:
    """Stops the main thread at the marked lines, and wherever a step ends. While it waits, the window
    sees where the program is and its variables; its messages move the program on, look at another level
    of the calls, or evaluate something there."""

    def __init__(self, box, folder, breaks):
        self.box, self.folder, self.n = box, _place(folder) + os.sep, 0
        self.any, self.at = False, frozenset()        # what a step waits for: the next line anywhere, or in these frames
        self.mark(breaks)

    def mark(self, breaks):
        """``breaks``: [[file, [lines]]]. A mark on a line without code moves to the next line that has some."""
        self.breaks, self.inside = {}, {}
        for file, lines in breaks:
            try:
                with open(file, "rb") as f:
                    real = sorted(set().union(*map(_lines, _codes(compile(f.read(), file, "exec")))))
            except (OSError, SyntaxError, ValueError):
                continue
            got = {next((n for n in real if n >= line), None) for line in lines} - {None}
            if got:
                self.breaks[_place(file)] = got

    def _stops(self, code):
        """Whether there is a mark in this function."""
        if code not in self.inside:
            self.inside[code] = bool(self.breaks.get(_place(code.co_filename), frozenset()) & _lines(code))
        return self.inside[code]

    def _own(self, code):
        file = _place(code.co_filename)
        return file in self.breaks or (file.startswith(self.folder) and "site-packages" not in file)

    def trace(self, frame, event, arg):
        code = frame.f_code
        return self.line if self._stops(code) or (self.any and self._own(code)) else None

    def line(self, frame, event, arg):
        if event == "line" and ((self.any and self._own(frame.f_code)) or frame in self.at or frame.f_lineno in self.breaks.get(_place(frame.f_code.co_filename), ())):
            self.wait(frame)
        return self.line

    def _stack(self, frame):
        out = []
        while frame and frame.f_code is not run.__code__:      # below it is only what started the program
            if not frame.f_code.co_filename.startswith("<frozen"):
                out.append(frame)
            frame = frame.f_back
        return out

    def wait(self, frame, stack=None, error=None):
        sys.stdout.flush()
        stack = stack or self._stack(frame)
        level, answer = 0, None
        while True:
            f, line = stack[level] if isinstance(stack[level], tuple) else (stack[level], stack[level].f_lineno)
            names = [n for n in list(f.f_locals) if not n.startswith("__") and type(f.f_locals[n]).__name__ not in HIDDEN]
            self.n += 1
            self.box.tell(paused=dict(n=self.n, level=level, file=f.f_code.co_filename, line=line, error=error, answer=answer,
                                      stack=[[q.f_code.co_name, q.f_code.co_filename, k] for q, k in (s if isinstance(s, tuple) else (s, s.f_lineno) for s in stack[:60])],
                                      variables=[[n, *_describe(f.f_locals[n])] for n in names[:SHOWN]]))
            m = self.box.read()
            if "level" in m:
                level, answer = max(0, min(len(stack) - 1, m["level"])), None
            elif "code" in m:
                answer = [m["code"], self._evaluate(m["code"], f)]
            elif "go" in m:
                break
        self.box.tell(paused=None)
        self.mark(m.get("breaks", []))
        self.any = m["go"] == "into"
        frames = [] if error else [f for f in self._stack(frame) if f is frame or self._own(f.f_code)]
        self.at = frozenset(frames if m["go"] == "over" else frames[1:] if m["go"] == "out" else ())
        for f in frames:                           # they started before the step or the mark was wanted
            f.f_trace = self.line if self.any or f in self.at or self._stops(f.f_code) else None

    def _evaluate(self, code, frame):
        try:
            try:
                return repr(eval(compile(code.strip(), "<console>", "eval"), frame.f_globals, frame.f_locals))[:4000]
            except SyntaxError:
                exec(compile(code, "<console>", "exec"), frame.f_globals, frame.f_locals)
                return ""
        except BaseException as e:
            return "".join(traceback.format_exception_only(type(e), e)).strip()


def _debugger(box, folder, file):
    """The debugger when the window asked for one: it left the marks in ``breaks.json``."""
    f = os.path.join(folder, "breaks.json")
    if not os.path.exists(f):
        return None
    with open(f, encoding="utf-8") as h:
        return Debugger(box, os.path.dirname(os.path.abspath(file)), json.load(h))


def _failed_at(e):
    """The calls that led to an error, the last one first."""
    out, tb = [], e.__traceback__
    while tb:
        if tb.tb_frame.f_code is not run.__code__ and not tb.tb_frame.f_code.co_filename.startswith("<frozen"):
            out.insert(0, (tb.tb_frame, tb.tb_lineno))
        tb = tb.tb_next
    return out


def run(file, folder, paths, *args):
    import runpy
    box = Box(folder)
    debugger = _debugger(box, folder, file)
    _streams(folder)
    _paths(paths)
    builtins.input = _asker(box)
    sys.argv = [file, *args]
    sys.path.insert(0, os.path.dirname(os.path.abspath(file)))
    code = 0
    try:
        if debugger:
            sys.settrace(debugger.trace)
        runpy.run_path(file, run_name="__main__")
    except SystemExit as e:
        code = e.code if isinstance(e.code, int) else int(bool(e.code))
        if isinstance(e.code, str):
            print(e.code)
    except BaseException as e:
        sys.settrace(None)
        _own_trace(e)
        _hint(e)
        code = 1
        if debugger and (stack := _failed_at(e)):
            level = next((i for i, (f, _) in enumerate(stack) if debugger._own(f.f_code)), 0)
            debugger.wait(None, stack[level:], error="".join(traceback.format_exception_only(type(e), e)).strip())
    sys.settrace(None)
    _figures(folder)
    sys.stdout.flush()
    return code


def _describe(v):
    t = type(v).__name__
    shape = getattr(v, "shape", None)
    if isinstance(shape, tuple):
        size = " x ".join(map(str, shape)) or "one value"
        text = f"{getattr(v, 'dtype', '')}"
        try:
            if v.size == 1:
                text += f" {v.item()!r}"
            elif v.dtype.kind in "fiu" and v.size < 5_000_000:
                text += f", {v.min():.4g} to {v.max():.4g}"
        except Exception:
            pass
        return [t, size, text]
    size = str(len(v)) if isinstance(v, (str, bytes, list, tuple, dict, set)) else ""
    try:
        text = repr(v) if not isinstance(v, (list, tuple, dict, set)) or len(v) < 200 else type(v).__name__ + " …"
    except Exception:
        text = ""
    return [t, size, " ".join(text[:200].split())]


def console(folder, paths):
    box = Box(folder)
    _streams(folder)
    _paths(paths)
    sys.path.insert(0, os.getcwd())
    sys.argv = [""]
    main = type(sys)("__main__")
    sys.modules["__main__"] = main
    space, figure, busy = main.__dict__, 1, threading.Event()
    space["__builtins__"] = builtins
    waiting, ready = [], threading.Condition()

    def listen():
        import _thread
        while True:
            m = box.read()
            if m.get("interrupt"):
                if busy.is_set():
                    _thread.interrupt_main()
                continue
            with ready:
                waiting.append(m)
                ready.notify()

    def take(kind):
        with ready:
            while not any(kind in m for m in waiting):
                ready.wait(0.2)                    # short, so that an interrupt gets through on Windows
            m = next(m for m in waiting if kind in m)
            waiting.remove(m)
            return m
    done = 0

    def state(**k):
        names = [n for n, v in space.items() if not n.startswith("_") and type(v).__name__ not in HIDDEN]
        box.tell(**{**dict(done=done, busy=busy.is_set(), asking=None, figures=figure - 1, variables=[[n, *_describe(space[n])] for n in names[:SHOWN]]), **k})

    def ask(prompt=""):
        print(prompt, end="", flush=True)
        state(asking=str(prompt))
        text = take("text")["text"]
        print(text)
        state()
        return text
    builtins.input = ask
    threading.Thread(target=listen, daemon=True).start()
    state()
    while True:
        try:
            m = take("code")
        except KeyboardInterrupt:
            continue
        busy.set()
        state()
        for i, line in enumerate(m["code"].strip("\n").split("\n")[:40]):
            print("... " * bool(i) + ">>> " * (not i) + line)
        try:
            tree = ast.parse("\n" * (m.get("line", 1) - 1) + _dedent(m["code"]), m.get("name", "<console>"))
            last = ast.Expression(tree.body.pop().value) if tree.body and isinstance(tree.body[-1], ast.Expr) else None
            exec(compile(tree, m.get("name", "<console>"), "exec"), space)
            if last is not None:
                value = eval(compile(last, m.get("name", "<console>"), "eval"), space)
                if value is not None:
                    space["_"] = value
                    print(repr(value))
        except KeyboardInterrupt:
            print("Stopped")
        except SystemExit:
            print("The console goes on; Restart gives a fresh one.")
        except BaseException as e:
            _own_trace(e)
            _hint(e)
        busy.clear()
        try:
            figure = _figures(folder, figure)
        except Exception:
            traceback.print_exc()
        sys.stdout.flush()
        done += 1
        state()


def _dedent(code):
    import textwrap
    return textwrap.dedent(code)


def main(argv):
    return run(*argv[1:]) if argv[0] == "run" else console(*argv[1:])


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path[:] = [p for p in sys.path if os.path.abspath(p or ".") != here]        # this folder is not the program's
    sys.exit(main(sys.argv[1:]))
