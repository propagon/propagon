"""The Code workspace without the window: programs, console, suggestions, files, environments."""
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

DESKTOP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DESKTOP))
from propagon_desktop import scripts, server  # noqa: E402
from propagon_desktop.ide import envs, runner  # noqa: E402


@pytest.fixture
def api(tmp_path):
    (tmp_path / "project").mkdir()
    (tmp_path / "project" / "helper.py").write_text('def triple(x):\n    """Three times x."""\n    return 3 * x\n')

    class Fixed(server.Dialogs):
        def open_file(self, types):
            return str(tmp_path / "mine.py")

        def save_file(self, name, types):
            return str(tmp_path / name)

        def choose_folder(self):
            return str(tmp_path / "project")
    a = server.Api(Fixed(), maps_dir=tmp_path / "maps", state_dir=tmp_path / "state")
    a.tmp = tmp_path
    yield a
    a.shutdown()


def wait(api, answer=None):
    end = time.time() + 120
    while (s := api.code_state())["running"] and time.time() < end:
        if s["asking"] is not None and answer is not None:
            api.code_answer(answer)
            answer = None
        time.sleep(0.1)
    return s


def console(api, code, **k):
    api.console_run(code, **k)
    end = time.time() + 60
    while (s := api.console_state())["busy"] and time.time() < end:
        time.sleep(0.05)
    return s


def test_program_with_processes_and_a_figure(api):
    api.code_run("t.py", "import multiprocessing as mp, sys\nimport matplotlib.pyplot as plt\ndef f(x): return x * x\n"
                 "if __name__ == '__main__':\n    print(mp.get_context('spawn').Pool(2).map(f, range(4)), sys.argv[1:], 'é')\n    plt.plot([1, 2]); plt.show()\n", "--quick 'a b'")
    s = wait(api)
    assert not s["failed"] and "[0, 1, 4, 9] ['--quick', 'a b'] é" in s["text"], s
    assert s["pictures"] == ["figure_1.png"] and api.code_picture("figure_1.png").startswith("data:image/png")
    assert api.code_export()["files"] == 3


def test_program_errors_stop_and_questions(api):
    with pytest.raises(ValueError, match="line 1"):
        api.code_run("t.py", "print(", "")
    api.code_run("t.py", "1 / 0", "")
    s = wait(api)
    assert s["failed"] and "ZeroDivisionError" in s["text"] and "runner.py" not in s["text"]
    api.code_run("t.py", "print(int(input('How many? ')) + 1)", "")
    assert "How many? 41\n42" in wait(api, "41")["text"]
    api.code_run("t.py", "import time\ntime.sleep(100)", "")
    assert api.code_stop()["stopped"]


def paused(api, after=0):
    end = time.time() + 60
    while time.time() < end:
        s = api.code_state()
        if s["paused"] and s["paused"]["n"] > after:
            return s["paused"]
        assert s["running"], s
        time.sleep(0.02)
    raise AssertionError(s)


def test_program_stops_at_marks_and_steps(api):
    code = "import json\n# a remark\ndef area(a, b):\n    c = a * b\n    return c\n\ntotal = 0\nfor k in range(3):\n    total += area(k, 2)\n    json.dumps({})\nprint('total', total)\n"
    api.code_run("t.py", code, "", breaks=[[None, [2, 9]]])          # the mark on the remark moves to the next code
    p = paused(api)
    assert p["line"] == 3 and p["error"] is None and len(p["stack"]) == 1

    def go(how, breaks=None):
        api.code_go(how, [[None, [9]]] if breaks is None else breaks)
        return paused(api, p["n"])
    p = go("go")
    assert p["line"] == 9 and ["k", "int", "", "0"] in p["variables"]
    p = go("into")
    assert p["line"] in (3, 4) and p["stack"][0][0] == "area" and p["stack"][1][2] == 9
    api.code_look(level=1)
    p = paused(api, p["n"])
    assert p["level"] == 1 and "total" in [v[0] for v in p["variables"]]
    api.code_look(level=0)
    p = paused(api, p["n"])
    api.code_look(code="a + b * 10")
    p = paused(api, p["n"])
    assert p["answer"] == ["a + b * 10", "20"]
    api.code_look(code="a / 0")
    p = paused(api, p["n"])
    assert "ZeroDivisionError" in p["answer"][1]
    p = go("out")
    assert p["stack"][0][0] == "<module>"
    while p["line"] != 10:
        p = go("over")
    p = go("into")                                                   # not into a library
    assert p["stack"][0][0] == "<module>" and p["line"] == 8
    api.code_look(code="total = 100")
    p = paused(api, p["n"])
    api.code_go("go", [])
    s = wait(api)
    assert not s["failed"] and "total 106" in s["text"] and s["paused"] is None


def test_debugger_waits_at_an_error_and_in_other_files(api):
    folder = api.tmp / "project"
    api.code_folder()
    (folder / "main.py").write_text("import helper\nx = helper.triple(4)\nprint(x / 0)\n")
    api.code_run("main.py", (folder / "main.py").read_text(), path=str(folder / "main.py"), breaks=[[str(folder / "helper.py"), [3]]])
    p = paused(api)
    assert Path(p["file"]).name == "helper.py" and ["x", "int", "", "4"] in p["variables"]
    api.code_go("go", [])
    p = paused(api, p["n"])
    assert p["line"] == 3 and "ZeroDivisionError" in p["error"] and ["x", "int", "", "12"] in p["variables"]
    api.code_go("go", [])
    assert wait(api)["failed"]
    api.code_run("main.py", (folder / "main.py").read_text(), path=str(folder / "main.py"))
    assert wait(api)["failed"], "without marks a program never waits"


def test_program_of_a_project_runs_in_its_folder(api):
    api.code_folder()
    f = api.code_new("main")
    code = "import helper, os\nprint(helper.triple(2), os.path.basename(os.getcwd()))\n"
    saved = api.code_save(code, f["path"], time=f["time"])
    api.code_run("main.py", code, "", f["path"])
    assert "6 project" in wait(api)["text"]
    names = [e["name"] for e in api.code_folder(choose=False)["entries"]]
    assert names == ["helper.py", "main.py"]
    # another program changes the file
    Path(f["path"]).write_text("other\n")
    os.utime(f["path"], ns=(1, 1))
    assert api.code_save("mine\n", f["path"], time=saved["time"]) == {"changed": True}
    assert Path(f["path"]).read_text() == "other\n"


def test_only_opened_files_are_read_and_written(api):
    secret = api.tmp / "secret.txt"
    secret.write_text("x")
    for do in (lambda: api.code_read(str(secret)), lambda: api.code_save("y", str(secret)), lambda: api.code_new("../evil"), lambda: api.code_run("x", "1", "", str(secret))):
        with pytest.raises(ValueError):
            do()
    assert secret.read_text() == "x"


def test_windows_line_ends_stay(api):
    f = api.tmp / "mine.py"
    f.write_bytes(b"a = 1\r\nb = 2\r\n")
    r = api.code_open()
    assert r["text"] == "a = 1\nb = 2\n"
    api.code_save("a = 1\nb = 3\n", r["path"], time=r["time"])
    assert f.read_bytes() == b"a = 1\r\nb = 3\r\n"


def test_unsaved_text_comes_back(api, tmp_path):
    api.code_folder()
    api.code_keep([dict(path=None, name="untitled.py", code="x = 1"), dict(path=str(tmp_path / "project" / "helper.py"), name="helper.py", code=None)], 1)
    other = server.Api(server.Dialogs(), maps_dir=tmp_path / "maps", state_dir=tmp_path / "state")
    s = other.code_session()
    other.shutdown()
    assert s["folder"]["name"] == "project" and s["active"] == 1
    assert [t["edited"] for t in s["tabs"]] == [True, False] and s["tabs"][0]["code"] == "x = 1" and "triple" in s["tabs"][1]["code"]


def test_console_keeps_variables(api):
    console(api, "import numpy as np\nx = np.arange(6.0).reshape(2, 3)")
    s = console(api, "x.sum()")
    assert "15.0" in s["text"] and s["variables"] == [["x", "ndarray", "2 x 3", "float64, 0 to 5"]]
    assert "ZeroDivisionError" in console(api, "    y = 1\n    1 / 0")["text"]
    assert console(api, "import matplotlib.pyplot as plt\nplt.plot(x)")["pictures"] == ["figure_1.png"]
    api.console_run("while True: pass")
    time.sleep(1)
    assert api.console_state()["busy"] and api.is_busy
    api.console_interrupt()
    time.sleep(1)
    s = console(api, "print('still', x.shape)")
    assert "Stopped" in s["text"] and "still (2, 3)" in s["text"]


def test_suggestions(api):
    ask = api.code_ask
    code = "import propagon as pg\nr = pg.RayT"
    r = ask("complete", code=code, line=2, col=11)
    about = ask("about", id=r["id"], k=0)
    assert r["items"][0][0] == "RayTracer" and "max_depth" in about["title"] and "``" not in about["text"] and ":class:" not in about["text"]
    code = "import propagon as pg\nr = pg.RayTracer(s, "
    sig = ask("signature", code=code, line=2, col=20)["signatures"][0]
    assert [t for t, on in sig if on] == ["max_depth: int=2"]
    code = "import numpy as np\nnp.linsp"
    assert "linspace" in [i[0] for i in ask("complete", code=code, line=2, col=8)["items"]]
    d = ask("define", code="import propagon as pg\npg.city_grid", line=2, col=6)
    seen = api.code_read(d["path"])
    assert "def city_grid" in seen["text"].split("\n")[d["line"] - 1] and seen["locked"]
    with pytest.raises(ValueError):
        api.code_save("x", d["path"])


def test_suggestions_know_the_project(api):
    main = str(Path(api.code_folder()["path"]) / "main.py")
    assert ask_names(api, "import helper\nhelper.tr", 2, 9, main) == ["triple"]
    r = api.code_ask("rename", code="import helper\nhelper.triple(1)\n", line=2, col=8, name="thrice", path=main)
    assert {Path(p).name for p in r} == {"main.py", "helper.py"} and all("thrice" in t for t in r.values())


def ask_names(api, code, line, col, path):
    return [i[0] for i in api.code_ask("complete", code=code, line=line, col=col, path=path)["items"]]


def test_problems_and_format(api):
    p = api.code_ask("problems", code="import os\nx = y + 1\n")
    assert [(q["code"], q["severity"], q["line"]) for q in p] == [("F401", "warning", 1), ("F821", "error", 2)] and p[0]["fix"]
    assert api.code_ask("problems", code="def f(:\n")[0]["severity"] == "error"
    assert api.code_ask("format", code="x=1;y  = [1,2]\n") == "x = 1\ny = [1, 2]\n"
    with pytest.raises(ValueError, match="errors first"):
        api.code_ask("format", code="def f(:\n")


def test_environment_from_creation_to_removal(api, tmp_path):
    """Downloads packages. The Python of this test stands in for the one that uv would download."""
    version = "%d.%d" % sys.version_info[:2]
    if version not in envs.PYTHONS:
        pytest.skip("this Python version is not offered")
    with pytest.raises(ValueError):
        api.env_create("../x", version)
    api.env_create("my lab", version, packages="tomli-w")
    s = api._envs.wait(400)
    assert not s["error"] and s["selected"] == "my lab", s["error"]
    names = [n for n, _ in api.env_packages("my lab")]
    assert {"numpy", "matplotlib", "tomli-w"} <= set(names)
    api.code_run("t.py", "import sys, tomli_w, propagon\nprint(sys.prefix, propagon.__version__)", "")
    r = wait(api)
    assert not r["failed"] and "my lab" in r["text"], r["text"]
    assert "my lab" in console(api, "import sys; sys.prefix")["text"]
    assert "dumps" in ask_names(api, "import tomli_w\ntomli_w.du", 2, 10, None)
    api.env_uninstall("my lab", "tomli-w")
    api._envs.wait()
    assert "tomli-w" not in [n for n, _ in api.env_packages("my lab")]
    api.env_install("my lab", "no-such-package-propagon-test")
    assert "no-such-package" in api._envs.wait()["error"]
    # the same environment, as one that existed before
    path = next(e["path"] for e in api.env_state()["environments"] if e["own"])
    other = envs.Environments(tmp_path / "elsewhere")
    assert other.add(path)["selected"] == "my lab" and other.remove("my lab")["selected"] == envs.BUILT_IN
    assert Path(path).exists()
    assert api.env_remove("my lab")["selected"] == envs.BUILT_IN and not Path(path).exists()


def test_example_that_reads_earlier_results(api):
    code = api.example("system/15_imt2030.py")
    assert all(n in code for n in scripts.EARLIER)
    api.code_run("examples/system/15_imt2030.py", "import json, pathlib\n" + "\n".join(f"print(len(json.load(open('docs/{n}'))))" for n in scripts.EARLIER) + "\nopen('docs/new.json', 'w').write('1')", "")
    s = wait(api)
    assert not s["failed"] and s["files"] == ["docs/new.json"], s


def test_programs_that_start_together_find_the_whole_package(tmp_path):
    """The packaged app copies Propagon for its environments; the window and a program may ask at once."""
    from concurrent.futures import ThreadPoolExecutor
    src = Path(scripts.__file__).parent
    count = len(list(src.rglob("*.py")))

    def copy(k):
        return len(list(envs._copy(src, tmp_path / "propagon", "1").rglob("*.py")))
    with ThreadPoolExecutor(8) as pool:
        assert set(pool.map(copy, range(8))) == {count}
    assert envs._copy(src, tmp_path / "propagon", "2").name == "2" and [p.name for p in (tmp_path / "propagon").iterdir()] == ["2"]


def test_the_window_can_tell_an_old_state_from_a_new_one(api):
    """Answers can reach the page in another order; it keeps the state with the larger number."""
    first, second = api.env_state(), api.env_state()
    assert first["number"] < second["number"]


def test_built_in_environment_is_fixed(api):
    assert dict(api.env_packages(envs.BUILT_IN))["numpy"]
    with pytest.raises(ValueError, match="Create an environment"):
        api.env_install(envs.BUILT_IN, "scipy")


def test_runner_needs_only_the_standard_library():
    r = subprocess.run([sys.executable, "-I", "-S", "-c", f"import runpy; runpy.run_path({str(Path(runner.__file__))!r})"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_examples_are_listed_and_run_in_their_place(api):
    ex = api.examples()
    assert sum(bool(e["needs"]) for e in ex) == 4
    assert len(ex) == len([p for p in (DESKTOP.parent / "examples").rglob("*.py")]) and all(e["about"] for e in ex)
    with pytest.raises(ValueError):
        scripts.example("../setup.py")
    e = next(e for e in ex if e["path"].startswith("11_"))         # reads a map from tests/data
    api.code_run("examples/" + e["path"], api.example(e["path"]), e["args"])
    s = wait(api)
    assert not s["failed"], s["text"][-800:]


@pytest.mark.parametrize("how", [["-m", "json.tool", "--help"], ["-c", "import sys; print('usage', sys.argv)", "a"], ["part.py", "a"]])
def test_app_stands_in_for_python(tmp_path, how):
    """A program in the packaged app that starts sys.executable must not open a second window."""
    import subprocess
    (tmp_path / "part.py").write_text("import sys\nprint('usage', sys.argv[1:])\n")
    r = subprocess.run([sys.executable, str(DESKTOP / "launch.py"), *how], cwd=tmp_path, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0 and "usage" in r.stdout, r.stderr
