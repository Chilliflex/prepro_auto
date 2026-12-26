"""
A real-browser run of the forecasting stages in the workbench.

Not collected by pytest (it needs Chrome or Edge and starts a server). It
starts the app, uploads a synthetic hourly series with planted defects, opens
the workbench in a headless browser and drives the page's own functions: the
Describe form, the cards, the evidence panel, Approve all, Execute, the
hand-off card in Missing Values, the Weather form and its cards, the split
plan, model steps and the hold-out card. It reports every JavaScript error the
page raised.

The server it starts answers weather requests from a synthetic weather world
(tests/fc_weather.py) and keeps the runs in a temporary folder: nothing is
downloaded and the real run cache is not touched.

    python tests/ui/fc_browser_check.py            # exit code 0 = every check passed
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import app  # noqa: E402,F401  (C++ runtime preload before pandas)

import httpx  # noqa: E402
from websockets.sync.client import connect  # noqa: E402

from tests import fc_helpers as H  # noqa: E402
from tests import fc_weather as W  # noqa: E402

DAYS = 230
# The server process: the app with the weather service replaced by the
# synthetic world and the run cache moved to a temporary folder.
SERVER = """
import sys, tempfile
import app
from pathlib import Path
from app.forecasting import drivers as DR
from app.services import forecast_stage_service as svc
from tests import fc_weather as W
world = W.WindWorld(days={days})
DR._http_get = world.http_get
DR.time.sleep = lambda s: None
tmp = Path(tempfile.mkdtemp(prefix="fc_browser_runs_"))
svc.weather_cache_dir = lambda cfg: tmp
import uvicorn
from app.main import app as fastapi_app
uvicorn.run(fastapi_app, port={port}, log_level="warning")
"""

BROWSERS = [r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
            "/usr/bin/google-chrome", "/usr/bin/chromium", "/usr/bin/chromium-browser",
            "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"]


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_http(url: str, seconds: float = 40) -> None:
    end = time.time() + seconds
    while time.time() < end:
        try:
            urllib.request.urlopen(url, timeout=2).read()
            return
        except Exception:  # noqa: BLE001
            time.sleep(0.3)
    raise RuntimeError(f"{url} did not come up")


class Page:
    def __init__(self, ws_url: str):
        self.ws = connect(ws_url, max_size=None).__enter__()
        self.n = 0
        self.errors: list[str] = []
        self.call("Runtime.enable")
        self.call("Page.enable")

    def call(self, method: str, **params):
        self.n += 1
        me = self.n
        self.ws.send(json.dumps({"id": me, "method": method, "params": params}))
        while True:
            msg = json.loads(self.ws.recv(timeout=180))
            if msg.get("method") == "Runtime.exceptionThrown":
                d = msg["params"]["exceptionDetails"]
                self.errors.append((d.get("exception") or {}).get("description") or d.get("text"))
            if msg.get("id") == me:
                if "error" in msg:
                    raise RuntimeError(f"{method}: {msg['error']}")
                return msg.get("result", {})

    def js(self, expression: str):
        """Evaluate in the page (promises awaited); returns the JSON value."""
        r = self.call("Runtime.evaluate", expression=expression, awaitPromise=True,
                      returnByValue=True)
        if "exceptionDetails" in r:
            d = r["exceptionDetails"]
            raise RuntimeError((d.get("exception") or {}).get("description") or d.get("text"))
        return r["result"].get("value")

    def wait(self, expression: str, seconds: float = 30):
        """Poll until the expression is truthy (the page loads cards
        asynchronously after each action). Returns its last value."""
        end = time.time() + seconds
        value = None
        while time.time() < end:
            value = self.js(expression)
            if value:
                return value
            time.sleep(0.2)
        return value


def main() -> int:
    browser = next((b for b in BROWSERS if os.path.exists(b)), None) or shutil.which("chrome")
    if not browser:
        print("No Chrome or Edge found: nothing was checked.")
        return 2
    port, dbg = free_port(), free_port()
    profile = tempfile.mkdtemp(prefix="fc_browser_")
    server = subprocess.Popen([sys.executable, "-c", SERVER.format(days=DAYS, port=port)], cwd=ROOT)
    chrome = None
    results: list[tuple[bool, str]] = []

    def ok(cond, name):
        results.append((bool(cond), name))
        print(("  ok   - " if cond else "  FAIL - ") + name)

    try:
        base = f"http://127.0.0.1:{port}"
        wait_http(base + "/api/v1/health")
        with httpx.Client(base_url=base, timeout=120) as c:
            jid = H.upload(c, H.with_defects(W.WindWorld(days=DAYS).frame()))
        chrome = subprocess.Popen([browser, "--headless=new", f"--remote-debugging-port={dbg}",
                                   f"--user-data-dir={profile}", "--no-first-run",
                                   "--disable-gpu", "about:blank"],
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        wait_http(f"http://127.0.0.1:{dbg}/json/version")
        tabs = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{dbg}/json").read())
        page = Page(next(t for t in tabs if t["type"] == "page")["webSocketDebuggerUrl"])
        page.call("Page.navigate", url=f"{base}/workbench?job={jid}")
        for _ in range(100):                      # the page adopts the job from the URL
            if page.js("typeof JOB!=='undefined' && JOB && DATASET_TYPE==='time_series'"):
                break
            time.sleep(0.2)
        ok(page.js("JOB") == jid, "the workbench adopted the job from the URL")
        page.js("PROFILED=true; goStep('stages'); renderStageTabs(false); true")
        tabs_text = page.js("[...document.querySelectorAll('#stageTabs .stage-tab')].map(t=>t.textContent.trim())")
        ok(tabs_text[:3] == ["Time Index", "Forecast · Describe", "Forecast · Quality flags"]
           and tabs_text[-1].startswith("Forecast · Hold-out read"),
           f"tabs: describe and flags come right after the Time Index ({len(tabs_text)} tabs)")

        cards = "document.querySelectorAll('#cards .card').length"
        # ── Describe: the form, then the cards ───────────────────────────────
        # Missing Values starts by itself; its answer comes back late, while a
        # person has already moved on and is typing in the Describe form.
        page.js("""(()=>{const real=window.fetch;window.LATE=0;window.fetch=async(u,o)=>{
            const slow=/missing_values/.test(String(u));
            if(slow) await new Promise(r=>setTimeout(r,1500));
            const x=await real(u,o); if(slow) window.LATE++; return x};
            window.REAL_FETCH=real;return true})()""")
        page.js("selectStage('missing_values'); true")
        page.js("selectStage('fc_describe')")
        page.wait("!!document.getElementById('fcTarget')", 10)
        page.js("document.getElementById('fcTarget').value='typed'; true")
        page.wait("window.LATE>=2", 30)
        time.sleep(1.5)                           # room for a late redraw, if there is one
        ok(page.js("(document.getElementById('fcTarget')||{}).value==='typed'"),
           "a late answer from another stage does not wipe the form being typed in")
        page.js("window.fetch=window.REAL_FETCH; true")
        ok(page.js("!!document.getElementById('fcDescribeForm')"), "Describe opens with the form, not with guesses")
        page.js("""(()=>{const set=(id,v)=>document.getElementById(id).value=v;
            set('fcTarget','power');set('fcCapacity','100');set('fcEvery','360');
            set('fcHorizon','12');set('fcFrom','7');set('fcTo','12');return true})()""")
        page.js("submitDescribe()")
        ok(page.wait(f"{cards}===7"), "7 description cards are shown")
        ok(page.js("[...document.querySelectorAll('#cards .card .tag')].every(t=>t.textContent.trim()==='pending')"),
           "every description card waits for a person")
        first = page.js("document.querySelector('#cards .card').id.replace('card-','')")
        page.js(f"toggleCardEvidence('{first}')")
        ok(page.wait(f"document.querySelectorAll('#evidence-{first} table.evidence-table tbody tr').length>=3"),
           "“Show actual rows” lists real rows of the dataset")
        page.js("approveAll()")
        page.js("execStage()")
        ok(page.js("CUR_STAGE") == "fc_quality", "executing Describe moves on to Quality flags")
        page.wait("[...document.querySelectorAll('#cards .card')].some(c=>c.textContent.includes('no data yet'))")

        # ── Quality flags ────────────────────────────────────────────────────
        labels = page.js("[...document.querySelectorAll('#cards .card .rec b')].map(b=>b.textContent)")
        ok(any("no data yet" in x for x in labels) and any("frozen" in x for x in labels),
           f"quality cards name the placeholder and the frozen feed ({len(labels)} cards)")
        ph = page.js("[...document.querySelectorAll('#cards .card')].find(c=>c.textContent.includes('no data yet')).id.replace('card-','')")
        page.js(f"toggleCardEvidence('{ph}')")
        ok(page.wait(f"document.querySelector('#evidence-{ph}').textContent.includes('placeholder_target')"),
           "the placeholder card's evidence shows the flag next to the readings")
        page.js("approveAll()")
        page.js("execStage()")
        ok(page.js("CUR_STAGE") == "missing_values", "executing Quality flags moves on to Missing Values")
        ok(page.wait("[...document.querySelectorAll('#cards .card')].some(c=>c.textContent.includes('Leave as measured'))"),
           "Missing Values leaves the forecast target as measured")
        ok(not page.js("[...document.querySelectorAll('#cards .card .col-name')].some(n=>n.textContent.includes('__fc_'))"),
           "no flag column is offered for cleaning")

        # ── a model stage before the plan exists explains itself ─────────────
        page.js("selectStage('fc_exp_target')")
        ok(page.wait("document.getElementById('cards').textContent.includes('cannot run yet')"),
           "a stage that cannot run yet says why in the card area")

        # ── Weather: the form, one card per model ────────────────────────────
        page.js("selectStage('fc_drivers')")
        ok(page.wait("!!document.getElementById('fcWeatherForm')")
           and page.js("document.querySelectorAll('.fcModel').length") == 9,
           "Weather opens with the site form and the nine known models")
        page.js("""(()=>{const set=(id,v)=>document.getElementById(id).value=v;
            set('fcDomain','wind');fcSiteKindChanged();set('fcLat','18.8');set('fcLon','75.6');
            set('fcUtc','5.5');set('fcHub','100');
            document.querySelectorAll('.fcModel').forEach(x=>x.checked=['ecmwf','icon'].includes(x.value));
            return true})()""")
        ok(page.js("getComputedStyle(document.querySelector('.fc-solar')).display") == "none"
           and page.js("getComputedStyle(document.querySelector('.fc-wind')).display") != "none",
           "a wind farm is asked for the hub height, not for panel angles")
        ok(page.js("document.querySelectorAll('.fcVar').length") > 20
           and page.js("document.querySelector('.fcVar[value=\"wind_speed_100m\"]').disabled"),
           "the Weather form lists the variables; what the wind plug-in needs is ticked and fixed")
        page.js("suggestVariables()")
        ok(page.wait("document.getElementById('fcVars').textContent.includes('Measured on')", 120)
           and page.wait("document.getElementById('fcVars').textContent.includes('Needed by the wind plug-in')", 5),
           "“Suggest variables” measures each variable against the readings and explains its tick")
        page.js("document.querySelector('.fcVar[value=\"relative_humidity_2m\"]').checked=true; true")
        page.js("submitWeather()")
        toast_js = 'document.getElementById("toast").textContent'
        ok(page.wait(f"{cards}===2 && CUR_STAGE==='fc_drivers'", 240),
           "one card per weather model" + ("" if page.js(cards) == 2 else
                                           f" [page says: {page.js(toast_js)}]"))
        recs = page.js("[...document.querySelectorAll('#cards .card .rec b')].map(b=>b.textContent)")
        ok(any(x.startswith("Use") for x in recs) and any("Do not use" in x for x in recs),
           f"the model that follows the plant is recommended, the noise model is not ({recs})")
        w = page.js("document.querySelector('#cards .card').id.replace('card-','')")
        page.js(f"toggleCardEvidence('{w}')")
        ok(page.wait(f"document.querySelector('#evidence-{w}').textContent.includes('run_age_h')"),
           "a weather card's evidence shows forecast wind, run age and the plant's output")
        page.js("approveAll()")
        page.js("execStage()")
        ok(page.wait("CUR_STAGE==='fc_known' && !!document.getElementById('fcKnownForm')", 120),
           "executing Weather moves on to Known-ahead inputs, which asks for column names")
        state = httpx.get(f"{base}/api/v1/datasets/{jid}/forecasting", timeout=60).json()
        ok(list((state["drivers"] or {}).get("models", {})) == ["ecmwf"],
           "only the approved weather model is in use")

        # ── Split plan, model steps, the hold-out card ───────────────────────
        page.js("selectStage('fc_split')")
        ok(page.wait(f"{cards}===2 && CUR_STAGE==='fc_split'", 120), "split plan and season check cards are shown")
        page.js("approveAll()")
        page.js("execStage()")
        ok(page.js("CUR_STAGE") == "fc_exp_target"
           and page.wait("[...document.querySelectorAll('#cards .card')].some(c=>c.textContent.includes('day redraws'))", 240)
           and page.js(cards) == 3,
           "executing the plan runs the first model step (3 candidates, one corrects the weather forecast)")
        t = page.js("[...document.querySelectorAll('#cards .card')].find(c=>c.textContent.includes('Passes the keep rule')).id.replace('card-','')")
        page.js(f"toggleCardEvidence('{t}')")
        ok(page.wait(f"document.querySelectorAll('#evidence-{t} table.evidence-table').length>=2"),
           "a model card's evidence shows forecast rows and the fold table")
        page.js("approveAll()")
        page.js("execStage()")
        page.wait("CUR_STAGE==='fc_exp_lead'", 120)
        page.js("selectStage('fc_exp_drivers')")
        ok(page.wait(f"{cards}>=1 && CUR_STAGE==='fc_exp_drivers' && "
                     "document.getElementById('cards').textContent.includes('without them')", 240),
           "the weather-models step tests the model with and without each weather model")
        # ── After the model: corrections and ranges, each a card ─────────────
        page.js("selectStage('fc_after')")
        ok(page.wait(f"{cards}===4 && CUR_STAGE==='fc_after'", 240)
           and page.js("[...document.querySelectorAll('#cards .card .tag')].every(t=>t.textContent.trim()==='pending')"),
           "After the model proposes three corrections and the ranges, all waiting for a person")
        ok(page.js("!!document.querySelector('#cards a[href*=\"forecast-report\"]')"),
           "the stage links to the forecast report")
        page.js("approveAll()")
        page.js("execStage()")
        page.wait("CUR_STAGE==='fc_holdout'", 120)
        page.js("selectStage('fc_holdout')")
        ok(page.wait(f"{cards}===1 && document.getElementById('cards').textContent.includes('hold-out')")
           and page.js("document.querySelector('#cards .card .tag').textContent.trim()") == "pending",
           "the hold-out card is shown and waits for a person")
        state = httpx.get(f"{base}/api/v1/datasets/{jid}/forecasting", timeout=60).json()
        ok(state["spec"] and state["holdout"] is None, "a model was kept and the hold-out is still sealed")
        ok(not page.errors, "the page raised no JavaScript errors"
           + ("" if not page.errors else f": {page.errors[:3]}"))
        # ── the forecast report page ─────────────────────────────────────────
        page.errors.clear()
        page.call("Page.navigate", url=f"{base}/forecast-report?job={jid}")
        ok(page.wait("document.querySelectorAll('#bt-series .main-svg').length>0", 60),
           "the report draws actual against forecast for the test windows")
        ok(page.wait("document.querySelectorAll('#bt-plot .main-svg').length>0", 30)
           and page.js("document.querySelectorAll('.kpi').length") == 4,
           "the report shows the error broken down and the headline numbers")
        page.js("document.querySelector('#bt-tabs button[data-k=\"hour\"]').click()")
        ok(page.wait("document.querySelector('#bt-tabs button.on').dataset.k==='hour'", 10),
           "the breakdown switches to error by hour of day")
        ok(not page.errors, "the report page raised no JavaScript errors"
           + ("" if not page.errors else f": {page.errors[:3]}"))
    finally:
        for p in (chrome, server):
            if p is not None:
                p.terminate()
        shutil.rmtree(profile, ignore_errors=True)
    failed = [n for good, n in results if not good]
    print(f"\n{len(results) - len(failed)} passed, {len(failed)} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
