"""Optional real-Chrome smoke test. No downloads and no real model API calls.

Run with a Python that already has the project's deps and websockets installed:
    python tests/browser_smoke.py
Set CHROME_BIN when Chrome isn't in the standard macOS location.
"""
import asyncio
import base64
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request

import websockets

from benchmark_eval_infra.core.store import Store
from benchmark_eval_infra.core.service import dispatch


ROOT = Path(__file__).resolve().parents[1]


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


async def exercise(ws_url, page_url, workspace):
    store = Store(workspace)
    async with websockets.connect(ws_url, max_size=20 * 1024 * 1024) as ws:
        sequence = 0
        errors = []

        async def cdp(method, params=None):
            nonlocal sequence
            sequence += 1
            expected = sequence
            await ws.send(json.dumps({"id": expected, "method": method, "params": params or {}}))
            while True:
                message = json.loads(await asyncio.wait_for(ws.recv(), 20))
                if message.get("method") == "Runtime.exceptionThrown":
                    errors.append(message["params"])
                if message.get("id") == expected:
                    if "error" in message:
                        raise AssertionError(message["error"])
                    return message.get("result", {})

        async def evaluate(expression):
            result = await cdp("Runtime.evaluate", {"expression": expression, "returnByValue": True, "awaitPromise": True})
            if "exceptionDetails" in result:
                raise AssertionError(result["exceptionDetails"])
            return result.get("result", {}).get("value")

        async def wait_for(expression, timeout=30):
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                if await evaluate(expression):
                    return
                await asyncio.sleep(.15)
            raise AssertionError("Browser timed out: " + expression + "\n" + str(await evaluate("document.body.innerText")))

        async def click(text, selector="button"):
            await wait_for("[...document.querySelectorAll(" + json.dumps(selector) + ")].some(x=>x.textContent.trim()===" + json.dumps(text) + ")")
            locate = "(() => { const b=[...document.querySelectorAll(" + json.dumps(selector) + ")].find(x=>x.textContent.trim()===" + json.dumps(text) + "); if(!b) throw Error('Missing: ' + " + json.dumps(text) + "); b.scrollIntoView({block:'center'}); const r=b.getBoundingClientRect(); return {x:r.x+r.width/2,y:r.y+r.height/2}; })()"
            # Streamlit can re-render an auto-refreshing panel above this button
            # between measuring its position and firing the event pair; re-read
            # the position for each event rather than reusing one stale point.
            await cdp("Input.dispatchMouseEvent", {"type": "mousePressed", "button": "left", "clickCount": 1, **await evaluate(locate)})
            await cdp("Input.dispatchMouseEvent", {"type": "mouseReleased", "button": "left", "clickCount": 1, **await evaluate(locate)})
            await asyncio.sleep(.1)

        async def click_until(text, ready_expression, selector="button", attempts=3):
            # A live-updating dashboard can shift layout at the exact instant a
            # synthetic click fires. Retrying a few times is standard practice
            # for real-browser automation against auto-refreshing pages; it
            # does not weaken what we assert (the resulting state must still
            # appear, and re-clicking an idempotent action button is safe).
            for attempt in range(1, attempts + 1):
                await click(text, selector)
                try:
                    await wait_for(ready_expression, timeout=10 if attempt < attempts else 30)
                    return
                except AssertionError:
                    if attempt == attempts:
                        raise

        async def navigate(page):
            await click(page, '[data-testid="stSidebar"] label[data-testid="stRadioOption"]')
            await wait_for("document.querySelector('[data-testid=stMain] h1')?.textContent===" + json.dumps(page))
            await asyncio.sleep(.2)
            assert not await evaluate("document.querySelector('[data-testid=stException]') !== null"), await evaluate("document.body.innerText")

        async def wait_jobs():
            for _ in range(150):
                jobs = store.jobs()
                if len(jobs) == 2 and all(j['status'] in {'generated','completed'} for j in jobs):
                    return jobs
                if any(j['status']=='failed' for j in jobs):
                    raise AssertionError(jobs)
                await asyncio.sleep(.1)
            raise AssertionError('Workers did not complete')

        await cdp("Runtime.enable")
        await cdp("Page.enable")
        await cdp("Emulation.setDeviceMetricsOverride", {"width":1440,"height":1000,"deviceScaleFactor":1,"mobile":False})
        await cdp("Page.navigate", {"url":page_url})
        await wait_for("document.body.innerText.includes('载入离线样例')")
        assert await evaluate("document.title==='benchmark-eval-infra'")
        await click("载入离线样例")
        await wait_for("document.body.innerText.includes('已载入两套离线样例')")
        assert len(store.registry('benchmarks')) == 2 and not store.jobs()
        await navigate('新建实验')
        await click('静态预检（不调用模型）')
        await wait_for("document.body.innerText.includes('预检通过')")
        assert not store.jobs()
        await click('启动实验')
        await wait_for("document.body.innerText.includes('请先确认数据使用许可与运行预算')")
        assert not store.jobs()
        await click('确认数据使用许可、模型和预算，允许启动本次实验 *', '[data-testid="stCheckbox"] label')
        await click('启动实验')
        await wait_for("document.body.innerText.includes('已创建 1 个生成实验')")
        jobs=await wait_jobs()
        assert len(jobs)==2
        run=next(j for j in jobs if j['kind']=='generation')
        assert all(r['result']['artifacts'] for r in store.items(run['id']))
        await click('刷新工作区')
        await wait_for("document.body.innerText.includes('查看实验详情')")
        await asyncio.sleep(3.5)
        await cdp('Page.reload')
        await wait_for("document.body.innerText.includes('查看实验详情')")
        assert len(store.jobs())==2, 'Page reload duplicated an experiment'
        await click_until('准备结果导出包', "document.body.innerText.includes('下载 export.zip')")
        assert any((store.job_dir(j['id'])/'export.zip').is_file() for j in jobs)
        for page in ['Benchmarks','模型与网关','空间管理','结果对比','接入与远程','实验运行']:
            await navigate(page)
            if page == '空间管理':
                await click('扫描空间占用')
                await wait_for("document.body.innerText.includes('工作区文件大小')")
                assert not await evaluate("document.querySelector('[data-testid=stException]') !== null")
            if page == '模型与网关':
                await wait_for("[...document.querySelectorAll('label')].some(e=>e.textContent.trim()==='配置 ID *')")
                markers = await evaluate("""(() => {
                    const fields=['配置 ID','模型名称','网关 base_url','凭据环境变量名'];
                    return fields.map(name=>{
                        const label=[...document.querySelectorAll('label')].find(e=>e.textContent.trim()===name+' *');
                        const star=label && [...label.querySelectorAll('span')].find(e=>e.textContent==='*');
                        return {name,color:star?getComputedStyle(star).color:null};
                    });
                })()""")
                import re
                for marker in markers:
                    rgb = [float(n) for n in re.findall(r'[\d.]+', marker['color'] or '')][:3]
                    assert len(rgb) == 3 and rgb[0] > rgb[1] and rgb[0] > rgb[2], marker
                assert await evaluate("[...document.querySelectorAll('label')].some(e=>e.textContent.trim()==='API Key（留空保留原值）')")
        await navigate('结果对比')
        await wait_for("document.body.innerText.includes('选择同一评测协议查看图表')")
        assert not await evaluate("document.querySelector('[data-testid=stException]') !== null")
        assert await evaluate("document.documentElement.scrollWidth <= window.innerWidth")
        out=ROOT/'test-results'; out.mkdir(exist_ok=True)
        shot=await cdp('Page.captureScreenshot',{'format':'png'})
        (out/'browser-smoke.png').write_bytes(base64.b64decode(shot['data']))
        await cdp("Emulation.setDeviceMetricsOverride", {"width":390,"height":844,"deviceScaleFactor":1,"mobile":True})
        await asyncio.sleep(.4)
        assert await evaluate("document.documentElement.scrollWidth <= window.innerWidth"), 'Mobile page overflows'
        assert not errors, errors
        assert all(j['mean_score']==1 for j in dispatch(store,'overview',{})['jobs'] if j['kind']=='grading')
        print('PASS: real Chrome Streamlit UI, explicit preflight/consent, detached agent execution, independent grading, rerun/reload safety, export, navigation and responsive layout; zero real API calls.')


def main():
    chrome = os.environ.get("CHROME_BIN", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
    if not Path(chrome).is_file():
        raise SystemExit("Set CHROME_BIN to an installed Chrome executable; this test does not install browsers.")
    processes = []
    with tempfile.TemporaryDirectory(prefix="benchmark-eval-infra-browser-") as temp:
        root = Path(temp)
        port = free_port()
        with (root / "server.log").open("wb") as log:
            try:
                env = {**os.environ, "EVALINFRA_PYTHON": sys.executable,
                       "EVALINFRA_WORKSPACE": str(root / "workspace"), "PORT": str(port)}
                server = subprocess.Popen([str(ROOT / "scripts" / "start.sh")], cwd=root, env=env, stdout=log, stderr=log)
                processes.append(server)
                url = f"http://127.0.0.1:{port}/"
                for _ in range(100):
                    try:
                        with urllib.request.urlopen(url, timeout=1):
                            break
                    except OSError:
                        if server.poll() is not None:
                            raise AssertionError((root / "server.log").read_text())
                        time.sleep(.1)
                else:
                    raise AssertionError("Web server did not start")
                profile = root / "chrome"
                browser = subprocess.Popen([chrome, "--headless=new", "--no-first-run", "--no-default-browser-check", "--disable-background-networking", "--disable-sync", "--remote-debugging-port=0", "--user-data-dir=" + str(profile), "about:blank"], stdout=log, stderr=log)
                processes.append(browser)
                for _ in range(100):
                    if (profile / "DevToolsActivePort").exists():
                        break
                    if browser.poll() is not None:
                        raise AssertionError((root / "server.log").read_text())
                    time.sleep(.1)
                debug_port = (profile / "DevToolsActivePort").read_text().splitlines()[0]
                request = urllib.request.Request("http://127.0.0.1:" + debug_port + "/json/new?about:blank", method="PUT")
                with urllib.request.urlopen(request, timeout=5) as r:
                    page = json.load(r)
                asyncio.run(exercise(page["webSocketDebuggerUrl"], url, root / "workspace"))
            finally:
                for process in reversed(processes):
                    if process.poll() is None:
                        process.terminate()
                        try:
                            process.wait(timeout=10)
                        except subprocess.TimeoutExpired:
                            process.kill()
                            process.wait()


if __name__ == "__main__":
    main()
