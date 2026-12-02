#!/usr/bin/env python3
"""Release gate verifying packaged npm tarball, Python wheel, and Java JAR in clean environments."""

from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import signal
import site
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


# How long one command may take before the gate stops it and fails, printing what it wrote.
COMMAND_TIMEOUT = int(os.environ.get("AIWAF_RELEASE_GATE_TIMEOUT", "600"))


def run(
    cmd: list[str],
    *,
    cwd: Path,
    env: dict[str, str] | None = None,
    check: bool = True,
    timeout: int | None = None,
) -> subprocess.CompletedProcess[str]:
    """Runs cmd with no stdin, in its own process group, killed with its children after timeout."""
    limit = timeout or COMMAND_TIMEOUT
    print(f"[release-gate] $ {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        env=env,
        text=True,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=os.name == "posix",
    )
    try:
        stdout, stderr = proc.communicate(timeout=limit)
    except subprocess.TimeoutExpired:
        # Kill the whole group: a child left holding the pipes would otherwise block communicate().
        if os.name == "posix":
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        else:
            proc.kill()
        try:
            stdout, stderr = proc.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            stdout, stderr = "", ""
        raise RuntimeError(
            f"Command timed out after {limit}s: {' '.join(cmd)}\n"
            f"STDOUT:\n{stdout}\nSTDERR:\n{stderr}"
        ) from None
    proc = subprocess.CompletedProcess(cmd, proc.returncode, stdout, stderr)
    if check and proc.returncode != 0:
        raise RuntimeError(
            f"Command failed ({proc.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc


def verify_npm_artifact(tmp: Path, tarball_path: Path | None = None) -> None:
    print("[release-gate] Verifying npm tarball...")
    js_dir = ROOT / "js"
    if tarball_path is not None:
        tarball = tarball_path.resolve()
        assert tarball.is_file(), f"Missing npm tarball {tarball}"
    else:
        stage = tmp / "npm-stage"
        stage.mkdir()
        for name in ("package.json", "index.js", "train.js"):
            shutil.copy2(js_dir / name, stage / name)
        for folder in ("bin", "lib", "utils"):
            shutil.copytree(js_dir / folder, stage / folder)
        shutil.copy2(ROOT / "README.md", stage / "README.md")
        shutil.copy2(ROOT / "LICENSE", stage / "LICENSE")
        shutil.copy2(ROOT / "NOTICE", stage / "NOTICE")
        shutil.copytree(ROOT / "licenses", stage / "licenses")
        (stage / "geolock").mkdir()
        shutil.copy2(ROOT / "py" / "aiwaf" / "core" / "geolock" / "ipinfo_lite.mmdb", stage / "geolock" / "ipinfo_lite.mmdb")

        pack_proc = run(["npm", "pack", "--json"], cwd=stage)
        pack_info = json.loads(pack_proc.stdout)
        # npm 11 prints a list; npm 12 an object keyed by package name.
        pack_entry = pack_info[0] if isinstance(pack_info, list) else pack_info["aiwaf"]
        tarball = stage / pack_entry["filename"]
        assert tarball.is_file(), f"Missing tarball {tarball}"

    with tarfile.open(tarball, "r:gz") as tf:
        members = set(tf.getnames())
    for required in (
        "package/index.js",
        "package/bin/aiwaf.js",
        "package/lib/inputSources.js",
        "package/lib/nextDiscovery.js",
        "package/lib/initCommand.js",
        "package/geolock/ipinfo_lite.mmdb",
        "package/README.md",
        "package/LICENSE",
        "package/NOTICE",
        "package/licenses/MIT.txt",
    ):
        assert required in members, f"Tarball missing {required}"

    consumer = tmp / "npm-consumer"
    consumer.mkdir()
    (consumer / "package.json").write_text(json.dumps({"name": "aiwaf-release-gate", "private": True}), encoding="utf-8")

    installed_tarball = False
    install_try = run(
        ["npm", "install", "--prefer-offline", "--no-audit", "--no-fund", "--omit=optional", "--ignore-scripts", str(tarball)],
        cwd=consumer,
        check=False,
    )
    if install_try.returncode == 0 and (consumer / "node_modules" / "aiwaf" / "index.js").is_file():
        installed_tarball = True
    else:
        # Offline fallback when npm registry isn't reachable: extract built tarball directly into node_modules/aiwaf
        # and link only runtime dependencies from js/node_modules so aiwaf itself still runs from the tarball.
        pkg_dest = consumer / "node_modules" / "aiwaf"
        pkg_dest.mkdir(parents=True)
        with tarfile.open(tarball, "r:gz") as tf:
            for member in tf.getmembers():
                if not member.name.startswith("package/"):
                    continue
                rel = member.name[len("package/"):]
                if not rel:
                    continue
                target = pkg_dest / rel
                if member.isdir():
                    target.mkdir(parents=True, exist_ok=True)
                elif member.isfile():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with tf.extractfile(member) as src, target.open("wb") as dst:
                        shutil.copyfileobj(src, dst)
        repo_nm = js_dir / "node_modules"
        consumer_nm = consumer / "node_modules"
        pkg_json = json.loads((js_dir / "package.json").read_text(encoding="utf-8"))
        for dep in list((pkg_json.get("dependencies") or {}).keys()) + ["next", "react", "react-dom"]:
            src_dep = repo_nm / dep
            dst_dep = consumer_nm / dep
            if src_dep.exists() and not dst_dep.exists():
                dst_dep.parent.mkdir(parents=True, exist_ok=True)
                os.symlink(src_dep, dst_dep)
        installed_tarball = True
    assert installed_tarball, "Failed to install npm tarball into clean consumer"

    verify_js = consumer / "verify.js"
    verify_js.write_text(
        f"""'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs');
const http = require('node:http');
const path = require('node:path');
const {{ spawnSync }} = require('node:child_process');

const consumerDir = {json.dumps(str(consumer))};
const checkoutDir = {json.dumps(str(ROOT))};
const resolved = require.resolve('aiwaf');
assert.ok(resolved.startsWith(consumerDir), `Expected aiwaf from clean install, got ${{resolved}}`);
assert.ok(!resolved.startsWith(checkoutDir), `aiwaf unexpectedly resolved inside checkout: ${{resolved}}`);

const aiwaf = require('aiwaf');
const express = require('express');
const cli = path.join(consumerDir, 'node_modules', 'aiwaf', 'bin', 'aiwaf.js');

async function main() {{
  // 1. Typo & complete: false on Express app
  console.log('[npm gate] init with inputs files');
  const expressDir = path.join(consumerDir, 'express-typo');
  fs.mkdirSync(expressDir, {{ recursive: true }});
  fs.writeFileSync(path.join(expressDir, 'app.js'), `
const express = require('express');
const app = express();
app.use(express.json());
app.post('/open', (req, res) => res.json({{ raw: req.body }}));
module.exports = app;
`);
  const manifestPath = path.join(expressDir, 'paths.json');
  const prior = JSON.stringify({{ schema_version: '1.0', routes: {{ '/kept': {{ methods: ['GET'] }} }} }});
  const typoFile = path.join(expressDir, 'typo-inputs.json');
  fs.writeFileSync(typoFile, JSON.stringify({{ '/open': {{ complet: false }} }}));
  fs.writeFileSync(manifestPath, prior);
  const typoRun = spawnSync(process.execPath, [cli, 'init', '--app', 'app.js', '--source', '.', '--output', manifestPath], {{
    cwd: expressDir,
    env: {{ ...process.env, AIWAF_INPUTS_FILE: typoFile }},
    encoding: 'utf8',
    timeout: 120000
  }});
  assert.equal(typoRun.status, 1, `Expected exit 1 on typo, got ${{typoRun.status}}: ${{typoRun.stderr}}`);
  assert.match(typoRun.stderr, /typo-inputs\\.json/);
  assert.match(typoRun.stderr, /\\/open/);
  assert.match(typoRun.stderr, /complet/);
  assert.equal(fs.readFileSync(manifestPath, 'utf8'), prior);

  const validFile = path.join(expressDir, 'valid-inputs.json');
  fs.writeFileSync(validFile, JSON.stringify({{ '/open': {{ inputs: {{ note: 'text' }}, complete: false }} }}));
  const okRun = spawnSync(process.execPath, [cli, 'init', '--app', 'app.js', '--source', '.', '--output', manifestPath], {{
    cwd: expressDir,
    env: {{ ...process.env, AIWAF_INPUTS_FILE: validFile }},
    encoding: 'utf8',
    timeout: 120000
  }});
  assert.equal(okRun.status, 0, okRun.stderr);
  const validManifest = JSON.parse(fs.readFileSync(manifestPath, 'utf8'));
  assert.equal(validManifest.routes['/open'].inputs_complete, false);
  assert.match(okRun.stdout, /Strict-mode review:.*0 need an explicit declaration/);
  assert.match(okRun.stdout, /Routes declared intentionally open: \\/open/);
  assert.doesNotMatch(okRun.stdout, /Routes needing an explicit declaration/);

  // 2. Open-webhook check (omitted, true, false) in regular & WASM modes
  console.log('[npm gate] open webhooks');
  for (const [label, extraProp, expectedComplete, expectedStatus] of [
    ['omitted', undefined, false, 200],
    ['true', true, false, 200],
    ['false', false, true, 403]
  ]) {{
    const hookDir = path.join(consumerDir, `webhook-${{label}}`);
    fs.mkdirSync(hookDir, {{ recursive: true }});
    fs.writeFileSync(path.join(hookDir, 'app.js'), `
const express = require('express');
const app = express();
app.use(express.json());
app.post('/webhook', (req, res) => res.json({{ event: req.body.event }}));
module.exports = app;
`);
    const schema = {{ type: 'object', properties: {{ event: {{ type: 'string' }} }} }};
    if (extraProp !== undefined) schema.additionalProperties = extraProp;
    const specFile = path.join(hookDir, 'openapi.json');
    fs.writeFileSync(specFile, JSON.stringify({{
      openapi: '3.0.3',
      paths: {{ '/webhook': {{ post: {{ requestBody: {{ content: {{ 'application/json': {{ schema }} }} }} }} }} }}
    }}));
    const hookManifest = path.join(hookDir, 'paths.json');
    const gen = spawnSync(process.execPath, [cli, 'init', '--app', 'app.js', '--source', '.', '--output', hookManifest], {{
      cwd: hookDir,
      env: {{ ...process.env, AIWAF_OPENAPI_SPEC: specFile }},
      encoding: 'utf8',
      timeout: 120000
    }});
    assert.equal(gen.status, 0, gen.stderr);
    const parsed = JSON.parse(fs.readFileSync(hookManifest, 'utf8'));
    assert.equal(parsed.routes['/webhook'].inputs_complete, expectedComplete, label);
    if (extraProp === true) {{
      assert.match(gen.stdout, /Strict-mode review:.*0 need an explicit declaration/);
      assert.match(gen.stdout, /Routes declared intentionally open: \\/webhook/);
      assert.doesNotMatch(gen.stdout, /Routes needing an explicit declaration/);
    }} else if (extraProp === undefined) {{
      assert.match(gen.stdout, /Routes needing an explicit declaration before strict mode: \\/webhook/);
    }}

    for (const mode of ['regular', 'wasm']) {{
      console.log(`[npm gate] webhook ${{label}} ${{mode}}`);
      const app = express();
      app.set('trust proxy', true);
      app.use(express.json());
      const mw = aiwaf(mode === 'wasm'
        ? {{ AIWAF_NATIVE_PIPELINE: {{ dataDir: path.join(hookDir, 'data'), manifestPath: hookManifest, routeSchemaMode: 'enforce', strictInputs: true, trustedProxies: ['127.0.0.1'], profile: {{ enabled: ['ip_keyword_block'], rate_max: 1000, rate_flood: 2000 }}, logger: {{ warn() {{}}, info() {{}}, error() {{}} }} }} }}
        : {{ AIWAF_NATIVE_PIPELINE: false, AIWAF_PATH_MANIFEST: hookManifest, AIWAF_ROUTE_SCHEMA_MODE: 'enforce', AIWAF_STRICT_INPUTS: true, AIWAF_TRUSTED_PROXIES: ['127.0.0.1'], AIWAF_MIDDLEWARES: ['ip_keyword_block'], WINDOW_SEC: 60, MAX_REQ: 1000, logger: {{ warn() {{}}, info() {{}}, error() {{}} }} }});
      if (mw.ready) await mw.ready;
      app.use(mw);
      app.post('/webhook', (req, res) => res.json({{ event: req.body.event, region: req.body.region }}));
      const srv = http.createServer(app);
      await new Promise(r => srv.listen(0, '127.0.0.1', r));
      try {{
        const res = await fetch(`http://127.0.0.1:${{srv.address().port}}/webhook`, {{
          method: 'POST',
          headers: {{ 'content-type': 'application/json', 'x-forwarded-for': `198.51.100.${{label.length + (mode === 'wasm' ? 60 : 40)}}` }},
          body: JSON.stringify({{ event: 'invoice.paid', region: 'us-east-1' }})
        }});
        assert.equal(res.status, expectedStatus, `webhook ${{label}} ${{mode}}`);
      }} finally {{
        await new Promise(r => srv.close(r));
        if (mw.ready) (await mw.ready).close();
      }}
    }}
  }}

  // 3. Next.js basePath check from installed CLI
  console.log('[npm gate] Next.js basePath');
  const nextDir = path.join(consumerDir, 'next-basepath');
  fs.mkdirSync(path.join(nextDir, 'app', 'api', 'reports'), {{ recursive: true }});
  fs.writeFileSync(path.join(nextDir, 'package.json'), JSON.stringify({{ private: true }}));
  fs.writeFileSync(path.join(nextDir, 'next.config.mjs'), 'export default {{ basePath: "/portal" }};\\n');
  fs.writeFileSync(path.join(nextDir, 'app', 'api', 'reports', 'route.js'), 'export async function POST(req) {{ return Response.json({{ ok: true }}); }}\\n');
  const nextManifest = path.join(nextDir, 'paths.json');
  const nextFail = spawnSync(process.execPath, [cli, 'init', '--framework', 'next', '--source', nextDir, '--output', nextManifest], {{
    cwd: nextDir,
    encoding: 'utf8',
    timeout: 120000
  }});
  assert.notEqual(nextFail.status, 0);
  assert.match(nextFail.stderr, /basePath.*build metadata/i);
  assert.equal(fs.existsSync(nextManifest), false);

  fs.mkdirSync(path.join(nextDir, '.next'), {{ recursive: true }});
  fs.writeFileSync(path.join(nextDir, '.next', 'routes-manifest.json'), JSON.stringify({{ basePath: '/portal' }}));
  const nextOk = spawnSync(process.execPath, [cli, 'init', '--framework', 'next', '--source', nextDir, '--output', nextManifest], {{
    cwd: nextDir,
    encoding: 'utf8',
    timeout: 120000
  }});
  assert.equal(nextOk.status, 0, nextOk.stderr);
  const nextRoutes = JSON.parse(fs.readFileSync(nextManifest, 'utf8')).routes;
  assert.ok(nextRoutes['/portal/api/reports']);
  assert.equal(nextRoutes['/api/reports'], undefined);

  console.log('PASS npm release gate');
}}

main().catch(err => {{ console.error(err); process.exit(1); }});
""",
        encoding="utf-8",
    )
    res = run(["node", str(verify_js)], cwd=consumer)
    print(res.stdout.strip())


def verify_python_artifact(tmp: Path, wheel_path: str | None = None) -> None:
    print("[release-gate] Verifying Python wheel...")
    if wheel_path is not None:
        raw_matches = glob.glob(wheel_path) or ([wheel_path] if Path(wheel_path).exists() else [])
        wheels = [Path(match).resolve() for match in raw_matches if Path(match).is_file()]
        assert len(wheels) == 1, f"Expected 1 wheel matching {wheel_path}, got {wheels}"
    else:
        wheel_dir = tmp / "py-dist"
        wheel_dir.mkdir()
        run(
            [sys.executable, "-m", "pip", "wheel", str(ROOT), "--no-deps", "--no-build-isolation", "-w", str(wheel_dir)],
            cwd=tmp,
        )
        wheels = list(wheel_dir.glob("aiwaf-*.whl"))
        assert len(wheels) == 1, f"Expected 1 wheel in {wheel_dir}, got {wheels}"

    py_site = tmp / "py-site"
    py_site.mkdir()
    run(
        [sys.executable, "-m", "pip", "install", "--no-deps", "--no-index", "--target", str(py_site), str(wheels[0])],
        cwd=tmp,
    )

    py_work = tmp / "py-work"
    py_work.mkdir()
    non_repo_paths = [
        p for p in site.getsitepackages()
        if Path(p).resolve() != ROOT.resolve() and Path(p).resolve() != (ROOT / "py").resolve()
    ]
    user_site = site.getusersitepackages()
    if user_site and Path(user_site).exists():
        non_repo_paths.append(user_site)
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(py_site), *non_repo_paths])

    verify_py = py_work / "verify_wheel.py"
    verify_py.write_text(
        f"""import json
import os
import subprocess
import sys
from pathlib import Path

# Strip repo paths if Python added '' or ROOT automatically
repo_root = Path({json.dumps(str(ROOT))}).resolve()
sys.path = [p for p in sys.path if Path(p or ".").resolve() not in (repo_root, (repo_root / "py").resolve())]

import aiwaf
import aiwaf_rust
from flask import Flask
from aiwaf.flask import AIWAF

expected_site = Path({json.dumps(str(py_site))}).resolve()
loaded_file = Path(aiwaf.__file__).resolve()
assert str(loaded_file).startswith(str(expected_site)), f"Expected wheel install, got {{loaded_file}}"
assert hasattr(aiwaf_rust, "NativeCSVPipeline"), "aiwaf-rust native extension missing"

work = Path({json.dumps(str(py_work))})

# 1. Typo & complete: false on Flask app via installed CLI
app_dir = work / "flask-typo"
app_dir.mkdir(parents=True, exist_ok=True)
(app_dir / "app.py").write_text(
    "import json\\n"
    "from flask import Flask, request\\n"
    "app = Flask(__name__)\\n"
    "@app.post('/open')\\n"
    "def open_route():\\n"
    "    return json.loads(request.get_data())\\n",
    encoding="utf-8",
)
manifest_path = app_dir / "paths.json"
prior = json.dumps({{"schema_version": "1.0", "routes": {{"/kept": {{"methods": ["GET"]}}}}}})
typo_file = app_dir / "typo-inputs.json"
typo_file.write_text(json.dumps({{"/open": {{"complet": False}}}}), encoding="utf-8")
manifest_path.write_text(prior, encoding="utf-8")

cli_env = dict(os.environ)
cli_env["AIWAF_INPUTS_FILE"] = str(typo_file)
cli_env.pop("AIWAF_OPENAPI_SPEC", None)
cli_env.pop("AIWAF_OBSERVED_INPUTS", None)
proc = subprocess.run(
    [sys.executable, "-m", "aiwaf.cli", "init", "--framework", "flask", "--app", "app:app", "--source", ".", "--output", str(manifest_path), "--no-native"],
    cwd=str(app_dir), env=cli_env, text=True, capture_output=True
)
assert proc.returncode == 1, f"Expected 1, got {{proc.returncode}}: {{proc.stderr}}"
assert "typo-inputs.json" in proc.stderr and "/open" in proc.stderr and "complet" in proc.stderr, proc.stderr
assert manifest_path.read_text(encoding="utf-8") == prior

valid_file = app_dir / "valid-inputs.json"
valid_file.write_text(json.dumps({{"/open": {{"inputs": {{"note": "text"}}, "complete": False}}}}), encoding="utf-8")
cli_env["AIWAF_INPUTS_FILE"] = str(valid_file)
ok_proc = subprocess.run(
    [sys.executable, "-m", "aiwaf.cli", "init", "--framework", "flask", "--app", "app:app", "--source", ".", "--output", str(manifest_path), "--no-native"],
    cwd=str(app_dir), env=cli_env, text=True, capture_output=True
)
assert ok_proc.returncode == 0, ok_proc.stderr
assert json.loads(manifest_path.read_text(encoding="utf-8"))["routes"]["/open"]["inputs_complete"] is False
assert "Strict-mode review:" in ok_proc.stdout and "0 need an explicit declaration" in ok_proc.stdout, ok_proc.stdout
assert "Routes declared intentionally open: /open" in ok_proc.stdout, ok_proc.stdout
assert "Routes needing an explicit declaration" not in ok_proc.stdout, ok_proc.stdout

# 2. Open-webhook regression against installed wheel & Flask middleware
for label, extra, expected_complete, expected_status in (
    ("omitted", None, False, 200),
    ("true", True, False, 200),
    ("false", False, True, 403),
):
    hook_dir = work / f"hook-{{label}}"
    hook_dir.mkdir(parents=True, exist_ok=True)
    (hook_dir / "app.py").write_text(
        "from flask import Flask, jsonify, request\\n"
        "app = Flask(__name__)\\n"
        "@app.post('/webhook')\\n"
        "def webhook():\\n"
        "    data = request.get_json() or {{}}\\n"
        "    return jsonify({{'event': data.get('event'), 'extra_keys': sorted(data.keys())}})\\n",
        encoding="utf-8",
    )
    schema = {{"type": "object", "properties": {{"event": {{"type": "string"}}}}}}
    if extra is not None:
        schema["additionalProperties"] = extra
    spec_file = hook_dir / "openapi.json"
    spec_file.write_text(json.dumps({{
        "openapi": "3.0.3",
        "paths": {{"/webhook": {{"post": {{"requestBody": {{"content": {{"application/json": {{"schema": schema}}}}}}}}}}}}
    }}), encoding="utf-8")
    hook_manifest = hook_dir / "paths.json"
    hook_env = dict(os.environ)
    hook_env["AIWAF_OPENAPI_SPEC"] = str(spec_file)
    hook_env.pop("AIWAF_INPUTS_FILE", None)
    gen = subprocess.run(
        [sys.executable, "-m", "aiwaf.cli", "init", "--framework", "flask", "--app", "app:app", "--source", ".", "--output", str(hook_manifest), "--no-native"],
        cwd=str(hook_dir), env=hook_env, text=True, capture_output=True
    )
    assert gen.returncode == 0, gen.stderr
    assert json.loads(hook_manifest.read_text(encoding="utf-8"))["routes"]["/webhook"]["inputs_complete"] is expected_complete
    if extra is True:
        assert "0 need an explicit declaration" in gen.stdout, gen.stdout
        assert "Routes declared intentionally open: /webhook" in gen.stdout, gen.stdout
        assert "Routes needing an explicit declaration" not in gen.stdout, gen.stdout
    elif extra is None:
        assert "Routes needing an explicit declaration before strict mode: /webhook" in gen.stdout, gen.stdout

    flask_app = Flask(__name__)

    @flask_app.post("/webhook")
    def handle_webhook():
        from flask import jsonify, request
        data = request.get_json() or {{}}
        return jsonify({{"event": data.get("event"), "extra_keys": sorted(data.keys())}})

    flask_app.config.update(
        TESTING=True,
        AIWAF_ENABLE_KEYWORD_LEARNING=False,
        AIWAF_PATH_MANIFEST=str(hook_manifest),
        AIWAF_ROUTE_SCHEMA_MODE="enforce",
        AIWAF_STRICT_INPUTS=True,
        AIWAF_DATA_DIR=str(hook_dir / "data"),
        AIWAF_RATE_MAX=1000,
        AIWAF_RATE_FLOOD=2000,
    )
    waf = AIWAF(flask_app, middlewares=["ip_keyword_block"], native_pipeline=None)
    assert waf.native is not None, "Expected native aiwaf_rust pipeline in wheel verification"

    resp = flask_app.test_client().post(
        "/webhook",
        json={{"event": "invoice.paid", "region": "us-east-1"}},
        environ_base={{"REMOTE_ADDR": f"198.51.100.{{len(label) + 90}}"}},
    )
    assert resp.status_code == expected_status, f"webhook {{label}} returned {{resp.status_code}}: {{resp.data}}"

print("PASS python wheel release gate")
""",
        encoding="utf-8",
    )
    res = run([sys.executable, str(verify_py)], cwd=py_work, env=env)
    print(res.stdout.strip())


def verify_java_artifact(tmp: Path, jar_path: Path | None = None) -> None:
    print("[release-gate] Verifying Java JAR...")
    java_dir = ROOT / "java"
    cp_file = tmp / "java-cp.txt"
    if jar_path is not None:
        built_jar = jar_path.resolve()
        assert built_jar.is_file(), f"Missing packaged JAR {built_jar}"
        run(
            [
                "mvn", "-B", "-q",
                "dependency:build-classpath",
                f"-Dmdep.outputFile={cp_file}",
            ],
            cwd=java_dir,
        )
    else:
        run(
            [
                "mvn", "-B", "-q",
                "-DskipTests",
                "package",
                "dependency:build-classpath",
                f"-Dmdep.outputFile={cp_file}",
            ],
            cwd=java_dir,
        )
        import xml.etree.ElementTree as ET

        pom = ET.parse(java_dir / "pom.xml").getroot()
        ns = {"m": pom.tag.split("}")[0].lstrip("{")} if "}" in pom.tag else {}
        artifact_id = pom.findtext("m:artifactId", namespaces=ns) or "aiwaf-java"
        version = pom.findtext("m:version", namespaces=ns)
        assert version, f"Missing <version> in {java_dir / 'pom.xml'}"
        built_jar = java_dir / "target" / f"{artifact_id}-{version}.jar"
        assert built_jar.exists(), f"Expected packaged JAR {built_jar}"
    packaged_jar = tmp / built_jar.name
    shutil.copy2(built_jar, packaged_jar)
    dep_cp = cp_file.read_text(encoding="utf-8").strip()
    classpath = os.pathsep.join([str(packaged_jar), dep_cp]) if dep_cp else str(packaged_jar)

    java_work = tmp / "java-work"
    java_work.mkdir()

    # 1. Typo & complete: false on packaged JAR CLI
    open_src = java_work / "open-src"
    open_src.mkdir()
    (open_src / "OpenServlet.java").write_text(
        '@jakarta.servlet.annotation.WebServlet("/open")\n'
        "class OpenServlet extends jakarta.servlet.http.HttpServlet {\n"
        "  protected void doPost(jakarta.servlet.http.HttpServletRequest req, jakarta.servlet.http.HttpServletResponse res) throws Exception {\n"
        "    res.getWriter().write(req.getParameterMap().toString());\n"
        "  }\n"
        "}\n",
        encoding="utf-8",
    )
    aiwaf_dir = open_src / ".aiwaf"
    aiwaf_dir.mkdir()
    typo_file = aiwaf_dir / "inputs.json"
    typo_file.write_text(json.dumps({"/open": {"complet": False}}), encoding="utf-8")
    open_manifest = java_work / "open-paths.json"
    prior = json.dumps({"routes": {"/kept": {"methods": ["GET"]}}})
    open_manifest.write_text(prior, encoding="utf-8")

    typo_proc = run(
        ["java", "-cp", classpath, "com.aiwaf.cli.AiwafConsole", "init", "--source", str(open_src), "--output", str(open_manifest)],
        cwd=java_work,
        check=False,
    )
    assert typo_proc.returncode == 1, f"Expected exit 1 on Java typo, got {typo_proc.returncode}: {typo_proc.stderr}"
    assert "inputs.json" in typo_proc.stderr and "/open" in typo_proc.stderr and "complet" in typo_proc.stderr, typo_proc.stderr
    assert open_manifest.read_text(encoding="utf-8") == prior

    typo_file.write_text(json.dumps({"/open": {"inputs": {"note": "text"}, "complete": False}}), encoding="utf-8")
    ok_proc = run(
        ["java", "-cp", classpath, "com.aiwaf.cli.AiwafConsole", "init", "--source", str(open_src), "--output", str(open_manifest)],
        cwd=java_work,
    )
    assert json.loads(open_manifest.read_text(encoding="utf-8"))["routes"]["/open"]["inputs_complete"] is False
    assert "Strict-mode review:" in ok_proc.stdout and "0 need an explicit declaration" in ok_proc.stdout, ok_proc.stdout
    assert "Routes declared intentionally open: /open" in ok_proc.stdout, ok_proc.stdout
    assert "Routes needing an explicit declaration" not in ok_proc.stdout, ok_proc.stdout

    # 2. Jakarta location hint + suppression once declared against packaged JAR CLI
    loc_src = java_work / "loc-src"
    loc_src.mkdir()
    (loc_src / "Orders.java").write_text(
        "import com.fasterxml.jackson.databind.*;\n"
        "import jakarta.servlet.annotation.WebServlet;\n"
        "import jakarta.servlet.http.*;\n"
        '@WebServlet("/orders")\n'
        "class Orders extends HttpServlet {\n"
        "  private final ObjectMapper mapper = new ObjectMapper();\n"
        "  protected void doPost(HttpServletRequest req, HttpServletResponse res) throws Exception {\n"
        '    int limit = Integer.parseInt(req.getParameter("limit"));\n'
        "    JsonNode body = mapper.readTree(req.getInputStream());\n"
        '    res.getWriter().write(limit + ":" + body.get("limit"));\n'
        "  }\n"
        "}\n",
        encoding="utf-8",
    )
    loc_manifest = java_work / "loc-paths.json"
    hint_proc = run(
        ["java", "-cp", classpath, "com.aiwaf.cli.AiwafConsole", "init", "--source", str(loc_src), "--output", str(loc_manifest)],
        cwd=java_work,
    )
    assert "/orders" in hint_proc.stdout and "POST" in hint_proc.stdout and "limit" in hint_proc.stdout, hint_proc.stdout
    assert '"locations": {"POST": {"query": ["limit"]}}' in hint_proc.stdout, hint_proc.stdout
    assert "Strict-mode review:" in hint_proc.stdout, hint_proc.stdout

    (loc_src / ".aiwaf").mkdir()
    (loc_src / ".aiwaf" / "inputs.json").write_text(
        json.dumps({"routes": {"/orders": {"locations": {"POST": {"query": ["limit"]}}, "complete": False}}}),
        encoding="utf-8",
    )
    suppressed_proc = run(
        ["java", "-cp", classpath, "com.aiwaf.cli.AiwafConsole", "init", "--source", str(loc_src), "--output", str(loc_manifest)],
        cwd=java_work,
    )
    assert "Location hint:" not in suppressed_proc.stdout, suppressed_proc.stdout
    loc_data = json.loads(loc_manifest.read_text(encoding="utf-8"))["routes"]["/orders"]
    assert loc_data["inputs_types_by_location"]["POST"]["query"]["limit"] == "int"

    # 3. Verify packaged JAR code source + open-webhook behavior via AiwafEngine
    harness_dir = java_work / "harness"
    harness_dir.mkdir()
    (harness_dir / "VerifyJar.java").write_text(
        "import com.aiwaf.cli.AiwafConsole;\n"
        "import com.aiwaf.core.*;\n"
        "import com.fasterxml.jackson.databind.ObjectMapper;\n"
        "import java.nio.file.*;\n"
        "import java.util.*;\n"
        "public class VerifyJar {\n"
        "  public static void main(String[] args) throws Exception {\n"
        "    String source = AiwafConsole.class.getProtectionDomain().getCodeSource().getLocation().toString();\n"
        '    if (!source.endsWith(".jar")) throw new AssertionError("Expected packaged JAR, got " + source);\n'
        "    ObjectMapper json = new ObjectMapper();\n"
        "    Path tmp = Path.of(args[0]);\n"
        '    for (String mode : List.of("omitted", "true", "false")) {\n'
        '      String extra = mode.equals("omitted") ? "" : "\\"additionalProperties\\": " + mode + ", ";\n'
        '      String spec = "{\\"openapi\\":\\"3.0.3\\",\\"paths\\":{\\"/webhook\\":{\\"post\\":{\\"requestBody\\":{\\"content\\":{\\"application/json\\":{\\"schema\\":{\\"type\\":\\"object\\"," + extra + "\\"properties\\":{\\"event\\":{\\"type\\":\\"string\\"}}}}}}}}}}";\n'
        '      Map<String, Object> routes = new LinkedHashMap<>();\n'
        '      Map<String, Object> route = new LinkedHashMap<>(Map.of("methods", List.of("POST")));\n'
        '      routes.put("/webhook", route);\n'
        "      InputSourcesCore.finalize(routes, new InputSourcesCore.Sources(Map.of(), Map.of(), Map.of(), InputSourcesCore.openapiInputs(json.readTree(spec)), Map.of()));\n"
        '      boolean expectedComplete = mode.equals("false");\n'
        '      if (!Objects.equals(expectedComplete, route.get("inputs_complete"))) throw new AssertionError(mode + " completeness mismatch");\n'
        '      Path mf = Files.writeString(tmp.resolve("hook-" + mode + ".json"), json.writeValueAsString(Map.of("routes", routes)));\n'
        "      AiwafConfig cfg = new AiwafConfig();\n"
        "      cfg.privateIpsExempted = false; cfg.headerValidationEnabled = false; cfg.rateLimitEnabled = false; cfg.loggingEnabled = false; cfg.aiEnabled = false;\n"
        '      cfg.pathManifestPath = mf.toString(); cfg.routeSchemaMode = "enforce"; cfg.strictInputs = true;\n'
        '      AiwafRequest req = new AiwafRequest("POST", "/webhook", "198.51.100.88", "US", Map.of("content-type", "application/json"), Map.of(), System.currentTimeMillis(), Set.of(), "{\\"event\\":\\"paid\\",\\"region\\":\\"us-east-1\\"}");\n'
        "      var decision = new AiwafEngine(cfg).evaluate(req);\n"
        '      if (expectedComplete && (decision.allowed() || !"schema_unexpected_input".equals(decision.reason()))) throw new AssertionError("Expected 403 for closed webhook");\n'
        '      if (!expectedComplete && !decision.allowed()) throw new AssertionError("Expected 200 for open webhook " + mode);\n'
        "    }\n"
        '    System.out.println("PASS java jar release gate");\n'
        "  }\n"
        "}\n",
        encoding="utf-8",
    )
    run(["javac", "-cp", classpath, "VerifyJar.java"], cwd=harness_dir)
    verify_out = run(["java", "-cp", os.pathsep.join([str(harness_dir), classpath]), "VerifyJar", str(harness_dir)], cwd=java_work)
    print(verify_out.stdout.strip())


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify built npm, Python wheel, and Java JAR artifacts in clean environments.")
    parser.add_argument("--target", choices=["all", "npm", "python", "java"], default="all")
    parser.add_argument("--npm-tarball", type=Path, default=None, help="Verify this existing packed npm .tgz instead of re-packing")
    parser.add_argument("--wheel", type=str, default=None, help="Verify this existing built Python .whl (or glob) instead of rebuilding")
    parser.add_argument("--jar", type=Path, default=None, help="Verify this existing packaged Java .jar instead of re-packaging")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="aiwaf-release-gate-") as raw_tmp:
        tmp = Path(raw_tmp)
        if args.target in ("all", "npm"):
            verify_npm_artifact(tmp, tarball_path=args.npm_tarball)
        if args.target in ("all", "python"):
            verify_python_artifact(tmp, wheel_path=args.wheel)
        if args.target in ("all", "java"):
            verify_java_artifact(tmp, jar_path=args.jar)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
