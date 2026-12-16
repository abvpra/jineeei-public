"""static/js/NN-*.js is the source of the front end; /static/app.js is their concatenation in manifest order."""

import shutil
import subprocess

import pytest
from test_web import client  # noqa: F401  (the same TestClient / app fixture as test_web.py)

from jineeei.web import jsbundle

MAX_BYTES = 150_000


def test_manifest_lists_every_file_once():
    listed = [n.strip() for n in (jsbundle.JS / "manifest.txt").read_text().splitlines() if n.strip()]
    on_disk = sorted(p.name for p in jsbundle.JS.glob("*.js"))
    assert len(listed) == len(set(listed)), "manifest.txt lists a file twice"
    assert sorted(listed) == on_disk, "manifest.txt and static/js/*.js differ (stray or missing file)"


def test_files_are_small_enough():
    for f in jsbundle.files():
        size = f.stat().st_size
        assert size <= MAX_BYTES, f"split {f.name}: {size:,} bytes > {MAX_BYTES:,}"


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_bundle_passes_node_check(tmp_path):
    p = tmp_path / "bundle.js"
    p.write_bytes(jsbundle.bundle_text().encode("utf-8"))
    r = subprocess.run(["node", "--check", str(p)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_served_app_js_is_the_bundle(client):  # noqa: F811
    r = client.get("/static/app.js")
    assert r.status_code == 200
    assert r.content == jsbundle.bundle_text().encode("utf-8")


def test_index_stamps_bundle_hash(client):  # noqa: F811
    assert f"/static/app.js?v={jsbundle.bundle_hash()}" in client.get("/").text
