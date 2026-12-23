"""The web page's script must at least parse: one syntax error (such as a name declared twice, which two merged
branches can cause without a merge conflict) stops the whole page from loading anything."""
import re
import shutil
import subprocess
from pathlib import Path

import pytest

PAGE = Path(__file__).resolve().parent.parent / "fso" / "web" / "index.html"


@pytest.mark.skipif(not shutil.which("node"), reason="needs Node.js (GitHub's runners have it)")
def test_page_script_parses(tmp_path):
    scripts = re.findall(r"<script>(.*?)</script>", PAGE.read_text(encoding="utf-8"), re.S)
    assert scripts
    for i, js in enumerate(scripts):
        f = tmp_path / f"page{i}.js"
        f.write_text(js, encoding="utf-8")
        got = subprocess.run(["node", "--check", str(f)], capture_output=True, text=True)
        assert got.returncode == 0, got.stderr
