"""What a release publishes agrees with itself."""

import re
from pathlib import Path

ROOT = Path(__file__).parent.parent


def test_the_citation_names_the_version_of_the_package():
    package = re.search(r'^version = "(.+)"$', (ROOT / "pyproject.toml").read_text(), re.M)[1]
    cited = re.search(r"^version: (.+)$", (ROOT / "CITATION.cff").read_text(), re.M)[1]
    assert cited == package
