"""Verify the installed distribution without importing the source checkout."""
import sys
import tarfile
from importlib.metadata import metadata
from pathlib import Path
from zipfile import ZipFile

wheel, = Path("dist").glob("*.whl")
if wheel.stat().st_size > 192 * 1024:
    sys.exit("Wheel exceeds 192 KiB")
with ZipFile(wheel) as archive:
    if sum(item.file_size for item in archive.infolist()) > 768 * 1024:
        sys.exit("Unpacked wheel exceeds 768 KiB")
    names = archive.namelist()
    assert "maxq/py.typed" in names
    assert any(name.endswith("/LICENSE") for name in names)

for sdist in Path("dist").glob("*.tar.gz"):
    with tarfile.open(sdist, "r:gz") as archive:
        sdist_names = archive.getnames()
        assert any(name.endswith("/LICENSE") for name in sdist_names)
        assert any(name.endswith("/maxq/py.typed") for name in sdist_names)

package = metadata("maxq")
assert package["License-Expression"] == "MIT"
assert "LICENSE" in (package.get_all("License-File") or [])
assert "Private :: Do Not Upload" not in (package.get_all("Classifier") or [])
for requirement in package.get_all("Requires-Dist", []):
    marker = requirement.partition(";")[2].strip()
    if not marker.startswith('extra == "') or marker.count('"') != 2 or not marker.endswith('"'):
        sys.exit(f"Unexpected runtime dependency: {requirement}")
