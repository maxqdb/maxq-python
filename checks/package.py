"""Verify the installed distribution without importing the source checkout."""
import sys
from importlib.metadata import metadata
from pathlib import Path
from zipfile import ZipFile

wheel, = Path("dist").glob("*.whl")
if wheel.stat().st_size > 192 * 1024:
    sys.exit("Wheel exceeds 192 KiB")
with ZipFile(wheel) as archive:
    if sum(item.file_size for item in archive.infolist()) > 768 * 1024:
        sys.exit("Unpacked wheel exceeds 768 KiB")
    assert "maxq/py.typed" in archive.namelist()

package = metadata("maxq")
assert "Private :: Do Not Upload" in package.get_all("Classifier")
for requirement in package.get_all("Requires-Dist", []):
    marker = requirement.partition(";")[2].strip()
    if not marker.startswith('extra == "') or marker.count('"') != 2 or not marker.endswith('"'):
        sys.exit(f"Unexpected runtime dependency: {requirement}")
