"""Fail if any binary in a folder needs a newer glibc than the target has.

    python check_glibc.py dist/geoassist 2.28
"""

import pathlib
import re
import subprocess
import sys

root, limit = pathlib.Path(sys.argv[1]), tuple(map(int, sys.argv[2].split(".")))
highest, bad, n = (0, 0), [], 0
for p in sorted(root.rglob("*")):
    if p.is_symlink() or not p.is_file():
        continue
    with p.open("rb") as fh:
        if fh.read(4) != b"\x7fELF":
            continue
    n += 1
    text = subprocess.run(["objdump", "-T", str(p)], capture_output=True, text=True,
                          check=True).stdout
    need = max((tuple(map(int, v.split("."))) for v in re.findall(r"GLIBC_(\d+\.\d+)", text)),
               default=(0, 0))
    highest = max(highest, need)
    if need > limit:
        bad.append(f"{p.relative_to(root)} needs glibc {need[0]}.{need[1]}")
if not n:
    sys.exit(f"no binaries found in {root}")
print(f"{n} binaries checked, highest glibc needed: {highest[0]}.{highest[1]}, "
      f"target: {sys.argv[2]}")
if bad:
    sys.exit("\n".join(bad))
