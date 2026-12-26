"""load_libraries.py SERVERS PROGRAM...: loads the Windows libraries inside exported programs with only the DLLs that the package has beside its servers"""

import ctypes
import os
import re
import sys
import tempfile
from pathlib import Path

os.add_dll_directory(str(Path(sys.argv[1]).resolve()))
loaded = 0
with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
    for program in sys.argv[2:]:
        data = Path(program).read_bytes()
        for found in re.finditer(b"MZ\x90\x00", data):
            header = int.from_bytes(data[found.start() + 60 :][:4], "little")
            if header > 4096 or data[found.start() + header :][:4] != b"PE\0\0":
                continue
            library = Path(folder) / f"{loaded}.dll"
            library.write_bytes(data[found.start() :])
            ctypes.WinDLL(str(library))
            loaded += 1
        print(program, "has", loaded, "libraries that load so far")
sys.exit(loaded == 0)
