 import base64
 import pathlib
 lines = []
 lines.append("#!/bin/bash")
 lines.append("# Free Claude Code - Instalador iMac 2010")
 lines.append("set -euo pipefail")
 lines.append("echo Hello")
 script = "\n".join(lines)
 encoded = base64.b64encode(script.encode()).decode()
 pathlib.Path("installer_b64.txt").write_text(encoded)
 print("Done:", len(encoded))
