"""Install the bundled Windows x64 CPython 3.13 wheels without contacting a server."""
import argparse
import platform
import struct
import subprocess
import sys
import venv
from pathlib import Path

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile",choices=["run","baseline","gpu"])
    args=parser.parse_args()
    if sys.version_info[:2]!=(3,13) or sys.platform!="win32" or struct.calcsize("P")!=8 or platform.machine().lower() not in ("amd64","x86_64"):
        parser.error("Offline wheels need 64-bit CPython 3.13 for Windows x64.")
    root=Path(__file__).resolve().parent
    env=root/{"run":".venv","baseline":".venv-baseline","gpu":".venv-gpu"}[args.profile]
    if env.exists() and not (env/"pyvenv.cfg").is_file():
        parser.error(f"Directory is not a virtual environment: {env}")
    venv.EnvBuilder(with_pip=True).create(env)
    req=root/("Baseline/requirements.txt" if args.profile=="baseline" else "requirements.txt")
    python=env/"Scripts/python.exe"
    install=[str(python),"-m","pip","install","--disable-pip-version-check","--no-index",
             "--find-links",str(root/"offline_wheels"),"-r",str(req)]
    if args.profile=="gpu":
        install.extend(["--find-links",str(root/"cuda_wheel"),"torch==2.12.1+cu130"])
    subprocess.run(install,check=True)
    subprocess.run([str(python),"-m","pip","check"],check=True)
    print("Ready:",python)

if __name__=="__main__":main()
