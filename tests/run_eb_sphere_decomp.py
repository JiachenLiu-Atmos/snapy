"""Compare two-process sphere transport with serial transport."""

import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile


def run_pair(command, env):
    # --standalone: torchrun holds a port of its own for the two ranks (#467)
    child = subprocess.Popen(
        [shutil.which("torchrun"), "--standalone", "--local-addr=127.0.0.1",
         "--no-python", "--nproc-per-node=2"] + command, env=env)
    try:
        if child.wait(timeout=90):
            raise RuntimeError("distributed cubed-sphere comparison failed")
    finally:
        if child.poll() is None:
            child.terminate()  # torchrun stops its ranks
            child.wait()


def main():
    command = [
        str(Path(sys.argv[1]).resolve()),
        "--gtest_filter=SphereEmbeddedTransport.owner_graph_agrees_after_panel_subdivision",
    ]
    with tempfile.TemporaryDirectory() as directory:
        env = dict(os.environ, BACKEND="gloo", DEVICE="cpu", WORLD_SIZE="1",
                   RANK="0", LOCAL_RANK="0", MASTER_ADDR="127.0.0.1",
                   SNAPY_SPHERE_REFERENCE=str(Path(directory) / "reference.pt"))
        for key in ("PROCESS_RANK", "PROCESS_WORLD_SIZE"):
            env.pop(key, None)
        for _, interface in socket.if_nameindex():
            if interface in ("lo", "lo0"):
                env.setdefault("GLOO_SOCKET_IFNAME", interface)
                break
        subprocess.run(command, env=env, check=True)
        run_pair(command, env)


if __name__ == "__main__":
    main()
