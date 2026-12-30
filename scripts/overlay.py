from pathlib import Path
import shutil
import subprocess as sp

def apply(root, src, key):
    tree = src / key
    def patch(name):
        sp.run(["git", "apply", "--whitespace=nowarn", str(root / "patches" / (name + ".patch"))], cwd=tree, check=True)
    patch(key)
    if key == "qwen-api":
        api = tree / "terminal/serve"
        shutil.copyfile(api / "server.py", api / "server_dual.py")
        patch("qwen-dual")
