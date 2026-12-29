"""Compile the optional CPython 3.10+ stable ABI bridge on x64."""
import os
from pathlib import Path
import shlex
import subprocess
import sys
import sysconfig

Path("target").mkdir(exist_ok=True)
inc = sysconfig.get_path("include")
if os.name == "nt":
    libs = Path(sys.base_prefix) / "libs"
    if "CC" in os.environ:
        cmd = shlex.split(os.environ["CC"]) + [
            "-shared", "-O3", "-I"+inc, "python/short.c",
            str(libs / "python3.lib"), "-o", "target/_short.pyd"]
    else:
        from setuptools._distutils.ccompiler import new_compiler
        compiler = new_compiler()
        objs = compiler.compile(["python/short.c"], output_dir="target",
                                include_dirs=[inc], extra_postargs=["/O2", "/MD"])
        compiler.link_shared_object(objs, "target/_short.pyd",
                                    libraries=["python3"], library_dirs=[str(libs)])
        sys.exit(0)
else:
    cmd = shlex.split(os.environ.get("CC", "cc")) + [
        "-shared", "-fPIC", "-O3", "-I"+inc, "python/short.c",
        "-o", "target/_short.abi3.so"]
subprocess.run(cmd, check=True)
