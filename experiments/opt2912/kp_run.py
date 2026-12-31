"""python kp_run.py SCRIPT [args...] -- поставить kpatch (режим KPATCH) и выполнить скрипт."""
import os, runpy, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kpatch  # noqa
if os.environ.get("V4"):   # V4=prefetch,spread,unroll2 (0/1) -- обратное ядро v4 вместо v3
    import bwd_v4
    bwd_v4.PREFETCH[0], bwd_v4.SPREAD[0], bwd_v4.UNROLL2[0] = (c == "1" for c in os.environ["V4"].split(","))
    bwd_v4.install()
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
print("kpatch:", kpatch.MODE, kpatch.SEEN, flush=True)
