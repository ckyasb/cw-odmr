"""cProfile the per-pixel stage (get_pl_fit_result) of unmodified qdmpy. usage: <run_qdmpy_baseline args...> --profile-out FILE"""
import cProfile, pstats, sys, runpy
from pathlib import Path
out = sys.argv[sys.argv.index("--profile-out") + 1]
argv = [a for i, a in enumerate(sys.argv[1:]) if a != "--profile-out" and sys.argv[i] != "--profile-out"]
sys.argv = [str(Path(__file__).with_name("run_qdmpy_baseline.py"))] + argv
pr = cProfile.Profile()
pr.enable()
try:
    runpy.run_path(sys.argv[0], run_name="__main__")
finally:
    pr.disable()
    pr.dump_stats(out)
    st = pstats.Stats(out)
    st.sort_stats("cumulative").print_stats(r"qdmpy|pygpufit|pycpufit|scipy/optimize|concurrent", 28)
