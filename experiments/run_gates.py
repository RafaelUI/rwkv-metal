"""Прогон всех гейтов tests/test_*.py (скрипты и pytest-файлы) в данном интерпретаторе.

python experiments/run_gates.py OUT.jsonl [--timeout 1800]
Пишет по строке JSON на гейт: имя, код возврата, время, хвост вывода, своп до/после.
"""
import json, os, re, subprocess, sys, time

out_path = sys.argv[1]
timeout = int(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[2] == "--timeout" else 1800
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
tests = sorted(f for f in os.listdir(os.path.join(root, "tests"))
               if f.startswith("test_") and f.endswith(".py"))

def swap_mb():
    s = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
    m = re.search(r"used = ([\d.]+)M", s)
    return float(m.group(1)) if m else -1.0

with open(out_path, "a") as fo:
    for t in tests:
        path = os.path.join("tests", t)
        src = open(os.path.join(root, path), encoding="utf-8").read()
        if re.search(r"(?m)^def test_", src):
            cmd = [sys.executable, "-m", "pytest", "-q", "-x", path]
        else:
            cmd = [sys.executable, path]
        s0, t0 = swap_mb(), time.time()
        try:
            r = subprocess.run(cmd, cwd=root, capture_output=True, text=True, timeout=timeout)
            code, outp = r.returncode, (r.stdout + r.stderr)
        except subprocess.TimeoutExpired as e:
            code, outp = "timeout", str(e.stdout or "")[-2000:]
        rec = dict(test=t, code=code, sec=round(time.time() - t0, 1), swap0=s0, swap1=swap_mb(),
                   tail=outp[-1500:])
        fo.write(json.dumps(rec, ensure_ascii=False) + "\n"); fo.flush()
        print(t, code, rec["sec"], flush=True)
print("DONE", flush=True)
