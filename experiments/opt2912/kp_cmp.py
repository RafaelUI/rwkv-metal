"""python kp_cmp.py REF.npz GOT.npz -- макс. отн. расхождение градиентов"""
import sys, numpy as np
a, b = np.load(sys.argv[1]), np.load(sys.argv[2])
print(" ".join(f"{(np.abs(a[k]-b[k]).max()/(np.abs(a[k]).max()+1e-12)):.1e}" for k in a.files))
