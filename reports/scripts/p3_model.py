# P3 analytic model for O1. Per-class element counts and baseline cycles come from
# the board profile (join_ew.py classes). Rates in cycles/element.
# measured: LUT1D=15.6, LUT2D=23 (node 16, real data), LUT2D build 8.2M/table, LUT1D build 42K.
# estimated: ARITH (one exact requant per element, separable 1D int32 tables) and MEANF.
import sys
classes = [  # name, nodes, elems/node, baseline cycles, kind
 ("MEAN last-axis",            34, 64000, 326301245, "mean"),
 ("ADD att + scalar",           8,125000, 259918824, "scalar"),
 ("SUB C[512] - act",          17, 64000, 239365127, "const_vec"),
 ("SQDIFF act,[row]",          17, 64000, 235978412, "row"),
 ("ADD att + mask[col]",        8,125000, 218232286, "col"),
 ("ADD act + act",             25, 64000, 197063998, "full"),
 ("MUL [row] * act",           17, 64000, 132937751, "row"),
 ("MUL [row] * C[512]",        17, 64000, 128729291, "row"),
 ("MUL act * act",             17, 64000,  81369268, "full"),
 ("ADD [125,512] + act",        8, 64000,  63274890, "full"),
 ("MUL att * scalar",           2,125000,  35088876, "scalar"),
 ("ADD act + C",                1, 64000,   9161870, "full"),
 ("small (RSQRT, ADD[row]+C)", 35,   125,   2045283, "small"),
]
LUT1D, LUT2D, LUT2D_BUILD, LUT1D_BUILD = 15.6, 23.0, 8.2e6, 42e3
def option(name, arith, meanf, use2d):
    tot=0; tables=0
    for n,cnt,el,base,k in classes:
        if k=="mean": c=cnt*el*meanf
        elif k=="scalar": c=cnt*(el*LUT1D+LUT1D_BUILD)
        elif k=="small": c=base
        elif k=="col": c=cnt*(el*LUT1D+LUT1D_BUILD*2)   # runtime distinct-value LUTs; mask has 1-2 values
        elif use2d: c=cnt*el*LUT2D; tables+=cnt
        else: c=cnt*el*arith
        tot+=c
    return tot,tables
base=sum(c[3] for c in classes)
print(f"baseline elementwise {base/1e9:.3f}G per sample")
for arith in (30,40,55):
    for use2d in (False,True):
        t,tb=option("x",arith,4,use2d)
        tag="B 2D-LUT@Prepare" if use2d else "A arith fast path"
        extra=f"  tables {tb} = {tb*64/1024:.1f} MB, Prepare {tb*LUT2D_BUILD/75e6:.1f} s" if use2d else ""
        print(f"arith={arith:2d} {tag:18s} {t/1e9:.3f}G  per-sample total {(3.286e9-base+t)/1e9:.2f}G{extra}")
