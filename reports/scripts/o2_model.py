# O2 P3 cost model: FC on the NPU with M activation rows resident in BRAM and
# the weight matrix B streamed once per M-row block (4 int8 lanes per row).
# Calibrated on the board profile of 2026-12-11 (public_test_1, 75 MHz):
#   FC NPU 925.7M cycles for 574M streamed B words over ~4.6M B rows
#   -> about 76 cycles of fixed overhead per B row (AR latency, flush, 1-word write).
#   FC CPU side (requant + bias + loop) 275M for ~4.6M outputs -> ~60 c/output.
import math
R = 125                       # activation rows (sequence length)
LAYERS = 8
FCS = [(512, 512)] * 4 + [(2048, 512), (512, 2048)]   # (N out, K depth) per layer
words = sum(n * k // 4 for n, k in FCS) * LAYERS       # B words per A row
outs = sum(n for n, k in FCS) * LAYERS                 # outputs per A row
print(f"B words per A row {words/1e6:.2f}M, outputs per A row {outs}, MACs/sample {R*words*4/1e9:.2f}G")

BURST = 256          # max AXI burst (words); 4 KiB boundary also 1024 words
AR_LAT = 40          # cycles from AR to first R beat (calibrated range 30-50)
CPU_REQ = 60         # CPU cycles per output for bias+requant+store (measured)
CPU_STORE = 6        # CPU cycles per output if NPU returns final int8 (copy/invalidate only)

def fc_cycles(M, hw_requant, outstanding=1):
    blocks = math.ceil(R / M)
    # B streaming: per burst, AR latency is hidden if 2 outstanding reads.
    eff = 1.0 if outstanding >= 2 else BURST / (BURST + AR_LAT)
    stream = blocks * words / eff
    # Output writes: M int32 words per B row (or M bytes buffered as int8).
    w = (blocks * outs * (M if not hw_requant else M / 4)) * 0.5  # half overlaps with reads
    a_load = blocks * sum(k // 4 * M for n, k in FCS) * LAYERS
    npu = stream + w + a_load
    cpu = R * outs * (CPU_STORE if hw_requant else CPU_REQ)
    return npu, cpu

print("baseline FC: NPU 0.926G + CPU 0.275G = 1.20G per sample; other ops 0.635G")
for M in (1, 8, 16, 32):
    for hw in (False, True):
        for out in (1, 2):
            npu, cpu = fc_cycles(M, hw, out)
            tot = npu + cpu
            print(f"M={M:2d} requant={'NPU' if hw else 'CPU'} outstanding={out}: "
                  f"NPU {npu/1e6:6.1f}M CPU {cpu/1e6:6.1f}M FC {tot/1e9:.3f}G "
                  f"-> sample {(0.635e9+tot)/1e9:.2f}G, 5 samples {5*(0.635e9+tot)/1e9:.1f}G, "
                  f"MAC lanes {4*M}")
