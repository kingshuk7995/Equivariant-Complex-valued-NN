def tiles(h, w, p=64):
    return (h // p) * (w // p)


print("Non-overlapping 64x64 tiles:")
print(f"  full ALOS-2 SF image 22608 x 8080 : {tiles(22608, 8080):6d}  (paper: 44,478 -> consistent)")
print(f"  crop 4200 x 2000                  : {tiles(4200, 2000):6d}  (paper says experiments use this crop)")
print(f"  PolSF, paper says 3,397 tiles from the 4200 x 2000 crop -> impossible (> {tiles(4200, 2000)}); "
      "check actual PolSF size / stride in data loader")
print(f"  PolSF README crop box (736,2832,3520,7888) = 2784 x 5056: {tiles(5056, 2784):6d}  "
      "(= 3,397 -> resolves the inconsistency)")
print(f"  PolSF test split 15% of 3397 = {0.15 * 3397:.0f} tiles = {0.15 * 3397 * 4096 / 1e6:.2f} M pixels")

POLSF_EPOCH_S, POLSF_EPOCHS = 38, 500
ALOS_EPOCH_S, ALOS_EPOCHS = 22, 50
SEEDS = 3
run_polsf_h = POLSF_EPOCH_S * POLSF_EPOCHS / 3600
run_alos_h = ALOS_EPOCH_S * ALOS_EPOCHS / 3600

e1_models = 8
e2_runs_frac = 2 * SEEDS * (0.10 + 0.25 + 0.50)
e3_new = 4
polsf = run_polsf_h * (e1_models * SEEDS + e2_runs_frac + e3_new * SEEDS)
alos = run_alos_h * (e1_models * SEEDS + e3_new * SEEDS)

print(f"\nOne PolSF run  = {run_polsf_h:.1f} A100-h ; one ALOS-2 run = {run_alos_h:.2f} A100-h")
print(f"E1-E3 PolSF    = {polsf:.0f} A100-h ; ALOS-2 = {alos:.0f} A100-h")
for slowdown in (3, 6):
    print(f"  on 8 GB GPU at {slowdown}x slower: {(polsf + alos) * slowdown:.0f} GPU-h "
          f"= {(polsf + alos) * slowdown / 24:.0f} days of 24/7 compute")
for ep in (100, 150):
    f = ep / POLSF_EPOCHS
    print(f"  with PolSF capped at {ep} epochs: {(polsf * f + alos) * 3:.0f}-{(polsf * f + alos) * 6:.0f} GPU-h")
