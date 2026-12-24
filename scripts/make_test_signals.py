"""Create a test-signal suite for checking the app end to end (upload -> auto-detect -> classify -> physics).

All signals are cut from the held-out 3 HP CWRU recordings (never seen by the cross-load classifier) at
6-8 s into each file, so they do not overlap the demo samples (3-5 s). Each group exercises one part of
the pipeline; data/test_signals/manifest.csv lists every file with the result it should give.

Usage: python scripts/make_test_signals.py        then: python scripts/run_test_signals.py
"""
import csv
import sys
from pathlib import Path

import numpy as np
import scipy.io as sio
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from intellimaintain import config  # noqa: E402
from intellimaintain.ml import cwru  # noqa: E402

OUT = config.ROOT / "data" / "test_signals"
FS = config.FS
OFFSET_S, SECONDS = 6.0, 2.0
TEST_3HP = [100, 121, 188, 225, 108, 172, 212, 133, 200, 237]
rng = np.random.default_rng(42)
rows: list[dict] = []


def cut(num: int, seconds: float = SECONDS) -> np.ndarray:
    x = cwru.load_file(cwru.BY_NUMBER[num])
    s = int(OFFSET_S * FS)
    return x[s:s + int(seconds * FS)]


def add_noise(x: np.ndarray, snr_db: float) -> np.ndarray:
    return x + rng.normal(0, np.sqrt(np.mean(x ** 2) / 10 ** (snr_db / 10)), size=len(x))


def write_csv(path: Path, x: np.ndarray, fs: int | None, header: dict | None, time_col: bool = True,
              col: str = "vibration_g") -> None:
    with open(path, "w", encoding="utf-8") as f:
        for k, v in (header or {}).items():
            f.write(f"# {k}={v}\n")
        if time_col:
            f.write(f"time,{col}\n")
            for i, v in enumerate(x):
                f.write(f"{i / fs:.6f},{v:.6f}\n")
        else:
            f.write("\n".join(f"{v:.6f}" for v in x) + "\n")


def add(group: str, name: str, num: int | None, expect_label: str, expect_fault: str, purpose: str,
        expect_fs: int | str = FS, expect_rpm: float | str = "") -> None:
    c = cwru.BY_NUMBER[num] if num else None
    rows.append({"file": f"{group}/{name}", "group": group, "source": f"{num}.mat" if num else "synthetic",
                 "true_label": c.label if c else "", "expect_label": expect_label, "expect_fault": expect_fault,
                 "expect_fs": expect_fs, "expect_rpm": expect_rpm if expect_rpm != "" else (c.rpm if c else ""),
                 "purpose": purpose})


def label_fault(num: int) -> tuple[str, str]:
    c = cwru.BY_NUMBER[num]
    return c.label, cwru.fault_type_of(c.label)


def main() -> None:
    for g in ["01_clean", "02_noise", "03_metadata", "04_formats", "05_sampling_rate", "06_edge_cases"]:
        (OUT / g).mkdir(parents=True, exist_ok=True)

    # 01 clean: one file per class, full header -> exact label expected
    for num in TEST_3HP:
        lab, ft = label_fault(num)
        name = f"{lab.lower()}_3hp.csv"
        write_csv(OUT / "01_clean" / name, cut(num), FS,
                  {"fs": FS, "rpm": cwru.BY_NUMBER[num].rpm, "source": f"CWRU {num}.mat label={lab} load=3HP"})
        add("01_clean", name, num, lab, ft, "baseline: every class, metadata in header")

    # 02 noise robustness: white noise at decreasing SNR (fault type expected; label may drift at low SNR)
    for num in [172, 133, 188]:
        lab, ft = label_fault(num)
        for snr in [20, 10, 5, 0]:
            name = f"{lab.lower()}_snr{snr}db.csv"
            write_csv(OUT / "02_noise" / name, add_noise(cut(num), snr), FS,
                      {"fs": FS, "rpm": cwru.BY_NUMBER[num].rpm, "source": f"CWRU {num}.mat + noise {snr} dB"})
            add("02_noise", name, num, lab if snr >= 10 else "", ft,
                f"robustness: white noise at {snr} dB SNR (label not required below 10 dB)")

    # 03 metadata: how fs and rpm are found when the file does not state them
    lab, ft = label_fault(108)
    write_csv(OUT / "03_metadata" / "ir_time_column_only.csv", cut(108), FS, None)
    add("03_metadata", "ir_time_column_only.csv", 108, lab, ft, "fs from time column, rpm estimated from spectrum")
    lab, ft = label_fault(237)
    write_csv(OUT / "03_metadata" / "or_values_only.csv", cut(237), FS, None, time_col=False)
    add("03_metadata", "or_values_only.csv", 237, lab, ft, "no time column, no header: fs and rpm assumed")
    lab, ft = label_fault(212)
    write_csv(OUT / "03_metadata" / "ir021_1730rpm.csv", cut(212), FS, None)
    add("03_metadata", "ir021_1730rpm.csv", 212, lab, ft, "rpm read from the file name")
    lab, ft = label_fault(100)
    write_csv(OUT / "03_metadata" / "normal_3hp_load.csv", cut(100), FS, None, time_col=False)
    add("03_metadata", "normal_3hp_load.csv", 100, lab, ft, "rpm from '3hp' in the file name (values only)")

    # 04 file formats
    lab, ft = label_fault(133)
    np.savetxt(OUT / "04_formats" / "or007_3hp.txt", cut(133), fmt="%.6f")
    add("04_formats", "or007_3hp.txt", 133, lab, ft, "plain .txt, one value per line")
    lab, ft = label_fault(225)
    np.save(OUT / "04_formats" / "ball021_3hp.npy", cut(225))
    add("04_formats", "ball021_3hp.npy", 225, lab, ft, "NumPy .npy array (no metadata)")
    lab, ft = label_fault(172)
    sio.savemat(OUT / "04_formats" / "X172_ir014.mat", {"X172_DE_time": cut(172).reshape(-1, 1),
                                                         "X172RPM": np.array([[1730]])})
    add("04_formats", "X172_ir014.mat", 172, lab, ft, "MATLAB .mat in CWRU layout with RPM variable")

    # 05 sampling rate: 48 kHz and 24 kHz versions must be resampled to 12 kHz before classification
    for num, fs_new in [(212, 48000), (121, 24000)]:
        lab, ft = label_fault(num)
        y = resample_poly(cut(num), fs_new // FS, 1)
        name = f"{lab.lower()}_{fs_new // 1000}khz.csv"
        write_csv(OUT / "05_sampling_rate" / name, y, fs_new, {"fs": fs_new, "rpm": cwru.BY_NUMBER[num].rpm})
        add("05_sampling_rate", name, num, lab, ft, f"recorded at {fs_new} Hz: app must resample to 12 kHz",
            expect_fs=fs_new)

    # 06 edge cases: the app should fail clearly or stay sensible, never crash
    write_csv(OUT / "06_edge_cases" / "too_short_1000_samples.csv", cut(108)[:1000], FS, {"fs": FS, "rpm": 1730})
    add("06_edge_cases", "too_short_1000_samples.csv", 108, "", "ERROR", "shorter than one 2048-sample window: "
        "clear error expected")
    write_csv(OUT / "06_edge_cases" / "flat_zero_signal.csv", np.zeros(2 * FS), FS, {"fs": FS, "rpm": 1730})
    add("06_edge_cases", "flat_zero_signal.csv", None, "", "ERROR", "dead sensor (all zeros): must be refused, "
        "never reported as a healthy bearing", expect_rpm=1730)
    write_csv(OUT / "06_edge_cases" / "normal_scaled_x10.csv", cut(100) * 10, FS, {"fs": FS, "rpm": 1730})
    add("06_edge_cases", "normal_scaled_x10.csv", 100, "", "ANY", "healthy signal in other units (x10 "
        "amplitude): shows sensitivity to calibration")
    write_csv(OUT / "06_edge_cases" / "ir007_long_20s.csv", cut(108, 20.0), FS, {"fs": FS, "rpm": 1730})
    add("06_edge_cases", "ir007_long_20s.csv", 108, "IR_007", "Inner race", "long recording (20 s)")

    with open(OUT / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} test signals + manifest.csv to {OUT.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
