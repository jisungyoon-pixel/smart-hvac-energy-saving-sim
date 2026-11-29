"""생활 패턴을 학습해 미리 난방하는 제어의 간단한 계산 모델 (합성 데이터)."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

rng = np.random.default_rng(42)
STEP = 10                                  # 분
N = 24 * 60 // STEP
hour = np.arange(N) * STEP / 60
C, K, PMAX = 2.0e6, 80.0, 2000.0           # 열용량 J/K, 열손실 W/K, 난방 열출력 W
TARGET, ECO = 22.0, 16.0
COP, PRICE = 3.0, 150.0                    # 성능계수, 가정한 전기요금 원/kWh


def occupancy():
    leave, back = rng.normal(8.5, 0.4), rng.normal(18.0, 0.5)
    return (hour < leave) | (hour >= back)


history = np.array([occupancy() for _ in range(14)])   # 2주간 생활 기록
prob = history.mean(axis=0)                            # 시각별 재실 확률
today = occupancy()
outside = 2 + 5 * np.sin(2 * np.pi * (hour - 9) / 24)


def run(mode):
    temp, temps, power = TARGET, [], []
    for i in range(N):
        if mode == "always":
            goal = TARGET
        else:
            soon = prob[(i + np.arange(0, 7)) % N].max()   # 앞으로 1시간의 재실 확률
            goal = TARGET if today[i] or soon > 0.5 else ECO
        # 열손실 보상 + 목표 온도까지의 비례 제어
        p = np.clip(K * (goal - outside[i]) + 1500 * (goal - temp), 0, PMAX)
        temp += (p - K * (temp - outside[i])) * STEP * 60 / C
        temps.append(temp)
        power.append(p)
    temps, power = np.array(temps), np.array(power)
    kwh = power.sum() / COP * STEP / 60 / 1000
    return temps, power, kwh, np.abs(temps[today] - TARGET).mean()


results = {m: run(m) for m in ("always", "smart")}
out = Path("results")
out.mkdir(exist_ok=True)
with open(out / "summary.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["mode", "energy_kwh", "cost_krw", "mean_temp_error_when_home_C"])
    for m, (_, _, kwh, err) in results.items():
        w.writerow([m, f"{kwh:.2f}", f"{kwh * PRICE:.0f}", f"{err:.2f}"])

fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
for m, (temps, power, _, _) in results.items():
    axes[0].plot(hour, temps, label=m)
    axes[1].plot(hour, power, label=m)
axes[0].fill_between(hour, ECO - 1, TARGET + 1, where=today, alpha=0.1, label="occupied")
axes[0].set_ylabel("indoor temp (C)")
axes[1].set(xlabel="time (h)", ylabel="heat output (W)")
for a in axes:
    a.legend()
fig.tight_layout()
fig.savefig(out / "overview.png", dpi=150)
print((out / "summary.csv").read_text())
