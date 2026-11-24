import matplotlib.pyplot as plt
import pandas as pd

FJ = 27
x = (
    pd.read_excel("桂山数据.xlsx", usecols="A", skiprows=1, nrows=FJ, header=None)
    .iloc[:, 0]
    .to_numpy(dtype=float)
)
y = (
    pd.read_excel("桂山数据.xlsx", usecols="B", skiprows=1, nrows=FJ, header=None)
    .iloc[:, 0]
    .to_numpy(dtype=float)
)

plt.figure()
plt.scatter(x[:FJ], y[:FJ], s=20, c="k", label="Turbines")
for ii in range(len(x)):
    plt.text(x[ii], y[ii], str(ii + 1))

plt.xlabel("X-Coordinates/m")
plt.ylabel("Y-Coordinates/m")
plt.legend()
plt.show()