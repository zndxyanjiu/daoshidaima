import matplotlib.pyplot as plt
import pandas as pd

wind_speeds = (
    pd.read_excel("桂山风向.xlsx", usecols="B", skiprows=0, nrows=186, header=None)
    .iloc[:, 0]
    .to_numpy(dtype=float)
)
wind_directions = (
    pd.read_excel("桂山风向.xlsx", usecols="A", skiprows=0, nrows=186, header=None)
    .iloc[:, 0]
    .to_numpy(dtype=float)
)

fig = plt.figure()
ax = fig.add_subplot(111, projection="polar")
# Matches MATLAB's polarhistogram(windSpeeds, 'Normalization', 'pdf', 'DisplayStyle', 'stairs')
ax.hist(wind_speeds, density=True, histtype="step")
plt.show()