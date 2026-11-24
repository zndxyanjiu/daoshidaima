import matplotlib.pyplot as plt

# Assumes `wind_random_distrib` and `wind_rose` are imported from your converted modules.


def run_test_subplots():
    options = {
        "anglenorth": 0,
        "angleeast": 90,
        "labels": ["N (0°)", "NE (45°)", "E (90°)", "SE (135°)", "S (180°)", "SW (225°)", "W (270°)", "NW (315°)"],
        "freqlabelangle": "auto",
        "legendtype": 0,
        "min_radius": 0.25,
        "titlestring": "",
    }

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    speed, direction = wind_random_distrib(8760, 20)
    wind_rose(direction, speed, {**options, "axes": axes[0]})

    speed, direction = wind_random_distrib(8760, 30)
    wind_rose(direction, speed, {**options, "axes": axes[1]})

    speed, direction = wind_random_distrib(8760, 30)
    wind_rose(direction, speed, {**options, "axes": axes[2]})

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    run_test_subplots()