import matplotlib
import pytest

matplotlib.use("Agg")


@pytest.fixture(autouse=True)
def close_matplotlib_figures():
    yield
    import matplotlib.pyplot as plt

    plt.close("all")
