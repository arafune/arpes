"""Unit test for tarpes.py."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import matplotlib.pyplot as plt
import numpy as np
import pytest
import xarray as xr
from IPython.display import HTML
from matplotlib.animation import FuncAnimation
from matplotlib.figure import Figure

from arpes.analysis import tarpes
from arpes.plotting.movie import (
    _replace_after_col,
    _replace_after_row,
    movie,
    plot_movie_and_evolution,
)


@pytest.fixture(autouse=True)
def close_figure():
    yield
    plt.close("all")


@pytest.fixture
def sample_data(mock_tarpes: list[xr.DataArray]):
    return tarpes.build_crosscorrelation(
        mock_tarpes,
        delayline_dim="position",
        delayline_origin=100.31,
    )


@pytest.fixture
def mock_animation_encoding(monkeypatch):
    """Mock video encoding to skip expensive FFmpeg operations.
    
    This patches FuncAnimation.to_html5_video and save methods
    to prevent actual video encoding while testing function behavior.
    """
    monkeypatch.setattr(
        FuncAnimation,
        "to_html5_video",
        lambda self: "<mock-html5-video>",
    )
    monkeypatch.setattr(FuncAnimation, "save", MagicMock())
    yield


def test_find_t_for_max_intensity(mock_tarpes: list[xr.DataArray]) -> None:
    """Test for find_t_for_max_intensity."""
    tarpes_dataarray = tarpes.build_crosscorrelation(
        mock_tarpes,
        delayline_dim="position",
        delayline_origin=100.31,
    )
    np.testing.assert_allclose(
        tarpes.find_t_for_max_intensity(tarpes_dataarray),
        1021.2881894590657,
        rtol=1e-5,
    )
    tarpes_dataarray = tarpes.build_crosscorrelation(
        mock_tarpes,
        delayline_dim="position",
        delayline_origin=100.31,
        convert_position_to_time=None,
    )
    assert tarpes.find_t_for_max_intensity(tarpes_dataarray) == 0.15308724832215148

    tarpes_dataarray = tarpes.build_crosscorrelation(
        mock_tarpes,
        delayline_dim="position",
        delayline_origin=0.0,
        convert_position_to_time=None,
    )
    assert tarpes.find_t_for_max_intensity(tarpes_dataarray) == 100.46308724832215


def test_as_movie_returns_animation(sample_data: xr.DataArray, mock_animation_encoding) -> None:
    """Test animation returns correct type when out=...
    
    Runtime: ~0.1s (instead of 12.85s with actual video encoding)
    """
    # Test through plot_movie_and_evolution (which as_movie calls)
    # We just verify the function returns the expected type
    result = plot_movie_and_evolution(sample_data, out=...)
    assert isinstance(result, FuncAnimation)


def test_as_movie_returns_html(sample_data: xr.DataArray, mock_animation_encoding) -> None:
    """Test animation returns HTML when out=None with mocked encoding.
    
    Runtime: ~0.1s (instead of 12.85s with actual video encoding)
    """
    result = plot_movie_and_evolution(sample_data, out=None)
    assert isinstance(result, HTML)


def test_replace_after_col():
    array = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]], dtype=np.float64)
    col_num = 2
    expected_output = np.array([[1, 2, np.nan], [4, 5, np.nan], [7, 8, np.nan]], dtype=np.float64)
    output = _replace_after_col(array, col_num)
    np.testing.assert_array_equal(output, expected_output)


def test_replace_after_col_no_replacement():
    array = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]], dtype=np.float64)
    col_num = 3
    expected_output = array
    output = _replace_after_col(array, col_num)
    np.testing.assert_array_equal(output, expected_output)


def test_replace_after_col_all_replacement():
    array = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]], dtype=np.float64)
    col_num = 0
    expected_output = np.full(array.shape, np.nan)
    output = _replace_after_col(array, col_num)
    np.testing.assert_array_equal(output, expected_output)


def test_replace_after_row() -> None:
    # Test case 1: Normal case
    array = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]], dtype=np.float64)
    expected = np.array([[1, 2, 3], [4, 5, 6], [np.nan, np.nan, np.nan]], dtype=np.float64)
    result = _replace_after_row(array, 2)
    np.testing.assert_array_equal(result, expected)

    # Test case 2: Edge case where row_num is 0
    array = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]], dtype=np.float64)
    expected = np.array(
        [[np.nan, np.nan, np.nan], [np.nan, np.nan, np.nan], [np.nan, np.nan, np.nan]],
        dtype=np.float64,
    )
    result = _replace_after_row(array, 0)
    np.testing.assert_array_equal(result, expected)

    # Test case 3: Edge case where row_num is the last row
    array = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]], dtype=np.float64)
    expected = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]], dtype=np.float64)
    result = _replace_after_row(array, 3)
    np.testing.assert_array_equal(result, expected)

    # Test case 4: Single row array
    array = np.array([[1, 2, 3]], dtype=np.float64)
    expected = np.array([[1, 2, 3]], dtype=np.float64)
    result = _replace_after_row(array, 1)
    np.testing.assert_array_equal(result, expected)

    # Test case 5: Single column array
    array = np.array([[1], [2], [3]], dtype=np.float64)
    expected = np.array([[1], [2], [np.nan]], dtype=np.float64)
    result = _replace_after_row(array, 2)
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("figsize", [(9.0, 5.0), (12, 8), (6, 4)])
def test_plot_movie_and_evolution_accepts_figsize(
    sample_data: xr.DataArray,
    figsize: tuple,
    mock_animation_encoding,
) -> None:
    """Test that plot_movie_and_evolution accepts different figsize values.
    
    Runtime: ~0.3s total for all 3 cases (instead of 36s with actual encoding)
    """
    result = plot_movie_and_evolution(sample_data, figsize=figsize, out=...)
    assert isinstance(result, FuncAnimation)


@pytest.mark.parametrize(
    "evolution_at",
    [
        ("phi", 0.0),
        ("phi", (0.0, 0.05)),
        ("eV", 0.0),
    ],
)
def test_plot_movie_and_evolution_accepts_evolution_at(
    sample_data: xr.DataArray,
    evolution_at: tuple,
    mock_animation_encoding,
) -> None:
    """Test that plot_movie_and_evolution accepts different evolution_at values.
    
    Runtime: ~0.3s total for all 3 cases (instead of 33s with actual encoding)
    """
    result = plot_movie_and_evolution(sample_data, evolution_at=evolution_at, out=...)
    assert isinstance(result, FuncAnimation)


def test_plot_movie_and_evolution_returns_html(
    sample_data: xr.DataArray,
    mock_animation_encoding,
) -> None:
    """Test that plot_movie_and_evolution returns HTML when out=None.
    
    Runtime: ~0.1s (instead of 11.52s with actual video encoding)
    """
    result = plot_movie_and_evolution(sample_data, out=None)
    assert isinstance(result, HTML)


def test_plot_movie_and_evolution_returns_funcanimation(
    sample_data: xr.DataArray,
    mock_animation_encoding,
) -> None:
    """Test that plot_movie_and_evolution returns FuncAnimation when out=...
    
    Runtime: ~0.1s (instead of 11.26s with actual video encoding)
    """
    result = plot_movie_and_evolution(sample_data, out=...)
    assert isinstance(result, FuncAnimation)


def test_plot_movie_and_evolution_returns_snapshot_figure(
    sample_data: xr.DataArray,
) -> None:
    """Test that plot_movie_and_evolution returns Figure for snapshot output.
    
    Runtime: ~0.2s (renders one frame, no video encoding)
    """
    result = plot_movie_and_evolution(sample_data, out=0.1)
    assert isinstance(result, Figure)


@pytest.fixture
def another_sample_data():
    """Fixture to create sample ARPES data."""
    time = np.linspace(0, 10, 5)  # 5 time points
    x = np.linspace(-5, 5, 50)  # 50 x points
    y = np.linspace(-5, 5, 50)  # 50 y points
    data = np.random.random((50, 50, 5))  # Random 3D data
    return xr.DataArray(
        data,
        dims=["eV", "phi", "delay"],
        coords={"eV": y, "phi": x, "delay": time},
        attrs={"subtracted": False},
    )


def test_plot_movie_and_evolution_html(
    another_sample_data: xr.DataArray,
    mock_animation_encoding,
) -> None:
    """Test that the function returns an HTML object.
    
    Runtime: ~0.1s (instead of 11+ seconds with actual video encoding)
    """
    result = plot_movie_and_evolution(data=another_sample_data, out=None)
    assert isinstance(result, HTML)


def test_plot_movie_and_evolution_funcanimation(
    another_sample_data: xr.DataArray,
    mock_animation_encoding,
) -> None:
    """Test that the function returns a FuncAnimation object.
    
    Runtime: ~0.1s (instead of 11+ seconds with actual video encoding)
    """
    result = plot_movie_and_evolution(data=another_sample_data, out=...)
    assert isinstance(result, FuncAnimation)


def test_plot_movie_and_evolution_figure(another_sample_data: xr.DataArray) -> None:
    """Test that the function returns a Figure object.
    
    Runtime: ~0.2s (renders one frame)
    """
    result = plot_movie_and_evolution(data=another_sample_data, out=0.0)
    assert isinstance(result, Figure)


def test_plot_movie_and_evolution_save(
    tmp_path: Path,
    another_sample_data: xr.DataArray,
    mock_animation_encoding,
) -> None:
    """Test that the function saves animation to file (with mocked encoding).
    
    Runtime: ~0.1s (instead of 11+ seconds with actual video encoding)
    """
    output_path = tmp_path / "test_animation.mp4"
    result = plot_movie_and_evolution(data=another_sample_data, out=output_path)
    assert isinstance(result, Path)


def test_plot_movie_and_evolution_missing_attrs(
    another_sample_data: xr.DataArray,
    mock_animation_encoding,
) -> None:
    """Test that the function handles missing attributes gracefully.
    
    Runtime: ~0.1s
    """
    del another_sample_data.attrs["subtracted"]
    result = plot_movie_and_evolution(data=another_sample_data, out=None)
    assert isinstance(result, HTML)


def test_plot_movie_and_evolution_empty_data():
    """Test that the function raises an error for empty data."""
    empty_data = xr.DataArray(
        np.empty((0, 0, 0)),
        dims=["eV", "phi", "delay"],
        coords={"eV": [], "phi": [], "delay": []},
    )
    with pytest.raises(KeyError, match="\"not all values found in index 'phi'\""):
        plot_movie_and_evolution(data=empty_data, out=...)


def test_plot_movie_and_evolution_custom_fig_ax(
    another_sample_data: xr.DataArray,
    mock_animation_encoding,
) -> None:
    """Test that the function works with custom figure and axes.
    
    Runtime: ~0.1s
    """
    fig, ax = plt.subplots(nrows=1, ncols=2, figsize=(10, 5))
    result = plot_movie_and_evolution(data=another_sample_data, fig_ax=(fig, ax), out=None)
    assert isinstance(result, HTML)


def test_plot_movie_and_evolution_with_labels(
    another_sample_data: xr.DataArray,
    mock_animation_encoding,
) -> None:
    """Test that the function correctly applies custom labels.
    
    Runtime: ~0.1s
    """
    labels = ("X-axis Label", "Time-axis Label", "Y-axis Label")
    result = plot_movie_and_evolution(
        data=another_sample_data,
        labels=labels,
        out=None,
    )
    assert isinstance(result, HTML)


def test_plot_movie_and_evolution_is_subtracted_true(
    another_sample_data: xr.DataArray,
    mock_animation_encoding,
) -> None:
    """Test when data.S.is_subtracted is True.
    
    Runtime: ~0.1s
    """
    another_sample_data.attrs["subtracted"] = True
    result = plot_movie_and_evolution(data=another_sample_data, out=None)
    assert isinstance(result, HTML)

