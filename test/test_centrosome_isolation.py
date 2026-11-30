import subprocess
import sys
from textwrap import dedent

import pytest

from cp_measure._detect import HAS_NUMBA


@pytest.mark.parametrize("accelerator", [None, "numba"])
def test_independent_measurements_run_without_centrosome(accelerator):
    if accelerator == "numba" and not HAS_NUMBA:
        pytest.skip("numba not installed")
    script = dedent("""
        import sys

        class BlockCentrosome:
            def find_spec(self, fullname, path=None, target=None):
                if fullname == "centrosome" or fullname.startswith("centrosome."):
                    raise ModuleNotFoundError(fullname, name=fullname)

        sys.meta_path.insert(0, BlockCentrosome())

        import numpy as np
        from cp_measure import bulk, set_accelerator
        from cp_measure.core.measurecolocalization import get_correlation_pearson
        from cp_measure.core.measureobjectintensity import get_intensity
        from cp_measure.featurizer import featurize, make_featurizer_config

        set_accelerator(None if sys.argv[1] == "numpy" else "numba")
        mask = np.zeros((16, 16), dtype=np.int32)
        mask[3:13, 3:13] = 1
        first = np.arange(mask.size, dtype=float).reshape(mask.shape) / (2 * mask.size)
        second = 2 * first

        np.testing.assert_allclose(
            get_intensity(mask, first)["Intensity_MeanIntensity"], [first[mask > 0].mean()]
        )
        np.testing.assert_allclose(
            get_correlation_pearson(first, second, mask)["Correlation_Slope"], [2]
        )
        core = bulk.get_core_measurements()
        assert np.isfinite(core["granularity"](mask, first)["Granularity_1"]).all()
        assert any(np.any(np.isfinite(values) & (values != 0))
                   for values in core["texture"](mask, first).values())
        np.testing.assert_allclose(
            bulk.get_correlation_measurements()["pearson"](first, second, mask)["Correlation_Pearson"], [1]
        )
        config = make_featurizer_config(
            ["a", "b"], radial_distribution=False, radial_zernikes=False,
            zernike=False, feret=False, correlation_costes=False,
        )
        data, columns, rows = featurize(
            np.stack([first, second])[None], mask[None, None], config
        )
        assert data.shape == (1, len(columns)) and rows == [(0, "object", 1)]
        np.testing.assert_allclose(data[0, columns.index("Correlation_Slope__a__b")], 2)
        assert not any(name == "centrosome" or name.startswith("centrosome.")
                       for name in sys.modules)
        try:
            core["zernike"](mask, None)
        except ImportError as error:
            assert "install centrosome" in str(error)
        else:
            raise AssertionError("Zernike unexpectedly succeeded without centrosome")
        """)
    result = subprocess.run(
        [sys.executable, "-c", script, accelerator or "numpy"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
