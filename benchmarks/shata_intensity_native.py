"""Run the same synthetic controls in a native CellProfiler environment."""

import numpy as np
from cellprofiler_core.preferences import set_headless


def probe(pixels, labels):
    from cellprofiler.modules.measureobjectintensity import MeasureObjectIntensity
    from cellprofiler_core.image import Image, ImageSetList
    from cellprofiler_core.measurement import Measurements
    from cellprofiler_core.object import Objects, ObjectSet
    from cellprofiler_core.pipeline import Pipeline
    from cellprofiler_core.workspace import Workspace

    module = MeasureObjectIntensity()
    module.images_list.value = "P"
    module.objects_list.value = "O"
    sets = ImageSetList()
    images = sets.get_image_set(0)
    images.add("P", Image(pixels, dimensions=pixels.ndim, convert=False))
    objects = Objects()
    objects.segmented = labels
    object_set = ObjectSet()
    object_set.add_objects(objects, "O")
    measurements = Measurements()
    try:
        module.run(
            Workspace(Pipeline(), module, images, object_set, measurements, sets)
        )
        return {
            name: measurements.get_current_measurement("O", name)
            for name in measurements.get_feature_names("O")
        }
    finally:
        measurements.close()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", choices=("4.2.8", "f4f7a371"))
    reference = parser.parse_args().reference
    set_headless()
    controls = {}
    for shape in [(3, 3), (3, 3, 3)]:
        labels = np.ones(shape, np.int32)
        pixels = np.zeros(shape, np.float32)
        controls["zero", shape] = pixels.copy(), labels
        pixels.flat[2], pixels.flat[-3] = 1, -1
        controls["cancel", shape] = pixels, labels
    controls["odd MAD"] = (
        np.array([[0, 1, 2, 3, 5], [0] * 5], np.float32),
        np.array([[1] * 5, [0] * 5], np.int32),
    )
    controls["ties"] = (
        np.random.default_rng(14).integers(1, 5, (4, 8)).astype(np.float32),
        np.tile(np.array([1, 2], np.int32), (4, 4)),
    )
    for case, arrays in controls.items():
        result = probe(*arrays)
        if case == "odd MAD":
            np.testing.assert_equal(
                result["Intensity_MADIntensity_P"],
                [2.0 if reference == "4.2.8" else 1.5],
            )
        elif case == "ties":
            expected = [[0, 1], [2, 0]] if reference == "4.2.8" else [[6, 7], [3, 0]]
            np.testing.assert_equal(
                [result[f"Location_MaxIntensity_{axis}_P"] for axis in "XY"], expected
            )
        else:
            expected = [np.nan] * 4
            if case[0] == "cancel":
                expected = [np.inf, -np.inf] + (
                    [np.nan, np.nan] if len(case[1]) == 2 else [-np.inf, np.inf]
                )
            actual = [
                result[f"Location_CenterMassIntensity_{axis}_P"][0] for axis in "XYZ"
            ]
            np.testing.assert_equal(
                actual + [result["Intensity_MassDisplacement_P"][0]], expected
            )
        print(
            case,
            {
                key: value.tolist()
                for key, value in result.items()
                if "Location_" in key
                or "Displacement" in key
                or "MAD" in key
                or "MedianIntensity" in key
            },
        )
