"""Regression checks for supplied PS6 support code, independent of student TODOs.

Run with: python -m unittest test_support -v
"""
from contextlib import contextmanager, redirect_stdout
import io
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

import experiment
import ps6
from helper_classes import VJ_Classifier, WeakClassifier


@contextmanager
def temporary_working_directory():
    previous = os.getcwd()
    with tempfile.TemporaryDirectory() as directory:
        try:
            os.chdir(directory)
            yield Path(directory)
        finally:
            os.chdir(previous)


class SuppliedClassifiers(unittest.TestCase):
    def test_weak_classifier_selects_informative_feature(self):
        data = np.array([[0, 1], [0, 2], [0, 8], [0, 9]], dtype=float)
        labels = np.array([-1, -1, 1, 1])
        classifier = WeakClassifier(data, labels, np.full(4, 0.25))
        classifier.train()
        predictions = [classifier.predict(row) for row in data]
        np.testing.assert_array_equal(predictions, labels)

    def test_vj_training_compiles_and_separates_observations(self):
        data = np.arange(4, dtype=float)[:, None]
        labels = np.array([-1, -1, 1, 1])
        classifier = VJ_Classifier(data, labels, np.full(4, 0.25))
        classifier.train()
        np.testing.assert_array_equal(
            [classifier.predict(row) for row in data], labels
        )
        self.assertGreater(classifier.error, 0)
        self.assertLess(classifier.error, 1e-5)

    def test_vj_constant_scores_predict_weighted_majority(self):
        data = np.ones((4, 2))
        labels = np.array([-1, -1, -1, 1])
        classifier = VJ_Classifier(data, labels, np.full(4, 0.25))
        classifier.train()
        np.testing.assert_array_equal(
            [classifier.predict(row) for row in data], [-1, -1, -1, -1]
        )
        self.assertAlmostEqual(classifier.error, 0.25)

    def test_vj_can_choose_constant_prediction_for_varying_scores(self):
        data = np.arange(5, dtype=float)[:, None]
        labels = np.array([-1, 1, -1, 1, -1])
        weights = np.array([0.25, 0.05, 0.4, 0.05, 0.25])
        classifier = VJ_Classifier(data, labels, weights)
        classifier.train()
        predictions = np.array([classifier.predict(row) for row in data])
        # Every interior split has error >= 0.3; predicting -1 has error 0.1.
        self.assertAlmostEqual(np.sum(weights * (predictions != labels)), 0.1)
        self.assertAlmostEqual(classifier.error, 0.1)

    def test_vj_rejects_empty_training_data(self):
        for shape in [(0, 2), (2, 0)]:
            with self.subTest(shape=shape):
                classifier = VJ_Classifier(
                    np.empty(shape), np.ones(shape[0]), np.ones(shape[0])
                )
                with self.assertRaises(ValueError):
                    classifier.train()


class ExperimentSupport(unittest.TestCase):
    def test_face_recognition_uses_training_coordinate_system(self):
        # Both test observations are closest to training face 10. Centering
        # the test batch separately would incorrectly classify observation 8.
        training = np.array([[0.0], [10.0]])
        test = np.array([[8.0], [9.0]])
        output = io.StringIO()
        with patch.object(ps6, "load_images", return_value=(None, None)), \
             patch.object(ps6, "split_dataset", return_value=(
                 training, np.array([0, 1]), test, np.array([1, 1])
             )), \
             patch.object(ps6, "get_mean_face", side_effect=lambda x: x.mean(axis=0)), \
             patch.object(ps6, "pca", return_value=(np.ones((1, 1)), np.ones(1))), \
             redirect_stdout(output):
            experiment.part_1c()
        self.assertIn("100.00% accuracy", output.getvalue())

class HaarPreviewSupport(unittest.TestCase):
    def test_preview_creates_output_and_accepts_stem_or_png_name(self):
        pixels = np.arange(16, dtype=np.uint8).reshape(4, 4)
        for filename, expected in [("sample", "sample.png"),
                                   ("sample.png", "sample.png")]:
            with self.subTest(filename=filename), temporary_working_directory() as directory:
                feature = ps6.HaarFeature((2, 1), (0, 0), (4, 4))
                with patch.object(feature, "_create_two_horizontal_feature", return_value=pixels):
                    result = feature.preview((4, 4), filename=filename)
                np.testing.assert_array_equal(result, pixels)
                output = directory / "output"
                self.assertEqual([file.name for file in output.iterdir()], [expected])
                np.testing.assert_array_equal(
                    cv2.imread(str(output / expected), cv2.IMREAD_GRAYSCALE), pixels
                )

    def test_preview_reports_failed_image_write(self):
        with temporary_working_directory():
            feature = ps6.HaarFeature((2, 1), (0, 0), (4, 4))
            with patch.object(feature, "_create_two_horizontal_feature", return_value=np.zeros((4, 4), dtype=np.uint8)), \
                 patch.object(ps6.cv2, "imwrite", return_value=False):
                with self.assertRaises(OSError):
                    feature.preview(filename="sample")


if __name__ == "__main__":
    unittest.main()
