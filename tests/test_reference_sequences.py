"""Run with python -m unittest discover -s tests -b from the node directory."""

import copy
import importlib
import logging
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import torch


def load_nodes():
    # Load the real pose utilities without importing ComfyUI and the detectors.
    root = Path(__file__).resolve().parents[1]
    with patch.dict(sys.modules):
        for name in ("pc", "pc.utils", "pc.proportion_changer"):
            package = types.ModuleType(name)
            package.__path__ = [str(root.joinpath(*name.split(".")[1:]))]
            sys.modules[name] = package
        utils = importlib.import_module("pc.utils.pose_processing")
        utils.log = logging.getLogger(__name__)
        sys.modules["pc.utils"] = utils
        from pc.proportion_changer.converter_nodes import PoseDataToPoseKeypoint
        from pc.proportion_changer.ultimate_detector_node import ProportionChangerReference
        return PoseDataToPoseKeypoint(), ProportionChangerReference()


converter, reference = load_nodes()


def sequence(*positions, width=320):
    # A missing detection is represented by a frame with no people.
    joints = [(0, -28), (0, 0), (-22, 0), (-39, 24), (-38, 58),
              (22, 0), (39, 24), (38, 58), (-14, 62), (-12, 124),
              (-13, 182), (14, 62), (12, 124), (13, 182), (-6, -33),
              (6, -33), (-9, -31), (9, -31), (-14, 185), (15, 185)]
    metas = [{} if x is None else {"kps_body": [[x + dx, 90 + dy] for dx, dy in joints]}
             for x in positions]
    return converter.convert({"pose_metas": metas}, width, 320)[0]


class ReferenceSequenceTests(unittest.TestCase):
    def assert_passthrough(self, frames, **kwargs):
        original = copy.deepcopy(frames)
        result, = reference.process(frames, **kwargs)
        self.assertEqual(result, original)
        self.assertIsNot(result[0]["people"], frames[0]["people"])
        self.assertEqual(frames, original)

    def test_no_target_in_any_frame(self):
        for style in (None, sequence(160)):
            with self.subTest(style_provided=style is not None):
                self.assert_passthrough(sequence(None, None, None), reference_pose_keypoint=style)

    def test_mask_misses_every_person(self):
        mask = torch.zeros(3, 32, 32)
        mask[:, :, 20:] = 1
        self.assert_passthrough(sequence(70, 80, 90), mask=mask, reference_pose_keypoint=sequence(160))

    def test_mask_tracks_one_person_across_a_gap_and_a_detection_order_change(self):
        frames = sequence(80, 82, 84)
        for i, other in enumerate(sequence(230, 228, 226)):
            frames[i]["people"].insert(0 if i == 2 else 1, other["people"][0])
        original = copy.deepcopy(frames)
        mask = torch.zeros(3, 32, 32)
        mask[::2, :, :16] = 1
        style = sequence(160)
        body = style[0]["people"][0]["pose_keypoints_2d"]
        body[6] -= 10
        body[15] += 10

        result, = reference.process(frames, reference_pose_keypoint=style, mask=mask)
        self.assertEqual(frames, original)
        self.assertEqual(result[1], original[1])
        for i, target in [(0, 0), (2, 1)]:
            self.assertEqual(result[i]["people"][1 - target], original[i]["people"][1 - target])
            changed = result[i]["people"][target]["pose_keypoints_2d"]
            self.assertGreater(changed[15] - changed[6], 44)

    def test_reference_without_detections(self):
        for style in ([], sequence(None, None)):
            for resize in (False, True):
                with self.subTest(frames=len(style), resize=resize):
                    self.assert_passthrough(sequence(70, 80), reference_pose_keypoint=style,
                                            auto_resize_reference=resize)

    def test_first_detected_reference_and_target_order(self):
        frames = sequence(None, 75, None, 95)
        original = copy.deepcopy(frames)
        style = sequence(None, 220, 155, width=400)
        for resize in (False, True):
            with self.subTest(resize=resize):
                result, = reference.process(frames, resize, style)
                expected, = reference.process(frames, resize, style[1:2])
                self.assertEqual(result, expected)
                self.assertEqual(frames, original)
                self.assertEqual(len(result), 4)
                self.assertEqual(result[::2], original[::2])
                self.assertNotEqual(result[1], original[1])
                necks = [frame["people"][0]["pose_keypoints_2d"][3] for frame in result[1::2]]
                self.assertGreater(necks[1], necks[0])
