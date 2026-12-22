"""Run from the project root with python -m unittest bonus.test_refine."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import refine as r
from .extract import select


class BonusTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.raw = np.full((80, 96, 3), 48, np.uint8)
        self.mask = np.zeros((80, 96), np.uint8)
        self.mask[20:60, 24:72] = 255
        self.depth = np.full(self.mask.shape, 10, np.float32)
        self.poses = np.stack([np.eye(4), np.eye(4)])
        self.K = np.array([[80.0, 0.0, 48.0], [0.0, 80.0, 40.0], [0.0, 0.0, 1.0]])
        self.mat = np.eye(2, 3)
        self.texture = np.full((512, 512, 3), 200, np.uint8)
        self.meta = dict(
            poses=self.poses.tolist(),
            pixels=[1920, 1920],
            K=self.K.tolist(),
            object_id=1,
            asset="example",
            dt=0.25,
        )
        (self.folder / "track.json").write_text(json.dumps(self.meta))
        for i in range(2):
            r.save_png(self.folder / f"{i:04d}.png", self.raw)
            self.save_mask(i, self.mask)

    def save_mask(self, i, mask):
        np.savez(self.folder / f"{i:04d}.npz", mask=mask, depth=self.depth)

    def test_placement_id(self):
        self.assertEqual(select([{"id": 5}, {"id": 1}], 1), 1)
        for ids in [[2], [1, 1]]:
            with self.assertRaises(ValueError):
                select([{"id": x} for x in ids], 1)

    def test_clipped_view(self):
        self.save_mask(0, np.roll(self.mask, -24, axis=1))
        self.assertEqual(r.anchor(self.folder, self.meta)[0], 1)
        for index in [0, -1, 2]:
            with self.assertRaises(ValueError):
                r.anchor(self.folder, self.meta, index)
        self.save_mask(1, np.zeros_like(self.mask))
        with self.assertRaises(ValueError):
            r.anchor(self.folder, self.meta)

    def transfer(self, ref):
        return r.transfer(
            (self.raw, self.mask, self.depth),
            ref,
            self.poses,
            self.K,
            1,
            0,
            self.mat,
            self.texture,
        )

    def test_occlusion_and_background(self):
        refmask = self.mask.copy()
        refmask[:, :45] = 0
        out, n = self.transfer((self.raw, refmask, self.depth))
        self.assertGreater(n, 500)
        self.assertTrue(np.array_equal(out[refmask == 0], self.raw[refmask == 0]))
        self.assertGreater(int(out[45, 55, 0]), 100)
        for z in [self.depth + 3, np.full_like(self.depth, np.nan)]:
            out, n = self.transfer((self.raw, self.mask, z))
            self.assertEqual(n, 0)
            self.assertTrue(np.array_equal(out, self.raw))

    def test_motion(self):
        self.poses[1, 0, 3] = 1.0
        uv, z = r.project(
            np.array([58]), np.array([40]), np.array([10]), self.K, *self.poses[::-1]
        )
        np.testing.assert_allclose(uv, [[50.0, 40.0]])
        np.testing.assert_allclose(z, [10.0])

    def test_video_and_candidate_binding(self):
        folder = self.folder
        args = SimpleNamespace(
            track=folder, options=folder, choice=1, out=folder / "result"
        )
        options = dict(
            frame=0,
            fingerprint=r.fingerprint(folder, 0),
            matrix=self.mat.tolist(),
            description="test",
            candidates=[{}],
        )
        (folder / "options.json").write_text(json.dumps(options))
        r.save_png(folder / "texture-1.png", self.texture)
        args.choice = 0
        with self.assertRaises(ValueError):
            r.render(args)
        args.choice = 1
        r.render(args)
        result = json.loads((args.out / "summary.json").read_text())
        self.assertEqual(result["frames"], 2)
        self.assertEqual(result["dt"], 0.25)
        self.assertTrue(all(result["pixels_above_quarter_blend"]))
        with self.assertRaises(FileExistsError):
            r.render(args)
        self.save_mask(0, np.zeros_like(self.mask))
        with self.assertRaisesRegex(ValueError, "another track"):
            r.render(args)


if __name__ == "__main__":
    unittest.main()
