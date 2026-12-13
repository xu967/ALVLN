"""扫描核验和区域配对的人工小例，不需要数据盘或权重。"""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from proto import landmarks as scan, region_eval as region
from proto.route_split import DEV_END, TRAIN_SCENES


def corners():
    return np.array([[x, y, z] for z in (2, 3) for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))], float)


def points(array):
    return [dict(zip("xyz", p)) for p in array]


class ScanTests(unittest.TestCase):
    def test_world_to_nav_uses_inverse_once(self):
        m = np.array([[0, -1, 0, 2], [1, 0, 0, 3], [0, 0, 1, 4], [0, 0, 0, 1]])
        nav = scan.nav_points(points([[0, 4, 7]]), m)
        np.testing.assert_allclose(nav, [[1, 2, 3]])
        self.assertRaises(ValueError, scan.nav_points, points([[0, 4, np.inf]]), m)

    def test_room_ring_is_not_cut_across_low_vertices(self):
        ring = points([[x, y, z] for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))
                       for z in (0, .001 if x == y == 1 else 3)])
        labels = [dict(room_box={"1": ring, "2": ring})]
        rooms = scan.rooms_at_height(labels, np.eye(4), 1.2, "sage3d_841150")
        self.assertEqual(scan.room_at((.7, .7), rooms), "2")
        rooms = scan.rooms_at_height(labels, np.eye(4), 1.2, "sage3d_841012")
        self.assertIsNone(scan.room_at((0., 0.), rooms))
        self.assertIsNone(scan.room_at((10., 0.), rooms))

    def test_depth_checks_occlusion_and_invalid_center(self):
        k = np.array([[100, 0, 60], [0, 100, 60], [0, 0, 1]])
        rect = np.array([[10, 10], [110, 110]])
        depth = np.full((120, 120), 2.5)
        self.assertEqual(scan.depth_support(corners(), rect, depth, k), {"agree": 25, "rays": 25})
        depth[60, 60] = np.nan
        self.assertIsNone(scan.depth_support(corners(), rect, depth, k))
        self.assertIsNone(scan.depth_support(corners(), rect, np.ones_like(depth), k))

    def test_projection_records_unsupported_frame_and_excludes_behind(self):
        k = np.array([[100, 0, 60], [0, 100, 60], [0, 0, 1]])
        box = corners()[:, [2, 0, 1]]
        item = dict(observations=[])
        for i, yaw in enumerate([180, 0, 0]):
            depth = np.full((120, 120), 2.5 if i == 2 else 1.)
            scan.observe(box[None], [item], [0, 0, 0, yaw], depth, k, i)
        first, second = item["observations"]
        self.assertEqual((first["frame"], second["frame"]), (1, 2))
        self.assertIsNone(first["support"])
        self.assertEqual(second["support"]["agree"], 25)

    def test_stops_reject_different_or_uncertain_room(self):
        cells = [dict(xy=xy, room=room) for xy, room in [([1.6, 0], "a"), ([-1.6, 0], "b"), ([0, 3], "a")]]
        args = [cells, np.array([c["xy"] for c in cells])]
        hull = scan.footprint(corners())
        stops = scan.stop_candidates(hull, [0, 0, 2], "a", *args)
        self.assertEqual([s["xy"] for s in stops], [[1.6, 0]])
        self.assertEqual(scan.stop_candidates(hull, [0, 0, 2], None, *args), [])

    def test_duplicate_or_degenerate_box_is_rejected(self):
        row = dict(ins_id="55", label="TV", bounding_box=points(corners()))
        self.assertRaises(ValueError, scan.objects, [row, row], np.eye(4), {}, [])
        row["bounding_box"] = points(np.zeros((8, 3)))
        self.assertRaises(ValueError, scan.objects, [row], np.eye(4), {}, [])

    def test_neither_ordinal_nor_closest_box_decides_identity(self):
        sentence = dict(instruction_type="Relative_Relationship", start="sofa", end="chair_78", text="chair by desk")
        routes = [dict(name=str(i), waypoint=dict(x=0., y=0.), sage=dict(split="train", instructions=[sentence]))
                  for i in range(DEV_END)]
        routes.append(dict(name="sealed", sage=dict(split="train")))
        item = dict(kind="chair", outline=[[.4, 0], [.6, .2], [.6, -.2]])
        items = {"99": item, "27": item, "78": dict(item, kind="desk")}
        rows = scan.links(dict(name=TRAIN_SCENES[0], routes=routes), items)
        self.assertEqual(len(rows), DEV_END)
        self.assertEqual(set(rows[0]["possible"]), {"99", "27"})


class RegionTests(unittest.TestCase):
    def test_hard_points_require_different_id_and_disjoint_circles(self):
        task = dict(xy=[0., 0.], target="chair_1")
        rows = [task, dict(xy=[2., 0.], target="chair_2"), dict(xy=[3., 0.], target="chair_1"),
                dict(xy=[3., 0.], target="chair_2"), dict(xy=[4., 0.], target="chair_3")]
        self.assertEqual(region.hard_points(rows, task), [[4., 0.]])

    def test_different_yaws_are_not_distinct_camera_locations(self):
        frames = [dict(xy=[0, 0], yaw=angle) for angle in (0, 5, 180)]
        frames.append(dict(xy=[4, 0], yaw=180))
        self.assertEqual(region.select_views(frames, [2, 0]), [0, 3])
        self.assertEqual(region.select_views(frames, [0, 12]), [])

    def test_empty_decoder_placeholder_and_real_mismatch(self):
        empty = dict(text_labels=[""], boxes=np.zeros((0, 4)), scores=np.zeros(0))
        self.assertEqual(region.detections_for_view(empty), [])
        self.assertRaises(ValueError, region.detections_for_view, dict(empty, scores=np.ones(1)))

    def test_prelabel_drift_is_not_silently_skipped(self):
        row = dict(scene="s", route="a", text="a", noun="chair", anchor="desk", relation="near")
        other = dict(row, route="b", anchor="window")
        self.assertRaises(ValueError, region.queries, [row], [])
        self.assertRaises(ValueError, region.queries, [row, other], [other, row])
        self.assertEqual(region.queries([row, other], [row, other])[0]["wrong"], "window")

    def test_reference_direction_overlap_and_pixel_mask(self):
        a = dict(label="lamp", box=[.1, .1, .4, .4], score=.8)
        b = dict(label="desk", box=[.1, .5, .4, .8], score=.9)
        self.assertGreater(region.pair_score(a, b, "above"), 0.)
        self.assertEqual(region.pair_score(a, b, "below"), 0.)
        self.assertEqual(region.pair_score(a, a, "near"), 0.)
        image = np.zeros((10, 10, 3), np.uint8)
        masked = region.mask_refs(image, [a, b], "desk")
        self.assertEqual(int((masked > 0).sum()), 27)
        self.assertEqual(int(image.sum()), 0)

    def test_no_reference_no_vote_and_group_weighting(self):
        box = dict(label="chair", box=[0, 0, .2, .2], score=.7)
        self.assertEqual(region.score_view([box], dict(noun="chair", relation="near"), ""), (0., .7))
        missing = dict(views=[])
        region.aggregate(missing)
        win = dict(group="a", candidates=[dict(scores={"relation": 1.}), missing, missing])
        tie = dict(group="b", candidates=[missing, missing])
        self.assertEqual(region.group_auc([win, win, tie], "relation")["auc"], .75)
        self.assertIsNone(region.group_auc([], "relation")["auc"])


if __name__ == "__main__":
    unittest.main()
