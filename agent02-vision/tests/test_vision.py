import json
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

import av
import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from vision.annotation import delete_run, process
from vision.annotation.impact import impact_from_audio
from vision.body_shape import peak_preserving_filter
from vision.camera_calibration import Camera, board_points, calibrate_images, fit_camera
from vision.common import Clock, OPENSIM_FROM_WORLD, VisionError, read_json, write_json
from vision.equipment_tracking import markers_from_video
from vision.examples import _camera, make_demo
from vision.pose_2d import Observation, nearest_index, openpose_frame, video_frames
from vision.pose_2d.rtm import TrackAssociator
from vision.pose_3d import read_trc, triangulate, write_trc
from vision.visual_inertial_fusion import fit_mount, fuse


class CameraTests(unittest.TestCase):
    def test_clock_integer_epoch_and_drift(self):
        epoch = 1_900_000_000_000_000_001
        clock = Clock.fit((0, epoch), (1_000_000_000, epoch+1_000_050_000))
        self.assertEqual(clock.drift_ppm, 50)
        self.assertEqual(clock.map(20_000), epoch+20_001)
        self.assertIsNone(nearest_index([0, 20], 10, 9))

    def test_calibration_fit(self):
        obj = board_points(8, 6, .035)
        true = Camera("cam", "rev", (1280, 720), [[940, 0, 640], [0, 938, 360], [0, 0, 1]],
                      [0, 0, 0, 0, 0], np.eye(3), [0, 0, 1.])
        pixel = []
        for i in range(10):
            cam = Camera("cam", "rev", true.image_size, true.K, true.distortion,
                         Rotation.from_euler("xyz", [.08*i, .34-.058*i, .11*i]).as_matrix(),
                        [-.13+.017*i, -.08-.008*i, .70+.04*i])
            pixel.append(cam.project(obj))
        solved, report = fit_camera("cam", "rev", true.image_size, obj, pixel, obj, true.project(obj))
        self.assertLess(report["intrinsic_rms_px"], .001)
        self.assertLess(report["world_rms_px"], .001)
        np.testing.assert_allclose(solved.t, true.t, atol=1e-4)

    def test_checkerboard_image_cli_backend(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            columns, rows = 8, 6
            grid = np.full(((rows+3)*60, (columns+3)*60), 255, np.uint8)
            for row in range(rows+1):
                for column in range(columns+1):
                    if (row+column)%2 == 0:
                        y,x = (row+1)*60, (column+1)*60
                        grid[y:y+60,x:x+60] = 0
            true_K = np.array([[940., 0., 640.], [0., 938., 360.], [0., 0., 1.]])
            edge = np.array([[-.035,-.035,0.], [columns*.035,-.035,0.],
                           [columns*.035,rows*.035,0.], [-.035,rows*.035,0.]])
            source = np.float32([[60,60],[(columns+2)*60,60],[(columns+2)*60,(rows+2)*60],[60,(rows+2)*60]])
            names = []
            for i in range(10):
                cam = Camera("cam", "rev", (1280, 720), true_K, [0]*5,
                             Rotation.from_euler("xyz", [.07*i,.33-.058*i,.09*i]).as_matrix(),
                             [-.13+.017*i,-.08-.008*i,.79+.024*i])
                transform = cv2.getPerspectiveTransform(source, np.float32(cam.project(edge)))
                image = cv2.warpPerspective(grid, transform, (1280,720), borderValue=255)
                name = f"board{i}.png"
                self.assertTrue(cv2.imwrite(str(root/name), image))
                names.append(name)
            obj = board_points(columns, rows, .035)
            true = Camera("cam", "rev", (1280, 720), true_K, [0]*5, np.eye(3), [0,0,1.])
            data = calibrate_images({"inner_corners": [columns,rows], "square_m": .035, "images": names,
                 "camera_id": "cam", "calibration_id": "rev", "world_points_m": obj.tolist(),
                 "world_pixels": true.project(obj).tolist()}, root)
            self.assertLess(data["quality"]["intrinsic_rms_px"], .7)

    def test_distortion_outlier_and_weak_baseline(self):
        cameras = [_camera(str(i), center) for i, center in enumerate([(4, -3, 2), (4, 3, 2), (-3, 3, 3)])]
        point = np.array([.31, .29, 1.2])
        observations = [(cam, Observation(0, "p", "Wrist", tuple(cam.project(point)[0]), 1.))
                        for cam in cameras]
        cam, _ = observations[-1]
        observations[-1] = cam, Observation(0, "p", "Wrist", (20., 20.), .6)
        result = triangulate(observations, max_error_px=.5)
        np.testing.assert_allclose(result.xyz, point, atol=1e-7)
        self.assertEqual(result.excluded, ("2",))
        self.assertIsNone(triangulate([observations[0], observations[0]]))


class IOTests(unittest.TestCase):
    def test_original_irregular_pts_and_marker(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "marker.mp4"
            dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
            marker = cv2.aruco.generateImageMarker(dictionary, 7, 64)
            ticks = [0, 20, 60, 80]
            with av.open(str(path), "w") as video:
                stream = video.add_stream("libx264", rate=50)
                stream.width, stream.height, stream.pix_fmt = 160, 120, "yuv420p"
                stream.codec_context.time_base = Fraction(1, 1000)
                for timestamp in ticks:
                    image = np.full((120, 160, 3), 255, dtype=np.uint8)
                    image[20:84,40:104] = marker[...,None]
                    frame = av.VideoFrame.from_ndarray(image, format="bgr24")
                    frame.pts, frame.time_base = timestamp, Fraction(1, 1000)
                    video.mux(stream.encode(frame))
                video.mux(stream.encode())
            clock = Clock(session_anchor_ns=3_000_000)
            rows = [info for info, _ in video_frames(path, clock)]
            self.assertEqual([r["raw_ns"] for r in rows], [i*1_000_000 for i in ticks])
            found = list(markers_from_video(path, clock, "bat", {"7":"tip"}))
            self.assertEqual(len(found), 4)
            self.assertEqual(found[-1]["keypoint"], "tip")
            np.testing.assert_allclose(found[-1]["xy"], [71.5,51.5], atol=.5)

    def test_opensim_convention_roundtrip_with_missing(self):
        time = [1_900_000_000_000_000_001, 1_900_000_000_010_000_001]
        data = np.array([[[.1, .2, .3], [np.nan]*3], [[.4, .5, .6], [.1, .1, .2]]])
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "test.trc"
            write_trc(out, time, ["Hip", "Neck"], data, 100.)
            t, names, result = read_trc(out, OPENSIM_FROM_WORLD.T, Clock(session_anchor_ns=time[0]))
            self.assertEqual(names, ["Hip", "Neck"])
            self.assertEqual(t, time)
            np.testing.assert_allclose(result, data, equal_nan=True)

    def test_pose_confidences_and_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "pose.json"
            write_json(path, {"people":[{"pose_keypoints_2d":[20,30,.7,10,10,0]},
                                       {"pose_keypoints_2d":[40,50,.8,60,70,.9]}]})
            result = list(openpose_frame(path, 90, ("Hip","Neck"), {"0":"one","1":"two"}))
            self.assertEqual([(r.track_id,r.keypoint,r.confidence) for r in result],
                             [("one","Hip",.7),("two","Hip",.8),("two","Neck",.9)])
        tracking = TrackAssociator()
        first = np.array([[x, 40, .9] for x in [5,11,15]])
        second = first + [80,0,0]
        self.assertEqual(tracking.update(0,[first,second]),[0,1])
        self.assertEqual(tracking.update(30_000_000,[second+[2,0,0],first]),[1,0])
        self.assertEqual(tracking.update(400_000_000,[first]),[2])


class SignalTests(unittest.TestCase):
    def test_mount_survey(self):
        points = np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1]])
        matrix = Rotation.from_euler("z", .7).as_matrix()
        offset = np.array([-.2, .1,.07])
        mount,error = fit_mount("rev",points @ matrix.T + offset,points)
        np.testing.assert_allclose(mount.equipment_from_sensor, matrix, atol=1e-10)
        np.testing.assert_allclose(mount.sensor_in_equipment_m, offset, atol=1e-10)
        self.assertLess(error, 1e-10)
        with self.assertRaises(VisionError):
            fit_mount("bad",points[0:3]*0,points[0:3]*0)

    def test_fusion_staggered_asynchronous_channels(self):
        from vision.visual_inertial_fusion import Mount
        samples = []
        for keys, values, start in [("g", [0,0,0], 0), ("a", [2,0,9.80665], 2_000_000)]:
            for t in range(start, 305_000_000, 5_000_000):
                samples.append({"modality":"imu", "device_id":"tag", "session_id":"s", "athlete_id":"a",
                                "frame_id":"sensor", "equipment_id":"bat", "timestamp_ns":t,
                                "values":dict(zip((keys+x for x in "xyz"),values))})
        axis = np.array([1.,0.,0.])
        visual = [(t, axis*(t/1e9)**2,axis,np.eye(3)) for t in range(0,301_000_000,30_000_000)]
        result = fuse(visual,samples,Mount("v",np.eye(3),[0,0,0]),
                      {"device_id":"tag","session_id":"s","athlete_id":"a","frame_id":"sensor","equipment_id":"bat"},.8)
        expected = np.array([(t/1e9)**2 for t in result["timestamp_ns"]])
        np.testing.assert_allclose(result["sensor_m"][:,0],expected,atol=.003)
        np.testing.assert_allclose(result["tip_velocity_m_s"][1:-1,0],np.sqrt(expected[1:-1])*2,atol=.02)

    def test_peak_filter_preserves_abrupt_speed_and_gap(self):
        values = np.zeros((17,1,3))
        values[5,0,0] = 1
        values[9,0] = np.nan
        result = peak_preserving_filter([i*10_000_000 for i in range(17)],values)
        self.assertEqual(result[5,0,0],1)
        self.assertTrue(np.isnan(result[9]).all())

    def test_audio_gated_transient_rejects_ambiguous_peaks(self):
        samples = [{"timestamp_ns": i*1_000_000, "amplitude": .03 + (i%5)*.002} for i in range(301)]
        phase = {"peak_tip_speed_ns":150_000_000}
        samples[153]["amplitude"] = .8
        samples[225]["amplitude"] = 1.
        cue = impact_from_audio(samples,phase,{})
        self.assertEqual(cue["timestamp_ns"],153_000_000)
        samples[165]["amplitude"] = .75
        self.assertIsNone(impact_from_audio(samples,phase,{}))


class IntegrationTests(unittest.TestCase):
    def test_full_demo_and_delete(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = make_demo(root/"inputs")
            target = process(manifest,root/"results")
            event = target/"swing-001"
            quality = read_json(event/"quality.json")
            self.assertEqual(quality["landmark_coverage"],1)
            self.assertEqual(quality["equipment_3d"]["tip"]["excluded_camera_counts"],{"cam3":6})
            self.assertLess(quality["fusion"]["visual_position_residual_rms_m"],.003)
            self.assertEqual(quality["fusion"]["attitude_anchor_count"],36)
            animation = read_json(event/"animation.json")
            self.assertEqual(len(animation["timestamp_ns"]),36)
            self.assertGreater(len(animation["equipment_fused"]),len(animation["equipment_vision"]))
            self.assertEqual(read_json(event/"label.json")["provenance"]["kind"],"simulated")
            self.assertTrue((event/"skeleton.trc").is_file())
            self.assertTrue((event/"replay.html").is_file())
            with self.assertRaises(VisionError):
                process(manifest,root/"results")
            delete_run(root/"results","sim-swing")
            self.assertFalse(target.exists())
            self.assertTrue(manifest.exists())

    def test_two_endpoints_keep_axis_without_inventing_roll(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = process(make_demo(root/"inputs",roll=False), root/"results")/"swing-001"
            quality = read_json(output/"quality.json")
            self.assertIn("noncollinear",quality["fusion_failure"])
            animation = read_json(output/"animation.json")
            self.assertTrue(all(row["wxyz"] is None for row in animation["equipment_vision"]))
            self.assertEqual(animation["equipment_fused"],[])
            self.assertIsNotNone(read_json(output/"label.json")["phase"])

    def test_unsigned_and_transactional_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = make_demo(root/"inputs")
            config = read_json(manifest)
            config["access"]["status"] = "pending"
            write_json(manifest,config)
            with self.assertRaises(VisionError):
                process(manifest,root/"results")
            self.assertFalse((root/"results").exists())
            config["access"]["status"] = "approved"
            config["events"].append({"event_id":"empty","track_id":"subject-1","start_ns":0,"end_ns":1})
            write_json(manifest,config)
            with self.assertRaises(VisionError):
                process(manifest,root/"results")
            self.assertEqual(list((root/"results").iterdir()),[])


if __name__ == "__main__":
    unittest.main()
