import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from biomechanics.anatomy import AthleteAnatomy, Parameter
from biomechanics.calibration import Authorization, PrivateArtifacts, calibrate_anatomy
from biomechanics.common import BiomechanicsError, OPENSIM, WORLD, motion_estimate, time_seconds
from biomechanics.constraints import (bone_length, dynamics_consistency, foot_contact, grip,
                                      joint_limit, penetration, rigid_body, temporal_acceleration)
from biomechanics.emg import EMGChannel, activation_proxy
from biomechanics.equipment import EquipmentModel
from biomechanics.examples.__main__ import demo_a, demo_b, demo_c, demo_d
from biomechanics.inverse_dynamics import (DynamicsSettings, Wrench, pressure_normal_force,
                                          read_storage, run_dynamics, write_external_loads)
from biomechanics.kinematics import joint_flexion, read_trc, world_track, write_opensim_trc
from biomechanics.musculoskeletal import load_opensim

MODELS = os.environ.get("HME_OPENSIM_MODELS")
CLI = os.environ.get("HME_OPENSIM_CLI", "opensim-cmd")


class UnitTests(unittest.TestCase):
    def test_time_preserves_large_epoch_deltas(self):
        epoch = 1_800_000_000_000_000_000
        np.testing.assert_allclose(time_seconds([epoch, epoch + 2]), [0, 2e-9], atol=0)
        with self.assertRaises(BiomechanicsError):
            time_seconds([0, 0])

    def test_agent02_trc_roundtrip_and_missing(self):
        positions = np.array([[[1., 2., 3.]], [[2., np.nan, 4.]]])
        track = world_track([500, 10_000_500], ["marker"], positions, frame_id=WORLD)
        with tempfile.TemporaryDirectory() as root:
            out = Path(root) / "track.trc"
            write_opensim_trc(track, out, rate_hz=100)
            parsed = read_trc(out, source_frame=OPENSIM, session_offset_ns=500)
        self.assertEqual(parsed.timestamps_ns, track.timestamps_ns)
        np.testing.assert_allclose(parsed.markers_m["marker"], positions[:, 0])

    def test_unsigned_joint_flexion_and_degeneracy(self):
        np.testing.assert_allclose(joint_flexion([0, 0, 0], [1, 0, 0], [1, 1, 0]), np.pi / 2)
        self.assertTrue(np.isnan(joint_flexion([0, 0, 0], [0, 0, 0], [1, 1, 0])))

    def test_temporal_nonuniform_grid(self):
        t = np.array([0, 0.1, 0.6, 1.0])
        np.testing.assert_allclose(temporal_acceleration(t[:, None] ** 2, t), 2)

    def test_contacts_rigidity_and_dynamics_residuals(self):
        model = EquipmentModel.simulated_bat()
        geometry = np.array(list(model.grips_local_m.values()))
        poses = np.array([[2., 3., 4.], [3., 4., 5.]])
        rotation = np.broadcast_to(np.eye(3), (2, 3, 3))
        actual = geometry + poses[:, None, :]
        np.testing.assert_allclose(rigid_body(actual, geometry, rotation, poses), 0)
        active = np.array([True, False])
        hand = actual[:, 0].copy()
        hand[1] += 9
        np.testing.assert_allclose(grip(hand, rotation, poses, np.broadcast_to(geometry[0], hand.shape), active), 0)
        np.testing.assert_allclose(foot_contact(poses, poses[0], active), 0)
        np.testing.assert_allclose(penetration(np.array([-1, 2])), [-1, 0])
        np.testing.assert_allclose(dynamics_consistency(poses, poses), 0)

    def test_torch_derivatives(self):
        try:
            import torch
        except ImportError:
            self.skipTest("optional torch is unavailable")
        child = torch.tensor([[2., 0., 0.]], requires_grad=True)
        angle = torch.tensor([2.5], requires_grad=True)
        loss = bone_length(torch.zeros_like(child), child, 1., xp=torch).square().sum()
        loss += joint_limit(angle, 0., 2., xp=torch).square().sum()
        loss.backward()
        self.assertAlmostEqual(child.grad[0, 0].item(), 2.0)
        self.assertAlmostEqual(angle.grad[0].item(), 1.0)

    def test_emg_delay_and_normalization(self):
        t = np.arange(1000) / 1000
        result = activation_proxy([i * 1_000_000 for i in range(1000)],
                                  0.002 * np.sin(2 * np.pi * 100 * t),
                                  EMGChannel("c0", "muscle", 0.002, 0.04))
        self.assertTrue(np.isnan(result["activation_proxy"][:40]).all())
        self.assertGreater(result["activation_proxy"][500], 0.5)
        self.assertLess(result["activation_proxy"][500], 0.8)

    def test_pressure_is_normal_force_and_world_origin_moment(self):
        result = pressure_normal_force([[1000, 2000]], [0.001, 0.001],
                                       [[[1, 0, 0], [2, 0, 0]]], [[[0, 0, 1], [0, 0, 1]]])
        np.testing.assert_allclose(result[0], [[0, 0, 3]])
        np.testing.assert_allclose(result[1], [[0, -5, 0]])

    def test_missing_loads_must_be_declared(self):
        with self.assertRaises(BiomechanicsError):
            DynamicsSettings(0, 1, 6, "provided")

    def test_authorization_calibration_versions_rollback_and_delete(self):
        anatomy = AthleteAnatomy("sim", "v1", Parameter(1.8, "simulated", "test"),
                                 Parameter(73., "simulated", "test"))
        calibrated = calibrate_anatomy(anatomy, version="v2",
                                       segment_lengths={"femur_r": [0.4, 0.4, 0.5]},
                                       range_trials={"elbow": [[0.1, 2.0], [0.1, 2.1], [0.1, 2.1]]},
                                       strength_trials={"elbow": [10, 12, 13]})
        self.assertEqual(calibrated.strength_nm["elbow"].value, 12)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaises(PermissionError):
                PrivateArtifacts(root, Authorization("sim", "session1", False))
            vault = PrivateArtifacts(root, Authorization("sim", "session1", True))
            vault.record(anatomy, errors={})
            vault.record(calibrated, errors={"rmse": 0.01})
            with self.assertRaises(FileExistsError):
                vault.record(calibrated, errors={})
            vault.rollback("v1")
            self.assertEqual((vault.path / "current").read_text(), "v1")
            with self.assertRaises(PermissionError):
                PrivateArtifacts(root, Authorization("sim", "other", True))
            vault.delete_athlete_artifacts()
            self.assertFalse(vault.path.exists())

    def test_agent01_motion_estimate_protocol(self):
        try:
            from data_engine.contracts import MotionEstimate, Origin
        except ImportError:
            self.skipTest("add the local Agent 01 data-engine source to PYTHONPATH")
        estimate = motion_estimate(athlete_id="synthetic", session_id="s1", event_id="e1",
                                   timestamp_ns=12, values={"elbow": 0.8}, units={"elbow": "rad"},
                                   inputs=["synthetic-trial"], method="marker_ik")
        self.assertIsInstance(estimate, MotionEstimate)
        self.assertEqual(estimate.schema_version, "0.1")
        self.assertEqual(estimate.provenance.kind, Origin.ESTIMATED)
        self.assertEqual(estimate.uncertainty.method, "not_quantified")

    def test_demo_c(self):
        with tempfile.TemporaryDirectory() as directory:
            result = demo_c(Path(directory))
        self.assertGreater(result["before"]["max_bone_length_error_m"], 0.14)
        self.assertLess(result["after"]["max_bone_length_error_m"], 1e-12)
        self.assertEqual(result["after"]["max_rom_violation_rad"], 0)


@unittest.skipUnless(MODELS, "set HME_OPENSIM_MODELS for native integration")
class OpenSimTests(unittest.TestCase):
    def test_a_scaled_model(self):
        with tempfile.TemporaryDirectory() as root:
            report = demo_a(Path(MODELS), Path(root))
            self.assertAlmostEqual(report["mass_kg"], 74.)
            sim = load_opensim()
            model = sim.Model(str(Path(root) / "sim-athlete-v001.osim"))
            model.initSystem()
            self.assertAlmostEqual(model.getCoordinateSet().get("elbow_flex_r").getRangeMax(), 2.4)

    def test_b_inverse_kinematics(self):
        with tempfile.TemporaryDirectory() as root:
            self.assertLess(demo_b(Path(MODELS), Path(root))["elbow_roundtrip_max_abs_rad"], 0.002)

    def test_d_official_native_dynamics_and_static_optimization(self):
        with tempfile.TemporaryDirectory() as root:
            report = demo_d(Path(MODELS), Path(root), CLI)
        self.assertEqual(report["frames"], 121)
        self.assertLess(report["static_optimization"]["max_constraint_violation"], 1e-5)

    def test_external_wrench_known_slider_case(self):
        sim = load_opensim()
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            model = sim.Model()
            model.setGravity(sim.Vec3(0, 0, 0))
            body = sim.Body("slider", 2., sim.Vec3(0), sim.Inertia(1.))
            joint = sim.SliderJoint("slide", model.getGround(), body)
            joint.updCoordinate().setName("slide_x")
            model.addBody(body)
            model.addJoint(joint)
            model.finalizeConnections()
            model_path = root / "slider.osim"
            model.printToXML(str(model_path))
            motion = root / "motion.mot"
            t = np.arange(31) / 100
            rows = "".join(f"{x}\t{0.5 * x * x}\n" for x in t)
            motion.write_text("motion\nversion=1\nnRows=31\nnColumns=2\ninDegrees=no\nendheader\ntime\tslide_x\n" + rows)
            force = np.tile([3., 0., 0.], (31, 1))
            zero = np.zeros_like(force)
            xml = write_external_loads(root / "external.xml", [i * 10_000_000 for i in range(31)],
                                       [Wrench("load", "slider", force, zero, zero)], session_origin_ns=0)
            output = root / "out"
            report = run_dynamics(model_path, motion, DynamicsSettings(0.02, 0.28, -1, "provided", xml, ("slide_x",)),
                                  output, cli=CLI)
            table = read_storage(output / "net_generalized_forces.sto")
            np.testing.assert_allclose(table["slide_x_force"], -1., atol=1e-5)
            self.assertAlmostEqual(report["root_residuals"]["slide_x"]["rms"], 1., places=5)


if __name__ == "__main__":
    unittest.main()
