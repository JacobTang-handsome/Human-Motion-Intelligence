import argparse
from pathlib import Path
import sys

import cv2

from .annotation import authorize, delete_run, private_root, process
from .camera_calibration import calibrate_images
from .common import Clock, VisionError, read_json, write_json
from .equipment_tracking import markers_from_video
from .examples import make_demo
from .pose_2d import HALPE26, openpose_frame, video_frames
from .pose_2d.rtm import detect
from .pose_3d.pose2sim import prepare_official, run_official
from .visual_inertial_fusion import fit_mount


def _video_command(args):
    cfg = read_json(args.manifest)
    view = cfg["views"][args.camera]
    authorize(cfg)
    root = args.manifest.parent
    clock = Clock(**view.get("clock", {}))
    path = root / view["video"]
    directory = private_root(args.output.parent)
    if (directory / args.output.name).exists():
        raise VisionError("output already exists")
    if args.command == "detect":
        assets = cfg["model_assets"]
        if not assets.get("approval_id"):
            raise VisionError("record the approval or license basis for the selected model assets")
        rows = list(detect(path, clock, args.camera, root / assets["detector"], root / assets["pose"],
                           view.get("track_map", {}), args.max_frames))
    elif args.command == "aruco":
        rows = list(markers_from_video(path, clock, view["marker_track_id"], view["marker_ids"],
                                       view.get("dictionary", "DICT_4X4_50")))
    else:
        rows = [row for row, _ in video_frames(path, clock)]
        if args.command == "pose2d":
            observations = []
            for spec in view["openpose"]:
                for obs in openpose_frame(root / spec["file"], rows[spec["index"]]["timestamp_ns"],
                                          tuple(view.get("keypoints", HALPE26)), spec["people"]):
                    observations.append({"index": spec["index"], **obs.__dict__})
            rows = {"frames": rows, "observations": observations}
    write_json(args.output, rows)


def main():
    parser = argparse.ArgumentParser(prog="hme-vision")
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("demo", help="generate and process synthetic inputs")
    demo.add_argument("directory", type=Path)
    run = commands.add_parser("run", help="process event manifests")
    run.add_argument("manifest", type=Path, nargs="+")
    run.add_argument("--output", type=Path, required=True)
    delete = commands.add_parser("delete", help="delete one managed session and its derived files")
    delete.add_argument("session")
    delete.add_argument("--output", type=Path, required=True)
    delete.add_argument("--confirm", action="store_true", required=True)
    official = commands.add_parser("official-demo", help="run the installed Pose2Sim official trial")
    official.add_argument("trial", type=Path)
    adapter = commands.add_parser("prepare-official", help="prepare an HME manifest from the completed official trial")
    adapter.add_argument("trial", type=Path)
    adapter.add_argument("manifest", type=Path)
    adapter.add_argument("--native", action="store_true")
    adapter.add_argument("--allow-left-aligned-crop", action="store_true")
    for name in ("video", "pose2d", "aruco", "detect"):
        command = commands.add_parser(name)
        command.add_argument("manifest", type=Path)
        command.add_argument("camera")
        command.add_argument("output", type=Path)
        if name == "detect":
            command.add_argument("--max-frames", type=int)
    for name in ("calibrate", "mount"):
        command = commands.add_parser(name)
        command.add_argument("config", type=Path)
        command.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "demo":
            manifest = make_demo(args.directory / "synthetic-input")
            print(process(manifest, args.directory / "results"))
        elif args.command == "run":
            failed = 0
            for entry in args.manifest:
                try:
                    print(process(entry, args.output))
                except (KeyError, TypeError, ValueError, OSError, IndexError, cv2.error) as exc:
                    print(f"{entry.name}: {exc}", file=sys.stderr)
                    failed += 1
            return bool(failed)
        elif args.command == "delete":
            delete_run(args.output, args.session)
        elif args.command == "official-demo":
            run_official(args.trial)
        elif args.command == "prepare-official":
            if args.manifest.exists():
                raise VisionError("manifest already exists")
            prepare_official(args.trial, args.manifest, args.native, args.allow_left_aligned_crop)
        elif args.command == "calibrate":
            data = calibrate_images(read_json(args.config), args.config.parent)
            write_json(args.output, data)
        elif args.command == "mount":
            mount, error = fit_mount(**read_json(args.config))
            write_json(args.output, {"calibration_id": mount.calibration_id, "equipment_from_sensor":
                       mount.equipment_from_sensor.tolist(), "sensor_in_equipment_m":
                       mount.sensor_in_equipment_m.tolist(), "survey_rms_m": error})
        else:
            _video_command(args)
        return 0
    except (ValueError, KeyError, TypeError, IndexError, OSError, cv2.error) as exc:
        parser.exit(1, f"hme-vision: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
