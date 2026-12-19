#!/usr/bin/env python3
"""Record camera topics to a mounted external drive or the project directory."""

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import subprocess


PROJECT_ROOT = Path(__file__).resolve().parents[1]
BAG_DIR = Path("bags")
BAG_TOPICS = ("/monocular/image", "/monocular/camera_info")


def mountpoints(device):
    for path in device.get("mountpoints") or ():
        if path:
            yield Path(path)
    for partition in device.get("children") or ():
        yield from mountpoints(partition)


def can_record_at(root):
    directory = root / BAG_DIR
    if directory.is_symlink():
        return False
    if directory.is_dir():
        return os.access(directory, os.W_OK | os.X_OK)
    return not directory.exists() and os.access(root, os.W_OK | os.X_OK)


def recording_root(devices):
    mounted = set()
    for disk in devices:
        if disk["type"] != "disk" or not (disk["tran"] == "usb" or disk["rm"] or disk["hotplug"]):
            continue
        paths = set(mountpoints(disk))
        if Path("/") not in paths:
            mounted.update(path for path in paths if path.is_mount())

    if not mounted:
        return PROJECT_ROOT, False
    writable = [path for path in mounted if can_record_at(path)]
    if not writable:
        tried = "、".join(str(path / BAG_DIR) for path in sorted(mounted))
        raise PermissionError(f"外置硬盘已挂载，请确认当前用户能创建或写入录制目录：{tried}")
    return max(writable, key=lambda path: (shutil.disk_usage(path).free, str(path))), True


def main():
    parser = argparse.ArgumentParser(description="录制相机原图和相机信息，优先使用已挂载的外置硬盘。")
    parser.add_argument("name", nargs="?", help="包名，默认按当前时间生成")
    parser.add_argument("--dry-run", action="store_true", help="只显示保存路径和剩余空间，不开始录制")
    args = parser.parse_args()
    name = args.name if args.name is not None else datetime.now().strftime("lab_run_%Y%m%d_%H%M%S")
    if not name or Path(name).name != name or name in (".", ".."):
        parser.error("包名必须是单个目录名，不能是路径。")

    try:
        devices = json.loads(subprocess.check_output(
            ["lsblk", "--json", "--output", "NAME,TYPE,TRAN,RM,HOTPLUG,MOUNTPOINTS"],
            text=True,
        ))["blockdevices"]
        root, external = recording_root(devices)
        output = BAG_DIR / name
        location = "外置硬盘" if external else "未检测到已挂载的外置硬盘，使用项目目录"
        free_gib = shutil.disk_usage(root).free / (1024 ** 3)
        print(f"{location}：{root / output}（剩余 {free_gib:.1f} GiB）", flush=True)
        if args.dry_run:
            return

        ros2 = shutil.which("ros2")
        if ros2 is None:
            parser.exit(1, "找不到 ros2，请先 source /opt/ros/humble/setup.bash。\n")

        # Record relative to the selected filesystem, not to an absolute path
        # that could point back at the system disk after an unmount.
        os.chdir(root)
        if external and not Path.cwd().is_mount():
            raise OSError(f"外置硬盘已卸载：{root}")
        if BAG_DIR.is_symlink():
            raise OSError(f"录制目录不能是符号链接：{root / BAG_DIR}")
        BAG_DIR.mkdir(exist_ok=True)
        if output.exists() or output.is_symlink():
            raise FileExistsError(f"录制路径已存在，请换一个包名：{root / output}")
        os.execv(ros2, [ros2, "bag", "record", "-o", str(output), *BAG_TOPICS])
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"无法开始录制：{error}\n")


if __name__ == "__main__":
    main()
