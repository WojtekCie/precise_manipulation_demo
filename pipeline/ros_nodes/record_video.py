"""Record a camera topic to a small video for presentations (not for measurement): downscaled, at a lower frame rate.

    python3 record_video.py <out.avi> [--topic /azure_camera/rgb/image_raw] [--width 1280] [--fps 10]

The camera keeps streaming at full resolution (locate's own 4K captures are unaffected); only the copy written here
is downscaled. Frames are taken at most --fps per second (the latest frame, the rest dropped) and written as MJPG.
Next to the video: <out>.csv, one row per written frame (frame, the image header stamp = wall clock on the real
robot, for syncing with the pipeline's timeline and logs). Stop with Ctrl-C.
"""

import argparse
import csv
import signal
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import rospy
from sensor_msgs.msg import Image


def to_bgr(msg):
    channels = {'bgra8': 4, 'rgba8': 4, 'bgr8': 3, 'rgb8': 3}.get(msg.encoding)
    if channels is None:
        raise SystemExit(f'unsupported encoding {msg.encoding}')
    arr = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.step // channels, channels)
    arr = arr[:, :msg.width]
    code = {'bgra8': cv2.COLOR_BGRA2BGR, 'rgba8': cv2.COLOR_RGBA2BGR, 'rgb8': cv2.COLOR_RGB2BGR}.get(msg.encoding)
    return cv2.cvtColor(arr, code) if code is not None else arr


def main():
    p = argparse.ArgumentParser()
    p.add_argument('out', type=Path)
    p.add_argument('--topic', default='/azure_camera/rgb/image_raw')
    p.add_argument('--width', type=int, default=1280, help='output width (px); height keeps the aspect')
    p.add_argument('--fps', type=float, default=10.0, help='frames written per second at most')
    a = p.parse_args(rospy.myargv(sys.argv)[1:])
    a.out.parent.mkdir(parents=True, exist_ok=True)

    latest = {}
    lock = threading.Lock()

    def on_image(msg):
        with lock:
            latest['msg'] = msg

    stopping = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stopping.set())
    rospy.init_node('record_video', anonymous=True, disable_signals=True)
    # buff_size: a 4K BGRA frame is ~33 MB; queue_size 1: only the newest frame matters
    rospy.Subscriber(a.topic, Image, on_image, queue_size=1, buff_size=2 ** 27)

    writer = None
    stamps = open(a.out.with_suffix('.csv'), 'w', newline='')
    rows = csv.writer(stamps)
    rows.writerow(['frame', 'unix_time'])
    frames, last_stamp, period = 0, None, 1.0 / a.fps
    print(f'recording {a.topic} -> {a.out} ({a.width} px wide, <= {a.fps:g} fps); Ctrl-C to stop', flush=True)
    next_t = time.time()
    while not stopping.is_set():
        now = time.time()
        if now < next_t:
            time.sleep(min(0.01, next_t - now))
            continue
        next_t += period
        with lock:
            msg = latest.get('msg')
        if msg is None or msg.header.stamp == last_stamp:
            continue
        last_stamp = msg.header.stamp
        frame = to_bgr(msg)
        h = int(round(frame.shape[0] * a.width / frame.shape[1] / 2)) * 2
        frame = cv2.resize(frame, (a.width, h), interpolation=cv2.INTER_AREA)
        if writer is None:
            writer = cv2.VideoWriter(str(a.out), cv2.VideoWriter_fourcc(*'MJPG'), a.fps, (a.width, h))
            if not writer.isOpened():
                raise SystemExit(f'cannot open {a.out} for writing')
        writer.write(frame)
        rows.writerow([frames, f'{msg.header.stamp.to_sec():.6f}'])
        frames += 1
        if frames % int(max(1, a.fps * 10)) == 0:
            stamps.flush()
    if writer is not None:
        writer.release()
    stamps.close()
    print(f'wrote {frames} frames to {a.out}', flush=True)
    rospy.signal_shutdown('done')


if __name__ == '__main__':
    main()
