"""Record the arm's and the hand's joint states to CSV until a stop file appears (for replaying ROS-driven motion).

Writes <out>/joints_arm.csv  (unix_time, received_unix_time, q0..q6, dq0..dq6) from the arm topic and
       <out>/joints_hand.csv (unix_time, received_unix_time, width) from the gripper topic, width = both fingers (m).
unix_time is the message header stamp (ROS time, the wall clock on the real robot). Rows are flushed about once a
second, so a killed recorder loses at most the last second. Stops when <out>/stop exists (the host creates it: a
signal does not reliably reach a process behind `docker exec`), or on SIGINT/SIGTERM.
"""

import argparse
import csv
import signal
import sys
import threading
import time
from pathlib import Path

import rosgraph
import rospy
from sensor_msgs.msg import JointState

JOINT_NAMES = [f'panda_joint{i}' for i in range(1, 8)]
FINGER_NAMES = ['panda_finger_joint1', 'panda_finger_joint2']


def main():
    p = argparse.ArgumentParser()
    p.add_argument('out', type=Path)
    p.add_argument('--arm', default='/franka_state_controller/joint_states')
    p.add_argument('--hand', default='/franka_gripper/joint_states')
    a = p.parse_args(rospy.myargv(sys.argv)[1:])
    a.out.mkdir(parents=True, exist_ok=True)
    stop_file = a.out / 'stop'
    lock = threading.Lock()
    arm_file = (a.out / 'joints_arm.csv').open('w', newline='')
    hand_file = (a.out / 'joints_hand.csv').open('w', newline='')
    arm, hand = csv.writer(arm_file), csv.writer(hand_file)
    arm.writerow(['unix_time', 'received_unix_time', *(f'q{i}' for i in range(7)), *(f'dq{i}' for i in range(7))])
    hand.writerow(['unix_time', 'received_unix_time', 'width'])
    counts = {'arm': 0, 'hand': 0}

    def on_arm(msg):
        index = {n: i for i, n in enumerate(msg.name)}
        if not all(n in index for n in JOINT_NAMES):
            return
        q = [msg.position[index[n]] for n in JOINT_NAMES]
        dq = [msg.velocity[index[n]] for n in JOINT_NAMES] if len(msg.velocity) == len(msg.name) else [''] * 7
        with lock:
            if arm_file.closed:
                return
            arm.writerow([f'{msg.header.stamp.to_sec():.6f}', f'{time.time():.6f}', *(f'{v:.7f}' for v in q),
                          *(v if v == '' else f'{v:.6f}' for v in dq)])
            counts['arm'] += 1

    def on_hand(msg):
        index = {n: i for i, n in enumerate(msg.name)}
        if not all(n in index for n in FINGER_NAMES):
            return
        width = sum(msg.position[index[n]] for n in FINGER_NAMES)
        with lock:
            if hand_file.closed:
                return
            hand.writerow([f'{msg.header.stamp.to_sec():.6f}', f'{time.time():.6f}', f'{width:.6f}'])
            counts['hand'] += 1

    stopping = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stopping.set())
    while not rosgraph.is_master_online():  # robot.launch not up (yet): wait, but still honour the stop file
        if stopping.is_set() or stop_file.exists():
            print('no ROS master came up; nothing recorded', flush=True)
            arm_file.close()
            hand_file.close()
            return
        time.sleep(0.5)
    rospy.init_node('record_joints', anonymous=True, disable_signals=True)
    rospy.Subscriber(a.arm, JointState, on_arm, queue_size=1000)
    rospy.Subscriber(a.hand, JointState, on_hand, queue_size=100)
    print(f'recording {a.arm} and {a.hand} to {a.out} (until {stop_file} exists)', flush=True)
    while not stopping.is_set() and not stop_file.exists():
        time.sleep(1.0)
        with lock:
            arm_file.flush()
            hand_file.flush()
    with lock:
        arm_file.close()
        hand_file.close()
    print(f'recorded {counts["arm"]} arm and {counts["hand"]} hand samples', flush=True)
    rospy.signal_shutdown('done')


if __name__ == '__main__':
    main()
