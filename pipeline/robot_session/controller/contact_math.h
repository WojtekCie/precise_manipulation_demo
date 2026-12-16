// Small math shared by the contact episode (docs/rl_io_spec.md v2 §1): the sim's ZYX angles, its small-tilt maps and
// tilt_angles, the peg-symmetric yaw. Each function names the Python it mirrors; keep them line for line.

#pragma once

#include <algorithm>
#include <cmath>
#include <limits>

#include <Eigen/Dense>

namespace contact {

using Vec2 = Eigen::Vector2d;
using Vec3 = Eigen::Vector3d;
using Vec6 = Eigen::Matrix<double, 6, 1>;
using Mat3 = Eigen::Matrix3d;

constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kPi = 3.14159265358979323846;

inline double deg(double d) { return d * kPi / 180.0; }

// tilt_insertion.rotations: R = Rz(yaw) Ry(pitch) Rx(roll).
inline Mat3 rotations(double yaw, double pitch, double roll) {
  const double cy = std::cos(yaw), sy = std::sin(yaw);
  const double cp = std::cos(pitch), sp = std::sin(pitch);
  const double cr = std::cos(roll), sr = std::sin(roll);
  Mat3 r;
  r << cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr,
       sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr,
       -sp, cp * sr, cp * cr;
  return r;
}
inline Mat3 rotations(const Vec3& ypr) { return rotations(ypr(0), ypr(1), ypr(2)); }

// tilt_insertion.euler_zyx: (yaw, pitch, roll) of R = Rz Ry Rx.
inline Vec3 eulerZyx(const Mat3& r) {
  return Vec3(std::atan2(r(1, 0), r(0, 0)), -std::asin(std::clamp(r(2, 0), -1.0, 1.0)), std::atan2(r(2, 1), r(2, 2)));
}

// contact_rl._w_from_angles: the small rotation (about x, y) that tips z onto the axis of Rz(yaw) Ry(pitch) Rx(roll).
inline Vec2 wFromAngles(double yaw, double pitch, double roll) {
  const double c = std::cos(yaw), s = std::sin(yaw);
  return Vec2(c * roll - s * pitch, c * pitch + s * roll);
}

// contact_rl._angles_from_w: (pitch, roll) offsets of the small rotation w at yaw.
inline Vec2 anglesFromW(double yaw, const Vec2& w) {
  const double c = std::cos(yaw), s = std::sin(yaw);
  return Vec2(c * w(1) - s * w(0), s * w(1) + c * w(0));
}

// tilt_search.tilt_angles: (yaw, pitch, roll) of the peg yawed by `yaw`, then tilted by `tilt` about z x d so its
// points along d go down.
inline Vec3 tiltAngles(const Vec2& d, double tilt, double yaw) {
  const Vec3 axis(-d(1), d(0), 0.0);
  Mat3 kx = Mat3::Zero();
  kx(0, 2) = axis(1);
  kx(1, 2) = -axis(0);
  kx(2, 0) = -axis(1);
  kx(2, 1) = axis(0);
  const Mat3 k = Mat3::Identity() + std::sin(tilt) * kx + (1.0 - std::cos(tilt)) * (kx * kx);
  return eulerZyx(k * rotations(yaw, 0.0, 0.0));
}

// env.symmetric_yaw_error: yaw from the nearest symmetric pose (period 0: round, always 0). Python's floor mod.
inline double symmetricYaw(double yaw, double period) {
  if (period == 0.0) {
    return 0.0;
  }
  double r = std::fmod(yaw + 0.5 * period, period);
  if (r < 0.0) {
    r += period;
  }
  return r - 0.5 * period;
}

// A yaw difference in (-pi, pi] (the sim's never wrap; the robot's base-frame yaws may sit near +-pi).
inline double wrapAngle(double a) { return std::remainder(a, 2.0 * kPi); }

// The (pitch, roll) of the probed plane's normal at yaw (TiltSearch._level): slope g = (dz/dx, dz/dy).
inline Vec2 levelAt(double yaw, const Vec2& g) {
  const double c = std::cos(yaw), s = std::sin(yaw);
  return Vec2(-(c * g(0) + s * g(1)), c * g(1) - s * g(0));
}

// ---- The robot's state in the sim's representation (rl_io_spec §1, §3; contact_robot.h, the real-log parity). ----

// The peg frame P's rotation: R_P = R_EE H^T (H = hand_in_peg: the EE axes in P).
inline Mat3 pegRotation(const Mat3& r_ee, const Mat3& hand_in_peg) { return r_ee * hand_in_peg.transpose(); }

// q = (tip xyz, ZYX yaw pitch roll of R_P).
inline Vec6 pegPose(const Vec3& tip, const Mat3& r_ee, const Mat3& hand_in_peg) {
  Vec6 q;
  q.head<3>() = tip;
  q.tail<3>() = eulerZyx(pegRotation(r_ee, hand_in_peg));
  return q;
}

// The ZYX Euler rates (yaw, pitch, roll) of the angular velocity omega (R axes) at ypr:
// omega = yaw' e_z + pitch' Rz(yaw) e_y + roll' Rz(yaw) Ry(pitch) e_x.
inline Vec3 eulerRates(const Vec3& ypr, const Vec3& omega) {
  const double cy = std::cos(ypr(0)), sy = std::sin(ypr(0)), cp = std::cos(ypr(1)), sp = std::sin(ypr(1));
  Mat3 m;
  m.col(0) = Vec3(0.0, 0.0, 1.0);
  m.col(1) = Vec3(-sy, cy, 0.0);
  m.col(2) = Vec3(cy * cp, sy * cp, -sp);
  return m.partialPivLu().solve(omega);
}

// v = (tip velocity, Euler rates) from the twist (J dq: linear, angular; R axes) at q.
inline Vec6 pegVelocity(const Vec6& q, const Vec6& twist) {
  Vec6 v;
  v.head<3>() = twist.head<3>();
  v.tail<3>() = eulerRates(q.tail<3>(), twist.tail<3>());
  return v;
}

// The force sample (rl_io_spec §3): Rz(yaw0) R_P^T (W - W_tare), W the robot's own wrench's force (R axes).
inline Vec3 forceSample(const Vec3& w, const Vec3& tare, const Mat3& r_p, double yaw0) {
  return rotations(yaw0, 0.0, 0.0) * (r_p.transpose() * (w - tare));
}

}  // namespace contact
