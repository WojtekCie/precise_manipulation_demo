// The post-dip base primitive (B3d) of peg_board_env/base_primitive.py, line for line (docs/rl_io_spec.md v2 §5):
// funnel push -> linear upright about the lead -> press with the tilt integrator and the 0.8 deg / 0.65 Hz tilt
// dither, plus the B1-2stage depth switch (soft_* with soft_no_dither). One world, one 66 ms step per control().
//
// Units m, s, N, rad. Frame: the robot frame R (the sim's InsertionTask.q frame); q = (tip xyz, ZYX yaw pitch roll of
// the peg frame P), v = (tip velocity, Euler rates). ctrl has the same layout (the P target), force is the
// feed-forward wrench's force (R frame), factor the stiffness factors (x, y, z, rx, ry, rz).

#pragma once

#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

#include "contact_math.h"

namespace contact {

enum PrimPhase { kFunnel = 0, kUpright = 1, kPress = 2 };

// PrimitiveConfig of base_primitive.py with stage 1's values (config.json env_<shape>.primitive). The C++ fills it from
// the policy file (export_policy --contact) or the runtime flags.
struct PrimitiveConfig {
  double dt = 0.066;  // the policy step (the sim's search dt = rl.policy_dt)
  double k_lateral = 3000.0;  // nominal gains the primitive's offsets are over (rl.stiffness[0], [2])
  double k_z = 2000.0;
  double funnel_speed = 0.005;
  double max_push = 25.0;
  double funnel_force = 10.0;
  double stall_speed = 2.0e-4;
  double stall_window = 0.3;
  double stall_s = 1.5;
  double funnel_s = 6.0;
  double upright_rate = 0.1;
  double push = 3.0;
  double press = 6.0;
  double feed_forward = 5.0;
  double press_max_speed = 0.015;
  double press_force = 12.0;
  double press_max_speed_hold = 0.025;
  double press_stop_depth = 0.018;
  double push_max_speed = 0.025;
  double press_lateral = 1.0;
  double press_vertical = 1.0;
  double press_tilt = 1.0;
  double soft_depth = 0.003;
  double soft_lateral = 1.0;
  double soft_tilt = 1.0;
  bool soft_no_dither = false;  // B1-2stage: no dither while deeper than soft_depth (rl_io_spec §5)
  double tilt_gain = 2.0;
  double tilt_deadband = 0.0026;
  double tilt_limit = 0.035;
  double tilt_freeze_speed = 0.002;
  double dither_yaw = 0.0;
  double dither_tilt = 0.013963;
  double dither_xy = 0.0;
  double dither_hz = 0.5;
  double travel_cap_holes = kInf;  // round 1.0
  bool funnel_hold_across = false;
  double funnel_stall_fraction = 0.0;  // >0: B0-style relative stall speed = fraction * funnel_speed

  void check() const {
    const bool ok = dt > 0.0 && k_lateral > 0.0 && k_z > 0.0 && funnel_speed > 0.0 && max_push > 0.0 &&
                    funnel_force >= 0.0 && stall_speed >= 0.0 && stall_window >= dt && stall_s >= 0.0 &&
                    funnel_s > 0.0 && funnel_stall_fraction >= 0.0 && funnel_stall_fraction < 1.0 &&
                    upright_rate > 0.0 && press_max_speed > 0.0 && press_max_speed_hold > 0.0 && push_max_speed > 0.0 &&
                    tilt_limit >= 0.0 && dither_tilt >= 0.0 && dither_yaw >= 0.0 && dither_xy >= 0.0 &&
                    dither_tilt <= deg(2.0) && soft_tilt > 0.0 && soft_lateral > 0.0 && press_tilt > 0.0 &&
                    press_lateral > 0.0 && press_vertical > 0.0 && !(travel_cap_holes <= 0.0);
    if (!ok) {
      throw std::runtime_error("contact primitive: invalid PrimitiveConfig");
    }
  }
};

// The probed board plane z = h0 + g . xy (R frame), fixed for the episode.
struct Plane {
  double h0 = 0.0;
  Vec2 g = Vec2::Zero();
  double height(const Vec2& xy) const { return h0 + g.dot(xy); }
};

// The search's frame at the dip (rl_io_spec §2; contact_rl.SEARCH_FIELDS).
struct Handoff {
  Vec2 d = Vec2(1.0, 0.0);      // slide direction (unit)
  Vec2 centre = Vec2::Zero();   // the expected / believed hole xy
  Vec3 lead_local = Vec3::Zero();  // the lead point in P
  Plane plane;                  // probed plane
  double board_top_z = 0.0;     // the board top at the hole (sim 0; robot: the plane at the expected hole)
  double tilt0 = 0.0;           // the search's tilt target at the dip (rad)
  double yaw = 0.0;             // the search's yaw target (ZYX yaw of the untilted P target)
  double push_along = 0.0;      // the search's lead target along d from centre
  double hole_length_d = 0.0;   // the hole's extent along d (near + far), for the travel cap
};

struct PrimitiveOutput {
  Vec6 ctrl = Vec6::Zero();
  Vec3 force = Vec3::Zero();
  Vec6 factor = Vec6::Ones();
  int phase = kFunnel;   // the phase this step ran (before its transitions)
  double depth = 0.0;    // plane(q xy) - q z (the press's soft test)
  bool dither_on = false;
  bool soft = false;
};

class Primitive {
 public:
  explicit Primitive(const PrimitiveConfig& c)
      : c_(c), window_(static_cast<int>(std::lround(c.stall_window / c.dt))), history_(window_ + 1, 0.0) {
    c_.check();
  }

  // BasePrimitive.begin for one world at its handoff state q.
  void begin(const Handoff& h, const Vec6& q) {
    if (!(std::abs(h.d.norm() - 1.0) < 1e-6) || !(h.tilt0 > 0.0) || !std::isfinite(h.push_along)) {
      throw std::runtime_error("contact primitive: handoff needs a unit d, a positive tilt and a finite push_along");
    }
    h_ = h;
    across_ = Vec2(-h.d(1), h.d(0));
    phase_ = kFunnel;
    t_phase_ = 0.0;
    stall_t_ = 0.0;
    tilt0_ = tilt_ = h.tilt0;
    yaw_ = h.yaw;
    push_along_ = h.push_along;
    level_ = levelAt(q(3), h.plane.g);
    tilt_int_ = level_;
    const double along = (lead(q).head<2>() - h.centre).dot(h.d);
    across0_ = (lead(q).head<2>() - h.centre).dot(across_);
    std::fill(history_.begin(), history_.end(), along);
    travel_limit_ = std::isfinite(c_.travel_cap_holes) ? along + c_.travel_cap_holes * h.hole_length_d : kInf;
    begun_ = true;
  }

  Vec3 lead(const Vec6& q) const { return q.head<3>() + rotations(q.tail<3>()) * h_.lead_local; }

  // BasePrimitive.control for this world: one 66 ms step from the measured q, v.
  PrimitiveOutput control(const Vec6& q, const Vec6& v) {
    if (!begun_) {
      throw std::runtime_error("contact primitive: control() before begin()");
    }
    const double dt = c_.dt;
    const Vec3 lp = lead(q);
    const Vec2 rel = lp.head<2>() - h_.centre;
    const double along = rel.dot(h_.d);
    const double across = rel.dot(across_);
    for (int i = window_; i > 0; --i) {
      history_[i] = history_[i - 1];
    }
    history_[0] = along;
    const double press_depth = c_.press / c_.k_z;
    const double max_lag = c_.max_push / c_.k_lateral;
    PrimitiveOutput out;
    const int phase = phase_;
    out.phase = phase;
    t_phase_ += dt;
    bool go = false, upright_done = false;

    // funnel
    if (phase == kFunnel) {
      push_along_ = std::min(std::min(push_along_ + c_.funnel_speed * dt, along + max_lag), travel_limit_);
    }
    const bool at_cap = push_along_ >= travel_limit_ - 1e-9;
    if (phase == kFunnel) {
      const double target_across = c_.funnel_hold_across ? across0_ : across;
      const Vec2 target_xy = h_.centre + push_along_ * h_.d + target_across * across_;
      const Vec3 target(target_xy(0), target_xy(1), h_.plane.height(lp.head<2>()) - press_depth);
      const Vec3 angles = tiltAngles(h_.d, tilt_, yaw_);
      const Vec3 tip = target - rotations(angles) * h_.lead_local;
      out.ctrl << tip, angles;
      const double speed = (history_[0] - history_[window_]) / (window_ * dt);
      const double stall_thresh =
          c_.funnel_stall_fraction > 0.0 ? c_.funnel_stall_fraction * c_.funnel_speed : c_.stall_speed;
      const bool capped = (push_along_ - along >= 0.95 * max_lag) || at_cap;
      const bool still = capped && t_phase_ > c_.stall_window && speed < stall_thresh;
      stall_t_ = still ? stall_t_ + dt : 0.0;
      go = stall_t_ >= c_.stall_s || t_phase_ >= c_.funnel_s;
      const double along_speed = v.head<2>().dot(h_.d);
      const double slow_push =
          std::clamp(1.0 - std::max(along_speed, 0.0) / c_.push_max_speed, 0.0, 1.0) * (at_cap ? 0.0 : 1.0);
      out.force.head<2>() = (c_.funnel_force * slow_push) * h_.d;
      const Vec2 delta_xy = out.ctrl.head<2>() - q.head<2>();
      if (c_.funnel_hold_across) {
        out.ctrl.head<2>() = q.head<2>() + delta_xy + (slow_push - 1.0) * delta_xy.dot(h_.d) * h_.d;
      } else {
        out.ctrl.head<2>() = q.head<2>() + slow_push * delta_xy;
      }
    } else {
      stall_t_ = 0.0;
    }

    // upright: the tilt to 0 and the level on top (linear in the tilt left), about the measured lead point
    if (phase == kUpright) {
      tilt_ = std::max(tilt_ - c_.upright_rate * dt, 0.0);
      const double blend = 1.0 - tilt_ / std::max(tilt0_, 1e-12);
      Vec3 angles = tiltAngles(h_.d, tilt_, yaw_);
      angles(1) += blend * level_(0);
      angles(2) += blend * level_(1);
      Vec3 tip = lp - rotations(angles) * h_.lead_local;
      tip.head<2>() += (c_.push / c_.k_lateral) * h_.d;
      const double tip_across = (q.head<2>() - tip.head<2>()).dot(across_);
      tip.head<2>() += tip_across * across_;
      tip(2) -= press_depth;
      out.ctrl << tip, angles;
      upright_done = tilt_ <= 0.0;
    }

    // tilt integrator (the upright's last step and the press)
    {
      const bool level_step = upright_done || phase == kPress;
      const Vec2 tilt(q(4) - level_(0), q(5) - level_(1));
      const double norm = tilt.norm();
      const double excess = std::max(norm - c_.tilt_deadband, 0.0) / std::max(norm, 1e-12);
      if (level_step && -v(2) <= c_.tilt_freeze_speed) {
        tilt_int_ -= c_.tilt_gain * dt * excess * tilt;
      }
      const Vec2 r = tilt_int_ - level_;
      tilt_int_ = level_ + r * std::min(1.0, c_.tilt_limit / std::max(r.norm(), 1e-12));
    }

    // funnel and upright: press under the tip, scaled down with the downward speed
    if (phase != kPress) {
      const double slow = std::clamp(1.0 - std::max(-v(2), 0.0) / c_.press_max_speed, 0.0, 1.0);
      out.force(2) = -(c_.feed_forward * slow);
      out.ctrl(2) = std::max(out.ctrl(2), q(2) - press_depth * slow);
    }

    // press
    out.depth = h_.plane.height(q.head<2>()) - q(2);
    out.soft = out.depth > c_.soft_depth;
    if (phase == kPress) {
      out.ctrl.head<3>() = q.head<3>();
      out.ctrl(3) = q(3);
      out.ctrl.segment<2>(4) = tilt_int_;
      out.dither_on = (c_.dither_yaw > 0.0 || c_.dither_tilt > 0.0 || c_.dither_xy > 0.0) &&
                      !(out.soft && c_.soft_no_dither);
      if (out.dither_on) {
        const double w = 2.0 * kPi * c_.dither_hz * t_phase_;
        out.ctrl(3) += c_.dither_yaw * std::sin(w);
        out.ctrl(4) += c_.dither_tilt * std::sin(1.3 * w);
        out.ctrl(5) += c_.dither_tilt * std::cos(1.3 * w);
        out.ctrl(0) += c_.dither_xy * std::sin(0.7 * w);
        out.ctrl(1) += c_.dither_xy * std::cos(0.7 * w);
      }
      const double slow = std::clamp(1.0 - std::max(-v(2), 0.0) / c_.press_max_speed_hold, 0.0, 1.0);
      out.force(2) = -(c_.press_force * slow);
      out.factor(0) = out.factor(1) = out.soft ? c_.soft_lateral : c_.press_lateral;
      out.factor(2) = c_.press_vertical;
      out.factor(3) = out.factor(4) = out.soft ? c_.soft_tilt : c_.press_tilt;
    }

    // every phase: no press below the floor
    if (q(2) < h_.board_top_z - c_.press_stop_depth) {
      out.force(2) = 0.0;
      out.ctrl(2) = std::max(out.ctrl(2), q(2));
    }

    if (go) {
      phase_ = kUpright;
      t_phase_ = 0.0;
    }
    if (upright_done) {
      phase_ = kPress;
      t_phase_ = 0.0;
    }
    return out;
  }

  int phase() const { return phase_; }  // after the last step's transitions (the observation's one-hot)
  double tPhase() const { return t_phase_; }
  const Vec2& level() const { return level_; }
  const Handoff& handoff() const { return h_; }
  const Vec2& across() const { return across_; }
  const PrimitiveConfig& config() const { return c_; }
  double travelLimit() const { return travel_limit_; }
  double pushAlong() const { return push_along_; }
  const Vec2& tiltInt() const { return tilt_int_; }
  double tilt() const { return tilt_; }

 private:
  PrimitiveConfig c_;
  int window_;
  std::vector<double> history_;  // along-d of the lead, newest first (window + 1)
  Handoff h_;
  Vec2 across_ = Vec2(0.0, 1.0);
  int phase_ = kFunnel;
  double t_phase_ = 0.0;
  double stall_t_ = 0.0;
  double tilt0_ = 0.0, tilt_ = 0.0, yaw_ = 0.0, push_along_ = 0.0, across0_ = 0.0;
  Vec2 level_ = Vec2::Zero();
  Vec2 tilt_int_ = Vec2::Zero();
  double travel_limit_ = kInf;
  bool begun_ = false;
};

}  // namespace contact
