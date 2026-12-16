// The contact episode on the robot (docs/rl_io_spec.md v2 §1-§3, §7, §9): between peg_search's 1 kHz torque callback
// and ContactController's 66 ms steps, with tilt_slide.h (Config::contact_handoff) doing the search before and the
// release / lift after.
//
// Every cycle, after tilt->step():
//   ContactRobot::cycle(time, tip, R_EE, twist, W)  ->  CycleCommand
// Before the handoff it runs the force EMA on its 66 ms grid (from each line's 3-axis free-air tare). At the dip
// (tilt->handoffPending() on a cycle where the episode has not begun) it builds the handoff (§2) and runs step 0; then
// a step every 66 ms (the k-th on the first cycle at or after t_handoff + k dt), the step's command held in between
// (twist_d = 0). The network runs inline in the callback (act(): ~60 us mean, ~100 us max on 827, allocation-free), so
// the command applies on the cycle its state was read (rl_io_spec §7: t_obs = t_policy_done = t_cmd_applied up to the
// compute time).
//
// The episode ends (success, timeout, fault) with tilt->endContact(): the target onto the measured pose, the press
// released over tilt_slide's release time, stiffness back to peg_search's, then tilt_slide's release and lift (or
// with --rl-on-timeout handback, its hold / next line). The episode's feed-forward along x / y is ramped to 0 here over
// the same release time.
//
// Faults (§9): the controller's (jumps, workspace and NaN at a step) and this file's per cycle: workspace, the 10 ms
// mean of |W - tare| (force) and |W torque| (torque), non-finite state. On a fault the faulting command is not applied.
// No allocation per cycle (the step log is preallocated).

#pragma once

#include <chrono>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "contact_controller.h"
#include "tilt_slide.h"

namespace contact {

struct RobotConfig {
  Vec6 stiffness = (Vec6() << 3000.0, 3000.0, 2000.0, 200.0, 200.0, 30.0).finished();  // peg_search's (K_nom)
  double abort_force = 60.0;       // N, |mean(W[:3]) - tare| over wrench_window
  double abort_torque = 5.0;       // Nm, |mean(W[3:])| over wrench_window
  int wrench_window = 10;          // cycles
  double cmd_smooth_s = 0.0;       // s, 1 kHz linear/slerp ramp between 15 Hz steps (0: ZOH step)
  bool handback_on_timeout = false;  // --rl-on-timeout handback (default retract)
  Vec2 hole_offset = Vec2::Zero();   // m, base xy, added to the believed hole centre (Protocol B)
  double hole_yaw_offset = 0.0;      // rad, added to the yaw target (yaw0 moves with it)
  double clearance_mm = 0.2;         // selects the policy file's lead / hole length rows
  double lead_warn = 3.0e-4;         // m: the robot's lead vs the closest exported sim lead
  double lead_refuse = 1.0e-3;       // m (the RL policy only)
  double release_time = 0.3;         // s, the x / y feed-forward ramp after the end (tilt_slide's release_time)
  int max_steps = 400;               // step log capacity
};

// What peg_search applies this cycle.
struct CycleCommand {
  bool active = false;     // the episode drives the target, stiffness and feed-forward
  Vec3 p_d = Vec3::Zero();
  Mat3 rotation_d = Mat3::Identity();  // EE
  Vec6 stiffness = Vec6::Zero();       // N/m, Nm/rad (base axes)
  Vec3 feed_forward = Vec3::Zero();    // N, base frame (the episode's; tilt_slide's bias press is separate). After the
                                       // end: the x / y part's ramp (active false)
  int rl_tick = -1;                    // the step whose command this is (-1 outside the episode)
  int prim_phase = -1;
  int fault = kNoFault;                // set from the faulting cycle on
  double depth = std::numeric_limits<double>::quiet_NaN();
};

// One policy step's log row (trial_log_schema §4).
struct StepRecord {
  StepOutput out;
  double t = 0.0;                     // s since the handoff
  double t_obs_us = 0.0, t_policy_done_us = 0.0, t_cmd_applied_us = 0.0;
  double t_phase = 0.0;
  Vec6 q = Vec6::Zero(), v = Vec6::Zero();
  Vec3 f_raw = Vec3::Zero();
  Vec6 wrench = Vec6::Zero();         // W - tare (forces), torques; base frame
  bool dither_on = false, two_stage_on = false;
};

class ContactRobot {
 public:
  // net == nullptr: the zero residual (B3d, B1-2stage). shape: the policy file's shape entry (H, leads).
  ContactRobot(const ControllerConfig& cc, std::shared_ptr<const Network> net, const ShapeInfo& shape,
               const RobotConfig& rc)
      : rc_(rc), shape_(shape), hand_(shape.hand_in_peg), ctl_(cc, std::move(net)) {
    if (!(rc_.abort_force > 0.0) || !(rc_.abort_torque > 0.0) || rc_.wrench_window < 1 || rc_.max_steps < 1 ||
        !(rc_.cmd_smooth_s >= 0.0)) {
      throw std::runtime_error("contact robot: bad abort limits / window / smooth / step log size");
    }
    wrench_ring_.assign(rc_.wrench_window, Vec6::Zero());
    steps_.reserve(rc_.max_steps);
    wrench_norm_.reserve(static_cast<size_t>(rc_.max_steps) * 70 + 1000);
  }

  // Before the robot moves: the robot's lead (tilt_slide's peg_radius d + lead_across a at its upright) in P, vs the
  // closest exported sim lead of the clearance (accounting for the peg's rotational symmetry: round has yaw_period 0
  // and exports one direction; hexagon exports 3 of 6 flats). Returns the distance (m); throws above lead_refuse
  // with a network.
  double checkLead(const tilt_slide::TiltSlide& tilt) {
    lead_local_ = hand_ * tilt.upright().transpose() * tilt.leadOffsetUpright();
    lead_mismatch_ = kInf;
    hole_length_d_ = 0.0;
    const double lead_xy = lead_local_.head<2>().norm();
    for (int r = 0; r < shape_.leads.rows(); ++r) {
      if (std::abs(shape_.leads(r, 0) - rc_.clearance_mm) > 1e-6) {
        continue;
      }
      const Vec3 sim_row = shape_.leads.block<1, 3>(r, 3).transpose();
      double e = kInf;
      Vec3 best_sim = sim_row;
      if (shape_.yaw_period == 0.0) {
        const double sim_xy = sim_row.head<2>().norm();
        e = std::hypot(lead_xy - sim_xy, lead_local_.z() - sim_row.z());
        if (lead_xy > 1e-9) {
          best_sim = Vec3(lead_local_.x() / lead_xy * sim_xy, lead_local_.y() / lead_xy * sim_xy, sim_row.z());
        }
      } else if (shape_.yaw_period > 0.0 && shape_.yaw_period < 2.0 * kPi - 1e-6) {
        const int n_sym = std::max(1, static_cast<int>(std::lround(2.0 * kPi / shape_.yaw_period)));
        for (int k = 0; k < n_sym; ++k) {
          const double a = k * shape_.yaw_period;
          const double ca = std::cos(a), sa = std::sin(a);
          const Vec3 rot(ca * sim_row.x() - sa * sim_row.y(), sa * sim_row.x() + ca * sim_row.y(), sim_row.z());
          const double ek = (rot - lead_local_).norm();
          if (ek < e) {
            e = ek;
            best_sim = rot;
          }
        }
      } else {
        e = (sim_row - lead_local_).norm();
      }
      if (e < lead_mismatch_) {
        lead_mismatch_ = e;
        sim_lead_ = best_sim;
        hole_length_d_ = shape_.leads(r, 6);
      }
    }
    if (!std::isfinite(lead_mismatch_)) {
      throw std::runtime_error("contact robot: the policy file has no " + shape_.name + " lead at " +
                               std::to_string(rc_.clearance_mm) + " mm clearance");
    }
    if (ctl_.hasNetwork() && lead_mismatch_ > rc_.lead_refuse) {
      throw std::runtime_error("contact robot: the robot's lead is " + std::to_string(lead_mismatch_ * 1e3) +
                               " mm from the closest sim lead (> " + std::to_string(rc_.lead_refuse * 1e3) +
                               " mm): not running the policy (rl_io_spec §8)");
    }
    lead_checked_ = true;
    return lead_mismatch_;
  }

  const CycleCommand& cycle(tilt_slide::TiltSlide& tilt, double time, const Vec3& tip, const Mat3& r_ee,
                            const Vec6& twist, const Vec6& wrench) {
    wrench_ring_[ring_i_] = wrench;
    ring_i_ = (ring_i_ + 1) % rc_.wrench_window;
    ring_n_ = std::min(ring_n_ + 1, rc_.wrench_window);
    if (!begun_) {
      searchTick(tilt, time, r_ee, wrench);
      if (tilt.handoffPending()) {
        begin(tilt, time, tip, r_ee, twist, wrench);
      } else {
        cmd_.active = false;
        cmd_.rl_tick = -1;
        cmd_.prim_phase = -1;
        return cmd_;
      }
    }
    if (ended_) {
      const double s = std::max(0.0, 1.0 - (time - t_end_) / rc_.release_time);
      cmd_.active = false;
      cmd_.rl_tick = -1;
      cmd_.prim_phase = -1;
      cmd_.feed_forward = Vec3(s * ff_end_(0), s * ff_end_(1), 0.0);
      return cmd_;
    }
    const auto t0 = std::chrono::steady_clock::now();
    const Vec6 q = pegPose(tip, r_ee, hand_);
    cmd_.depth = ctl_.primitive().handoff().board_top_z - tip(2);
    // per-cycle state checks
    int fault = kNoFault;
    Vec6 mean = Vec6::Zero();
    for (int i = 0; i < ring_n_; ++i) {
      mean += wrench_ring_[i];
    }
    mean /= ring_n_;
    const Handoff& h = ctl_.primitive().handoff();
    const Vec3& origin = ctl_.origin();
    if (!(tip.allFinite() && r_ee.allFinite() && twist.allFinite() && wrench.allFinite())) {
      fault = kFaultNan;
    } else if ((tip.head<2>() - origin.head<2>()).norm() > safety().workspace_xy ||
               tip(2) < h.board_top_z - safety().below_top || tip(2) > origin(2) + safety().above_origin) {
      fault = kFaultWorkspace;
    } else if ((mean.head<3>() - tare_).norm() > rc_.abort_force) {
      fault = kFaultForce;
    } else if (mean.tail<3>().norm() > rc_.abort_torque) {
      fault = kFaultTorque;
    }
    const double wn = (mean.head<3>() - tare_).norm();
    if (wrench_norm_.size() < wrench_norm_.capacity()) {
      wrench_norm_.push_back(static_cast<float>(wn));
    }
    wrench_peak_ = std::max(wrench_peak_, wn);
    if (cmd_.depth >= ctl_.config().clamp_depth) {
      wrench_peak_hold_ = std::max(wrench_peak_hold_, wn);
    }
    if (fault != kNoFault && safety().enabled) {
      end(tilt, time, tip, r_ee, tilt_slide::kFault, fault);
      return cmd_;
    }
    if (fault != kNoFault && cmd_.fault == kNoFault) {
      cmd_.fault = fault;  // record only
    }
    // a policy step on the grid
    if (time - t_handoff_ >= ctl_.k() * ctl_.config().dt - 0.5e-3) {  // half a cycle's tolerance
      if (time - t_handoff_ > ctl_.k() * ctl_.config().dt + 1.5e-3) {
        ++late_steps_;  // a lost cycle (libfranka's period > 1 ms) moved this step
      }
      StepInput in;
      in.q = q;
      in.v = pegVelocity(q, twist);
      in.f_raw = forceSample(wrench.head<3>(), tare_, pegRotation(r_ee, hand_), ctl_.yaw0());
      const double t_phase = ctl_.primitive().tPhase();
      const StepOutput& o = ctl_.step(in);
      const auto t2 = std::chrono::steady_clock::now();
      if (o.done) {
        end(tilt, time, tip, r_ee, o.success ? tilt_slide::kInserted : tilt_slide::kTimeout, kNoFault);
        return cmd_;
      }
      if (static_cast<int>(steps_.size()) < rc_.max_steps) {
        StepRecord r;
        r.out = o;
        r.t = time - t_handoff_;
        r.t_obs_us = us(t0);
        r.t_policy_done_us = us(t2);
        r.t_cmd_applied_us = us(t2);  // inline: this cycle's torque
        r.t_phase = t_phase;
        r.q = q;
        r.v = in.v;
        r.f_raw = in.f_raw;
        r.wrench << wrench.head<3>() - tare_, wrench.tail<3>();
        r.dither_on = o.base.dither_on;
        r.two_stage_on = o.prim_phase == kPress && o.base.soft && ctl_.primitive().config().soft_no_dither;
        steps_.push_back(r);
      }
      if (o.fault != kNoFault) {
        if (safety().enabled) {
          end(tilt, time, tip, r_ee, tilt_slide::kFault, o.fault);  // the faulting command is not applied
          return cmd_;
        }
        if (cmd_.fault == kNoFault) {
          cmd_.fault = o.fault;
        }
      }
      apply(o, time);
    }
    updateSmooth(time);
    return cmd_;
  }

  // The handoff's values, for the header / result (valid after the handoff).
  bool begun() const { return begun_; }
  bool ended() const { return ended_; }
  int outcome() const { return outcome_; }           // tilt_slide::Outcome of the end (kInserted, kTimeout, kFault)
  int endFault() const { return end_fault_; }
  double tHandoff() const { return t_handoff_; }
  double tEnd() const { return t_end_; }
  const Vec3& tare() const { return tare_; }
  const Vec3& forceFiltered() const { return f_filt_; }
  double leadMismatch() const { return lead_mismatch_; }
  const Vec3& leadLocal() const { return lead_local_; }
  const Vec3& simLead() const { return sim_lead_; }
  double holeLengthD() const { return hole_length_d_; }
  const Handoff& handoff() const { return ctl_.primitive().handoff(); }
  const std::vector<StepRecord>& steps() const { return steps_; }
  const ContactController& controller() const { return ctl_; }
  const StepOutput& firstStep() const { return steps_.front().out; }
  // |mean W[:3] - tare| over the window, every episode cycle (N); its peak, and its peak at depth >= the clamp depth.
  const std::vector<float>& wrenchNorm() const { return wrench_norm_; }
  double wrenchPeak() const { return wrench_peak_; }
  double wrenchPeakHold() const { return wrench_peak_hold_; }
  int lateSteps() const { return late_steps_; }
  const RobotConfig& config() const { return rc_; }

 private:
  const SafetyConfig& safety() const { return ctl_.config().safety; }

  double us(std::chrono::steady_clock::time_point t) const {
    return std::chrono::duration<double, std::micro>(t - t_handoff_clock_).count();
  }

  // ψ_y: the ZYX yaw of the commanded P rotation without its tilt (rl_io_spec §2), with the injected yaw offset.
  double yawTarget(const tilt_slide::TiltSlide& tilt) const {
    return eulerZyx(tilt.untiltedTarget() * hand_.transpose())(0) + rc_.hole_yaw_offset;
  }

  // The force EMA on its 66 ms grid from each line's 3-axis tare (rl_io_spec §2-§3; S2's reallog_obs.py: from 0).
  void searchTick(const tilt_slide::TiltSlide& tilt, double time, const Mat3& r_ee, const Vec6& wrench) {
    if (!tilt.tare3Done()) {
      return;
    }
    if (tilt.tare3s() != tare_count_) {  // a new line's tare: the grid restarts
      tare_count_ = tilt.tare3s();
      tare_ = tilt.tare3();
      f_filt_.setZero();
      t_grid_ = time;
    }
    if (time >= t_grid_ - 1e-9 && !tilt.handoffPending()) {
      const Vec3 f = forceSample(wrench.head<3>(), tare_, pegRotation(r_ee, hand_), yawTarget(tilt));
      f_filt_ = ctl_.config().force_ema * f + (1.0 - ctl_.config().force_ema) * f_filt_;
      t_grid_ += ctl_.config().dt;
    }
  }

  void begin(tilt_slide::TiltSlide& tilt, double time, const Vec3& tip, const Mat3& r_ee, const Vec6& twist,
             const Vec6& wrench) {
    (void)twist;
    if (!lead_checked_) {
      checkLead(tilt);
    }
    if (!tilt.tare3Done()) {
      throw std::runtime_error("contact robot: the handoff before a 3-axis tare");
    }
    const tilt_slide::Command& hc = tilt.handoffCommand();
    Handoff h;
    h.d = tilt.slideDir().head<2>().normalized();
    const Vec2 centre = tilt.expectedHole().head<2>();
    h.centre = centre + rc_.hole_offset;
    h.lead_local = lead_local_;
    const Vec2 g = tilt.planeSlope();
    h.plane = Plane{tilt.planeHeight(Vec2::Zero()), g};
    h.board_top_z = tilt.planeHeight(centre);
    h.tilt0 = tilt.tiltTarget();
    h.yaw = yawTarget(tilt);
    // the search's lead target along d, from the (un-offset) believed centre: the sim's banked push_along
    const Mat3 r_p_cmd = pegRotation(hc.rotation_d, hand_);
    h.push_along = ((hc.p_d + r_p_cmd * lead_local_).head<2>() - centre).dot(h.d);
    h.hole_length_d = hole_length_d_;
    const Vec6 q = pegPose(tip, r_ee, hand_);
    // the handoff tick's EMA update (the grid restarts here)
    const Vec3 f = forceSample(wrench.head<3>(), tare_, pegRotation(r_ee, hand_), h.yaw);
    f_filt_ = ctl_.config().force_ema * f + (1.0 - ctl_.config().force_ema) * f_filt_;
    const Vec6 prev_cmd = pegPose(hc.p_d, hc.rotation_d, hand_);
    // the search's feed-forward as the sim's force: its press (beyond the bias press) along -z
    const Vec3 prev_ff(0.0, 0.0, -(hc.force - tilt.biasPress()));
    ctl_.begin(h, q, f_filt_, &prev_cmd, &prev_ff);
    p_from_ = p_to_ = hc.p_d;
    q_from_ = q_to_ = Eigen::Quaterniond(hc.rotation_d).normalized();
    k_from_ = k_to_ = rc_.stiffness;
    ff_from_ = ff_to_ = prev_ff;
    t_step_ = time;
    t_handoff_ = time;
    t_handoff_clock_ = std::chrono::steady_clock::now();
    begun_ = true;
    cmd_.fault = kNoFault;
  }

  void apply(const StepOutput& o, double time) {
    if (cmd_.active) {
      p_from_ = cmd_.p_d;
      q_from_ = Eigen::Quaterniond(cmd_.rotation_d).normalized();
      k_from_ = cmd_.stiffness;
      ff_from_ = cmd_.feed_forward;
    }
    p_to_ = o.ctrl.head<3>();
    const Mat3 rot_to = rotations(o.cmd_yaw, o.ctrl(4), o.ctrl(5)) * hand_;
    q_to_ = Eigen::Quaterniond(rot_to).normalized();
    if (q_from_.coeffs().dot(q_to_.coeffs()) < 0.0) {
      q_to_.coeffs() = -q_to_.coeffs();
    }
    k_to_ = rc_.stiffness.cwiseProduct(o.factor);
    ff_to_ = o.force;
    t_step_ = time;
    cmd_.active = true;
    cmd_.rl_tick = o.k;
    cmd_.prim_phase = o.prim_phase;
    if (rc_.cmd_smooth_s <= 0.0) {
      cmd_.p_d = p_to_;
      cmd_.rotation_d = rot_to;
      cmd_.stiffness = k_to_;
      cmd_.feed_forward = ff_to_;
    } else {
      updateSmooth(time);
    }
  }

  void updateSmooth(double time) {
    if (!cmd_.active || rc_.cmd_smooth_s <= 0.0) {
      return;
    }
    const double s = std::clamp((time - t_step_) / rc_.cmd_smooth_s, 0.0, 1.0);
    cmd_.p_d = p_from_ + s * (p_to_ - p_from_);
    cmd_.rotation_d = s >= 1.0 ? q_to_.toRotationMatrix() : q_from_.slerp(s, q_to_).toRotationMatrix();
    cmd_.stiffness = k_from_ + s * (k_to_ - k_from_);
    cmd_.feed_forward = ff_from_ + s * (ff_to_ - ff_from_);
  }

  void end(tilt_slide::TiltSlide& tilt, double time, const Vec3& tip, const Mat3& r_ee, tilt_slide::Outcome outcome,
           int fault) {
    const double press = cmd_.active ? std::max(0.0, -cmd_.feed_forward(2)) : 0.0;
    ff_end_ = cmd_.active ? cmd_.feed_forward : Vec3::Zero();
    tilt.endContact(outcome, tip, r_ee, press, rc_.handback_on_timeout && outcome == tilt_slide::kTimeout);
    ctl_.abort();
    ended_ = true;
    outcome_ = outcome;
    end_fault_ = fault;
    if (fault != kNoFault) {
      cmd_.fault = fault;
    }
    t_end_ = time;
    cmd_.active = false;
    cmd_.rl_tick = -1;
    cmd_.prim_phase = -1;
    cmd_.feed_forward = Vec3(ff_end_(0), ff_end_(1), 0.0);
  }

  RobotConfig rc_;
  ShapeInfo shape_;
  Mat3 hand_;
  ContactController ctl_;
  CycleCommand cmd_;
  std::vector<StepRecord> steps_;
  std::vector<Vec6> wrench_ring_;
  std::vector<float> wrench_norm_;
  double wrench_peak_ = 0.0, wrench_peak_hold_ = 0.0;
  int late_steps_ = 0;
  int ring_i_ = 0, ring_n_ = 0;
  Vec3 lead_local_ = Vec3::Zero(), sim_lead_ = Vec3::Zero();
  double lead_mismatch_ = kInf, hole_length_d_ = 0.0;
  bool lead_checked_ = false;
  Vec3 tare_ = Vec3::Zero(), f_filt_ = Vec3::Zero();
  int tare_count_ = 0;
  double t_grid_ = 0.0;
  bool begun_ = false, ended_ = false;
  int outcome_ = tilt_slide::kRunning, end_fault_ = kNoFault;
  double t_handoff_ = 0.0, t_end_ = 0.0;
  std::chrono::steady_clock::time_point t_handoff_clock_{};
  Vec3 ff_end_ = Vec3::Zero();
  Vec3 p_from_ = Vec3::Zero(), p_to_ = Vec3::Zero();
  Eigen::Quaterniond q_from_ = Eigen::Quaterniond::Identity(), q_to_ = Eigen::Quaterniond::Identity();
  Vec6 k_from_ = Vec6::Zero(), k_to_ = Vec6::Zero();
  Vec3 ff_from_ = Vec3::Zero(), ff_to_ = Vec3::Zero();
  double t_step_ = 0.0;
};

}  // namespace contact
