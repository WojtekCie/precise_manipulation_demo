// The contact episode's controller, one 66 ms policy step at a time (docs/rl_io_spec.md v2 §2-§7, §9):
// observation builder (36), network (policy.h; none = the zero residual: B3d / B1-2stage), the action pipeline (clip,
// FK, hold clamp), the primitive (contact_primitive.h), the residual with the stiffness slew, the yaw-lead clip, the
// success / timeout bookkeeping and the safety envelope's state checks.
//
// It works in the sim's representation (the robot frame R; q = tip xyz + ZYX angles of the peg frame P, v = tip
// velocity + Euler rates, f = the force sample in the sensor's axes), so the same code runs in the SIL (robot_session/
// sil, driven by the Python sim) and on the robot (contact_robot.h converts the robot's state and command).
// No allocation in step() once constructed.

#pragma once

#include <array>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>

#include "contact_math.h"
#include "contact_primitive.h"
#include "policy.h"

namespace contact {

enum Fault { kNoFault = 0, kFaultWorkspace = 1, kFaultForce = 2, kFaultTorque = 3, kFaultJump = 4, kFaultNan = 5,
             kFaultSpeed = 6 };

inline const char* faultName(int fault) {
  static const char* names[] = {"none", "workspace", "force", "torque", "jump", "nan", "speed"};
  return fault >= 0 && fault <= 6 ? names[fault] : "unknown";
}

// rl_io_spec §9 (the command and state checks; the wrench and speed limits are the robot adapter's).
struct SafetyConfig {
  bool enabled = true;           // false: record only (SIL)
  double workspace_xy = 0.020;   // m from the handoff origin
  double below_top = 0.030;      // m below board_top_z (SIL: the unclamped hold went past 20 mm)
  double above_origin = 0.010;   // m above the handoff origin
  double max_jump_p = 0.015;     // m per step (SIL: 10.8 mm seen in a nominal episode)
  double max_jump_tilt = deg(8.0);
  double max_jump_yaw = deg(3.0);
  double max_jump_ff = 25.0;     // N
};

struct ControllerConfig {
  double dt = 0.066;
  Vec3 offset = Vec3(0.003, 0.003, 0.002);
  double yaw_range = deg(0.6);
  double tilt_range = deg(2.5);
  Vec3 k_low = Vec3(0.2, 0.3, 0.25);
  Vec3 stiffness_init = Vec3(0.75, 0.75, 0.75);
  double stiffness_tau = 0.2;
  double press = 6.0;
  double press_max = 14.0;
  double force_ema = 0.25;
  double max_yaw_torque = 2.5;
  double k_yaw = 30.0;                  // Nm/rad (robot; the sim's episode value in SIL)
  Vec3 k_nominal = Vec3(3000.0, 3000.0, 2000.0);  // for the logged commanded force
  bool fixed_impedance = false;         // FK: multipliers 1
  bool hold_clamp = false;
  double clamp_depth = 0.0145;
  double success_depth = 0.0145;
  int success_steps = 8;                // ceil(0.5 / 0.066)
  int timeout_steps = 212;              // round(14 / 0.066)
  double yaw_period = 0.0;
  PrimitiveConfig prim;
  SafetyConfig safety;

  void check() const {
    if (!(dt > 0.0) || !(stiffness_tau > 0.0) || (k_low.array() <= 0.0).any() || (k_low.array() > 1.0).any() ||
        !(k_yaw > 0.0) || success_steps < 1 || timeout_steps < 1 || std::abs(prim.dt - dt) > 1e-12) {
      throw std::runtime_error("contact controller: invalid ControllerConfig");
    }
  }
};

// From the policy file (the training run's constants) for a shape; the caller may then override runtime flags.
inline ControllerConfig configFromPolicy(const PolicyFile& f, const std::string& shape) {
  ControllerConfig c;
  c.dt = f.get("policy_dt");
  c.offset = f.get("offset", 1, 3).row(0).transpose();
  c.yaw_range = f.get("yaw_range");
  c.tilt_range = f.get("tilt_range");
  c.k_low = f.get("k_low", 1, 3).row(0).transpose();
  c.stiffness_init = f.get("stiffness_init", 1, 3).row(0).transpose();
  c.stiffness_tau = f.get("stiffness_tau");
  c.press = f.get("press");
  c.press_max = f.get("press_max");
  c.force_ema = f.get("force_ema");
  c.max_yaw_torque = f.get("max_yaw_torque");
  c.fixed_impedance = f.get("fixed_impedance") != 0.0;
  c.hold_clamp = f.get("hold_clamp") != 0.0;
  c.success_depth = c.clamp_depth = f.get("success_depth");
  c.success_steps = static_cast<int>(std::ceil(f.get("success_hold_s") / c.dt - 1e-9));
  c.timeout_steps = static_cast<int>(std::lround(f.get("timeout_s") / c.dt));
  const ShapeInfo& s = f.shape(shape);
  c.yaw_period = s.yaw_period;
  PrimitiveConfig& p = c.prim;
  p.dt = c.dt;
  const Eigen::MatrixXd& k = f.get("stiffness_nominal", 1, 6);
  p.k_lateral = k(0, 0);
  p.k_z = k(0, 2);
  c.k_nominal = Vec3(k(0, 0), k(0, 1), k(0, 2));
  c.k_yaw = k(0, 5);
  const std::array<std::pair<const char*, double*>, 32> fields{{
      {"funnel_speed", &p.funnel_speed}, {"max_push", &p.max_push}, {"funnel_force", &p.funnel_force},
      {"stall_speed", &p.stall_speed}, {"stall_window", &p.stall_window}, {"stall_s", &p.stall_s},
      {"funnel_s", &p.funnel_s}, {"upright_rate", &p.upright_rate}, {"push", &p.push}, {"press", &p.press},
      {"feed_forward", &p.feed_forward}, {"press_max_speed", &p.press_max_speed}, {"press_force", &p.press_force},
      {"press_max_speed_hold", &p.press_max_speed_hold}, {"press_stop_depth", &p.press_stop_depth},
      {"push_max_speed", &p.push_max_speed}, {"press_lateral", &p.press_lateral},
      {"press_vertical", &p.press_vertical}, {"press_tilt", &p.press_tilt}, {"soft_depth", &p.soft_depth},
      {"soft_lateral", &p.soft_lateral}, {"soft_tilt", &p.soft_tilt}, {"tilt_gain", &p.tilt_gain},
      {"tilt_deadband", &p.tilt_deadband}, {"tilt_limit", &p.tilt_limit},
      {"tilt_freeze_speed", &p.tilt_freeze_speed}, {"dither_yaw", &p.dither_yaw}, {"dither_tilt", &p.dither_tilt},
      {"dither_xy", &p.dither_xy}, {"dither_hz", &p.dither_hz}, {"soft_no_dither", nullptr},
      {"travel_cap_holes", nullptr}}};
  for (const auto& field : fields) {
    if (field.second != nullptr) {
      *field.second = f.get(std::string("prim_") + field.first);
    }
  }
  p.soft_no_dither = f.has("prim_soft_no_dither") && f.get("prim_soft_no_dither") != 0.0;
  p.travel_cap_holes = s.travel_cap_holes > 0.0 ? s.travel_cap_holes : kInf;
  c.check();
  p.check();
  return c;
}

// What the observation needs from the handoff (rl_io_spec §2-§3), fixed for the episode.
struct ObsFrame {
  Vec3 origin = Vec3::Zero();      // the tip at the handoff
  double yaw0 = 0.0;
  Vec2 d = Vec2(1.0, 0.0), across = Vec2(0.0, 1.0);
  Vec2 level = Vec2::Zero();       // (pitch, roll) of the probed plane at the handoff's measured yaw
  Plane plane;
  Vec3 lead_local = Vec3::Zero();  // P
  double yaw_period = 0.0;

  Vec3 toD(const Vec3& x) const { return Vec3(x.head<2>().dot(d), x.head<2>().dot(across), x(2)); }
  Vec3 rotD(double yaw, double pitch, double roll, double yaw_part) const {
    const Vec2 w = wFromAngles(yaw, pitch, roll);
    return Vec3(w.dot(across), w.dot(d), yaw_part);
  }
};

// The sim's observation noise (SIL only; zero on the robot).
struct ObsNoise {
  Vec3 pos = Vec3::Zero();
  double lead = 0.0, tip = 0.0, yaw = 0.0;
};

// ContactVecEnv.observations (rl_io_spec §3), before the normaliser. phase: the primitive's (0 funnel, 1 upright,
// 2 press); last_ctrl: the previous step's command before the yaw-lead clip (q at the handoff). lead_h / tip_h: m,
// optional outputs.
inline void buildObservation(const ObsFrame& f, const Vec6& q, const Vec6& v, const Vec3& f_filt, const Vec6& last_ctrl,
                             int phase, const VecAct& prev_action, const ObsNoise& noise, VecObs& x,
                             double* lead_h_out = nullptr, double* tip_h_out = nullptr) {
  const Vec3 pos = f.toD(q.head<3>() - f.origin + noise.pos);
  const Vec3 lp = q.head<3>() + rotations(q.tail<3>()) * f.lead_local;
  const double lead_h = lp(2) - f.plane.height(lp.head<2>()) + noise.lead;
  const double tip_h = q(2) - f.plane.height(q.head<2>()) + noise.tip;
  const Vec3 tilt = f.rotD(q(3), q(4) - f.level(0), q(5) - f.level(1), 0.0);
  const double yaw = symmetricYaw(wrapAngle(q(3) - f.yaw0), f.yaw_period) + noise.yaw;
  const Vec3 lin = f.toD(v.head<3>());
  const Vec3 ang = f.rotD(q(3), v(4), v(5), v(3));
  const Vec3 lag = f.toD(last_ctrl.head<3>() - q.head<3>());
  const Vec3 rot_lag = f.rotD(q(3), last_ctrl(4) - q(4), last_ctrl(5) - q(5), wrapAngle(last_ctrl(3) - q(3)));
  const Vec3 force = f.toD(f_filt);
  x.segment<3>(0) = pos * 100.0;
  x(3) = std::tanh(lead_h / 3.0e-4);
  x(4) = tip_h * 100.0;
  x.segment<2>(5) = tilt.head<2>();
  x(7) = yaw;
  x.segment<3>(8) = lin * 100.0;
  x.segment<3>(11) = ang;
  x.segment<3>(14) = lag * 100.0;
  x.segment<3>(17) = rot_lag;
  x.segment<3>(20) = force * 0.1;
  x.segment<3>(23).setZero();
  x(23 + phase) = 1.0;
  x.segment<10>(26) = prev_action;
  if (lead_h_out) {
    *lead_h_out = lead_h;
  }
  if (tip_h_out) {
    *tip_h_out = tip_h;
  }
}

struct StepInput {
  Vec6 q = Vec6::Zero();      // P pose in R (tip xyz, ZYX yaw pitch roll)
  Vec6 v = Vec6::Zero();      // tip velocity, Euler rates (yaw, pitch, roll)
  Vec3 f_raw = Vec3::Zero();  // the force sample (sensor axes); enters the EMA on steps k >= 1
  // The sim's observation noise (SIL only; the robot adds none): position (3) on obs 0-2, lead / tip height, yaw.
  Vec3 noise_pos = Vec3::Zero();
  double noise_lead = 0.0, noise_tip = 0.0, noise_yaw = 0.0;
  double depth = std::numeric_limits<double>::quiet_NaN();  // NaN: board_top_z - q z (the sim's true depth in SIL)
};

struct StepOutput {
  int k = 0;                  // this step
  bool done = false;          // the episode ended before this step (no new command)
  bool success = false, timeout = false;
  int fault = kNoFault;
  int prim_phase = kFunnel;   // the phase this step's primitive ran
  VecObs obs = VecObs::Zero();
  VecAct y = VecAct::Zero();  // network output (raw)
  VecAct a = VecAct::Zero();  // applied action (the next prev_action)
  bool clamped = false;
  PrimitiveOutput base;
  Vec6 ctrl = Vec6::Zero();   // after the residual (= last_ctrl)
  double cmd_yaw = 0.0;       // ctrl yaw after the yaw-lead clip (the commanded yaw)
  Vec3 force = Vec3::Zero();
  Vec6 factor = Vec6::Ones();
  Vec3 k_mult = Vec3::Ones();
  Vec3 f_filt = Vec3::Zero();
  double depth = 0.0, depth_prev = -kInf;
  double lead_h = 0.0, tip_h = 0.0;
  double cmd_force = 0.0;
  double jump_p = 0.0, jump_tilt = 0.0, jump_yaw = 0.0, jump_ff = 0.0;
};

class ContactController {
 public:
  // net == nullptr: the zero residual (B3d; B1-2stage with prim.soft_* set): a = (0 x 6, 1, 1, 1, 0).
  ContactController(const ControllerConfig& c, std::shared_ptr<const Network> net)
      : c_(c), net_(std::move(net)), prim_(c.prim) {
    c_.check();
    if (net_) {
      state_ = net_->newState();
    }
    if (net_ && c_.prim.soft_no_dither) {
      throw std::runtime_error("contact controller: B1-2stage (soft_no_dither) is a zero-residual baseline only");
    }
  }

  // t = 0 (rl_io_spec §2). q: the handoff state; f_filt: the force EMA's state (the sim's banked one; the robot's
  // after its handoff update). prev_cmd / prev_ff: the search's last command (P pose, force), for the first step's
  // jump check (nullptr: none).
  void begin(const Handoff& h, const Vec6& q, const Vec3& f_filt, const Vec6* prev_cmd = nullptr,
             const Vec3* prev_ff = nullptr) {
    prim_.begin(h, q);
    origin_ = q.head<3>();
    yaw0_ = h.yaw;
    d_ = h.d;
    across_ = Vec2(-h.d(1), h.d(0));
    frame_ = ObsFrame{origin_, yaw0_, d_, across_, prim_.level(), h.plane, h.lead_local, c_.yaw_period};
    f_filt_ = f_filt;
    if (net_) {
      Network::reset(state_);
    }
    prev_action_.setZero();
    prev_action_.segment<3>(6) = c_.fixed_impedance ? Vec3::Ones() : c_.stiffness_init;
    k_mult_.setOnes();
    last_ctrl_ = q;
    k_ = 0;
    held_ = 0;
    done_ = false;
    has_prev_cmd_ = prev_cmd != nullptr;
    if (has_prev_cmd_) {
      prev_cmd_ = *prev_cmd;
      prev_ff_ = prev_ff != nullptr ? *prev_ff : Vec3::Zero();
    }
    begun_ = true;
  }

  const StepOutput& step(const StepInput& in) {
    if (!begun_) {
      throw std::runtime_error("contact controller: step() before begin()");
    }
    StepOutput& o = out_;
    o = StepOutput();
    o.k = k_;
    const Vec6& q = in.q;
    const Vec6& v = in.v;
    o.depth = std::isnan(in.depth) ? prim_.handoff().board_top_z - q(2) : in.depth;
    o.depth_prev = k_ >= 1 ? o.depth : -kInf;
    if (k_ >= 1) {
      f_filt_ = c_.force_ema * in.f_raw + (1.0 - c_.force_ema) * f_filt_;
      held_ = o.depth >= c_.success_depth ? held_ + 1 : 0;
    }
    o.f_filt = f_filt_;
    if (!(q.allFinite() && v.allFinite() && f_filt_.allFinite())) {
      return finish(o, kFaultNan);
    }
    if (done_ || held_ >= c_.success_steps || k_ >= c_.timeout_steps) {
      o.done = true;
      o.success = held_ >= c_.success_steps;
      o.timeout = !o.success && k_ >= c_.timeout_steps;
      done_ = true;
      o.k_mult = k_mult_;
      return o;
    }
    o.prim_phase = prim_.phase();
    observe(in, o);
    // the action
    if (net_) {
      net_->act(o.obs, state_, o.y);
    } else {
      o.y.setZero();
      o.y.segment<3>(6).setOnes();
    }
    VecAct a = o.y.cwiseMax(-1.0).cwiseMin(1.0);
    if (c_.fixed_impedance) {
      a.segment<3>(6).setOnes();
    }
    if (c_.hold_clamp && o.depth_prev >= c_.clamp_depth) {
      o.clamped = a(2) < 0.0 || a(9) > 0.0;
      a(2) = std::max(a(2), 0.0);
      a(9) = std::min(a(9), 0.0);
    }
    if (c_.prim.funnel_hold_across && o.prim_phase == kFunnel) {
      a(0) = std::min(a(0), 0.0);
      a(1) = 0.0;
      a(2) = std::min(a(2), 0.0);
      a(9) = std::max(a(9), 0.0);
    }
    o.a = a;
    // the primitive and the residual
    o.base = prim_.control(q, v);
    Vec6 ctrl = o.base.ctrl;
    Vec3 force = o.base.force;
    Vec6 factor = o.base.factor;
    const Vec3 off = a.head<3>().cwiseProduct(c_.offset);
    ctrl.head<2>() += off(0) * d_ + off(1) * across_;
    ctrl(2) += off(2);
    ctrl(3) += a(3) * c_.yaw_range;
    const Vec2 w = (a(4) * across_ + a(5) * d_) * c_.tilt_range;
    ctrl.segment<2>(4) += anglesFromW(ctrl(3), w);
    const double alpha = 1.0 - std::exp(-c_.dt / c_.stiffness_tau);
    for (int i = 0; i < 3; ++i) {
      const double target = std::pow(c_.k_low(i), (1.0 - a(6 + i)) / 2.0);
      k_mult_(i) = std::exp(std::log(k_mult_(i)) + alpha * (std::log(target) - std::log(k_mult_(i))));
      k_mult_(i) = std::clamp(k_mult_(i), c_.k_low(i), 1.0);
    }
    factor(0) *= k_mult_(0);
    factor(1) *= k_mult_(0);
    factor(2) *= k_mult_(1);
    factor(3) *= k_mult_(2);
    factor(4) *= k_mult_(2);
    const double press = std::clamp(-force(2) + a(9) * c_.press, 0.0, c_.press_max);
    force(2) = -press;
    last_ctrl_ = ctrl;
    const double lead = c_.max_yaw_torque / (c_.k_yaw * factor(5));
    o.cmd_yaw = q(3) + std::clamp(wrapAngle(ctrl(3) - q(3)), -lead, lead);
    o.ctrl = ctrl;
    o.force = force;
    o.factor = factor;
    o.k_mult = k_mult_;
    prev_action_ = a;
    o.cmd_force = (c_.k_nominal.cwiseProduct(factor.head<3>()).cwiseProduct(ctrl.head<3>() - q.head<3>()) + force).norm();
    // safety: the command's jumps against the previous one, the workspace, finite values
    Vec6 cmd = ctrl;
    cmd(3) = o.cmd_yaw;
    if (has_prev_cmd_) {
      o.jump_p = (cmd.head<3>() - prev_cmd_.head<3>()).norm();
      const Vec3 z1 = rotations(prev_cmd_.tail<3>()).col(2), z2 = rotations(cmd.tail<3>()).col(2);
      o.jump_tilt = std::acos(std::clamp(z1.dot(z2), -1.0, 1.0));
      o.jump_yaw = std::abs(wrapAngle(cmd(3) - prev_cmd_(3)));
      o.jump_ff = (force - prev_ff_).norm();
    }
    prev_cmd_ = cmd;
    prev_ff_ = force;
    has_prev_cmd_ = true;
    ++k_;
    int fault = kNoFault;
    if (!(o.obs.allFinite() && o.y.allFinite() && ctrl.allFinite() && force.allFinite() && factor.allFinite() &&
          (!net_ || (state_.h.allFinite() && state_.c.allFinite())))) {
      fault = kFaultNan;
    } else if ((q.head<2>() - origin_.head<2>()).norm() > c_.safety.workspace_xy ||
               q(2) < prim_.handoff().board_top_z - c_.safety.below_top || q(2) > origin_(2) + c_.safety.above_origin) {
      fault = kFaultWorkspace;
    } else if (o.jump_p > c_.safety.max_jump_p || o.jump_tilt > c_.safety.max_jump_tilt ||
               o.jump_yaw > c_.safety.max_jump_yaw || o.jump_ff > c_.safety.max_jump_ff) {
      fault = kFaultJump;
    }
    return finish(o, fault);
  }

  int k() const { return k_; }
  bool done() const { return done_; }
  const Primitive& primitive() const { return prim_; }
  const ControllerConfig& config() const { return c_; }
  const VecAct& prevAction() const { return prev_action_; }
  const Vec6& lastCtrl() const { return last_ctrl_; }
  const Vec3& origin() const { return origin_; }
  double yaw0() const { return yaw0_; }
  bool hasNetwork() const { return net_ != nullptr; }
  void abort() { done_ = true; }

 private:
  const StepOutput& finish(StepOutput& o, int fault) {
    o.fault = fault;
    if (fault != kNoFault && c_.safety.enabled) {
      done_ = true;
    }
    return o;
  }

  void observe(const StepInput& in, StepOutput& o) const {
    const ObsNoise noise{in.noise_pos, in.noise_lead, in.noise_tip, in.noise_yaw};
    buildObservation(frame_, in.q, in.v, f_filt_, last_ctrl_, prim_.phase(), prev_action_, noise, o.obs, &o.lead_h,
                     &o.tip_h);
  }

  ControllerConfig c_;
  std::shared_ptr<const Network> net_;
  Network::State state_;
  Primitive prim_;
  Vec3 origin_ = Vec3::Zero();
  double yaw0_ = 0.0;
  Vec2 d_ = Vec2(1.0, 0.0), across_ = Vec2(0.0, 1.0);
  Vec3 f_filt_ = Vec3::Zero();
  VecAct prev_action_ = VecAct::Zero();
  Vec3 k_mult_ = Vec3::Ones();
  Vec6 last_ctrl_ = Vec6::Zero();
  Vec6 prev_cmd_ = Vec6::Zero();
  Vec3 prev_ff_ = Vec3::Zero();
  bool has_prev_cmd_ = false;
  int k_ = 0;
  int held_ = 0;
  bool done_ = false;
  bool begun_ = false;
  ObsFrame frame_;
  StepOutput out_;
};

}  // namespace contact
