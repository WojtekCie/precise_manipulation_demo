// peg_search's contact episode (D3): its runtime flags (docs/rl_io_spec.md v2 §4-§9; flags, not recompiles), the
// policy file, the episode's controller (contact_robot.h) and the trial directory (docs/trial_log_schema.md v1:
// header.json, policy_15hz.csv, result.json; peg_search writes state_1khz.csv with ContactSample's columns appended).
// Every flag's value as used is in header.json with the policy file's, checkpoint's, binary's and sources' sha256.

#pragma once

#include <sys/stat.h>
#include <sys/types.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <iterator>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "contact_robot.h"

#ifndef CONTACT_SOURCE_DIR
#define CONTACT_SOURCE_DIR ""
#endif

namespace contact {

// ---- sha256 (FIPS 180-4), for the provenance hashes ----
inline std::string sha256(const std::string& data) {
  static const uint32_t k[64] = {
      0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98,
      0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786,
      0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8,
      0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
      0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819,
      0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a,
      0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
      0xc67178f2};
  uint32_t h[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
  std::string m = data;
  const uint64_t bits = static_cast<uint64_t>(data.size()) * 8;
  m.push_back(static_cast<char>(0x80));
  while (m.size() % 64 != 56) {
    m.push_back(0);
  }
  for (int i = 7; i >= 0; --i) {
    m.push_back(static_cast<char>((bits >> (8 * i)) & 0xff));
  }
  auto rotr = [](uint32_t x, int n) { return (x >> n) | (x << (32 - n)); };
  for (size_t off = 0; off < m.size(); off += 64) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
      w[i] = (static_cast<uint32_t>(static_cast<unsigned char>(m[off + 4 * i])) << 24) |
             (static_cast<uint32_t>(static_cast<unsigned char>(m[off + 4 * i + 1])) << 16) |
             (static_cast<uint32_t>(static_cast<unsigned char>(m[off + 4 * i + 2])) << 8) |
             static_cast<uint32_t>(static_cast<unsigned char>(m[off + 4 * i + 3]));
    }
    for (int i = 16; i < 64; ++i) {
      const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
      const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
    for (int i = 0; i < 64; ++i) {
      const uint32_t t1 = hh + (rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)) + ((e & f) ^ (~e & g)) + k[i] + w[i];
      const uint32_t t2 = (rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
      hh = g;
      g = f;
      f = e;
      e = d + t1;
      d = c;
      c = b;
      b = a;
      a = t1 + t2;
    }
    h[0] += a, h[1] += b, h[2] += c, h[3] += d, h[4] += e, h[5] += f, h[6] += g, h[7] += hh;
  }
  std::ostringstream out;
  for (uint32_t v : h) {
    out << std::hex << std::setw(8) << std::setfill('0') << v;
  }
  return out.str();
}

inline std::string readFile(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) {
    return std::string();
  }
  return std::string(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
}

inline std::string fileSha256(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  return f ? sha256(readFile(path)) : std::string();
}

// The controller sources (*.h, *.cpp, CMakeLists.txt of CONTACT_SOURCE_DIR, sorted by name, concatenated).
inline std::string sourceSha256(std::vector<std::string>* names = nullptr) {
  const std::string dir = CONTACT_SOURCE_DIR;
  if (dir.empty()) {
    return std::string();
  }
  std::vector<std::string> files;
  FILE* ls = popen(("ls -1 '" + dir + "' 2>/dev/null").c_str(), "r");
  if (!ls) {
    return std::string();
  }
  char buf[512];
  while (fgets(buf, sizeof(buf), ls)) {
    std::string n(buf);
    n.erase(n.find_last_not_of("\r\n") + 1);
    const auto ends = [&](const std::string& s) { return n.size() >= s.size() && n.compare(n.size() - s.size(), s.size(), s) == 0; };
    if (ends(".h") || ends(".cpp") || n == "CMakeLists.txt") {
      files.push_back(n);
    }
  }
  pclose(ls);
  std::sort(files.begin(), files.end());
  std::string all;
  for (const std::string& n : files) {
    all += readFile(dir + "/" + n);
  }
  if (names) {
    *names = files;
  }
  return sha256(all);
}

inline std::string shellLine(const std::string& cmd) {
  FILE* p = popen(cmd.c_str(), "r");
  if (!p) {
    return std::string();
  }
  char buf[256];
  std::string out;
  while (fgets(buf, sizeof(buf), p)) {
    out += buf;
  }
  pclose(p);
  out.erase(out.find_last_not_of("\r\n ") + 1);
  return out;
}

inline std::string jStr(const std::string& text) {
  std::string out = "\"";
  for (char ch : text) {
    if (ch == '"' || ch == '\\') {
      out += '\\';
      out += ch;
    } else if (ch == '\n') {
      out += "\\n";
    } else if (static_cast<unsigned char>(ch) >= 0x20) {
      out += ch;
    }
  }
  return out + "\"";
}

inline std::string jNum(double v) {
  if (!std::isfinite(v)) {
    return "null";
  }
  std::ostringstream out;
  out.precision(10);
  out << v;
  return out.str();
}

template <class V>
std::string jVec(const V& v) {
  std::string out = "[";
  for (int i = 0; i < static_cast<int>(v.size()); ++i) {
    out += (i ? ", " : "") + jNum(v[i]);
  }
  return out + "]";
}

inline std::string nowIso() {
  const std::time_t t = std::time(nullptr);
  std::tm tm{};
  localtime_r(&t, &tm);
  char buf[64];
  std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%S%z", &tm);
  return buf;
}

// The appended state_1khz.csv columns (trial_log_schema §3), one per 1 ms cycle.
struct ContactSample {
  int rl_tick = -1;
  int prim_phase = -1;
  std::array<double, 6> k_d{};
  std::array<double, 3> ff{};
  std::array<double, 6> twist_d{};
  double depth = std::numeric_limits<double>::quiet_NaN();
  int fault = 0;
  double compute_us = 0.0;
};

inline const char* kContactColumns =
    ",rl_tick,prim_phase,k_d_0,k_d_1,k_d_2,k_d_3,k_d_4,k_d_5,ff_0,ff_1,ff_2,twist_d_0,twist_d_1,twist_d_2,twist_d_3,"
    "twist_d_4,twist_d_5,depth,fault,compute_us";

inline void writeContactColumns(std::ostream& out, const ContactSample& c) {
  out << "," << c.rl_tick << "," << c.prim_phase;
  for (double v : c.k_d) out << "," << v;
  for (double v : c.ff) out << "," << v;
  for (double v : c.twist_d) out << "," << v;
  out << "," << c.depth << "," << c.fault << "," << c.compute_us;
}

struct TrialOptions {
  std::string mode;                  // --contact-mode b3d | b1_2stage | rl (empty: tilt_slide's own funnel / hold)
  std::string policy_file;           // --contact-policy: policy_v3 (the constants, the shape table; rl: the network)
  std::string shape;                 // --contact-shape
  double clearance_mm = std::numeric_limits<double>::quiet_NaN();  // --clearance-mm (peg_search's)
  int stiffness_mod = -1;            // --enable-stiffness-mod 0 | 1 (-1: the policy file's; VI 1, FK 0)
  int hold_clamp = 1;                // --hold-clamp 0 | 1
  int funnel_hold_across = 0;        // --funnel-hold-across 0 | 1
  double funnel_max_push = std::numeric_limits<double>::quiet_NaN();        // --funnel-max-push N (NaN: policy's)
  double funnel_force = std::numeric_limits<double>::quiet_NaN();           // --funnel-force N (NaN: policy's)
  double funnel_speed = std::numeric_limits<double>::quiet_NaN();           // --funnel-speed m/s (NaN: policy's)
  double funnel_stall_fraction = std::numeric_limits<double>::quiet_NaN();  // --funnel-stall-fraction (NaN: 0)
  double funnel_stall_s = std::numeric_limits<double>::quiet_NaN();         // --funnel-stall-s s (NaN: policy's)
  double clamp_depth = 0.0145;       // --clamp-depth m
  double abort_force = 60.0;         // --abort-force N
  double abort_torque = 5.0;         // --abort-torque Nm
  double cmd_smooth_ms = 0.0;        // --cmd-smooth-ms ms (0: ZOH step)
  int wrench_window_ms = 10;         // --wrench-window-ms cycles (1 kHz ms)
  double dither_tilt_deg = std::numeric_limits<double>::quiet_NaN();  // --dither-tilt-deg (NaN: the policy file's)
  double dither_hz = std::numeric_limits<double>::quiet_NaN();        // --dither-hz
  double two_stage_depth = std::numeric_limits<double>::quiet_NaN();  // --two-stage-depth m (b1_2stage)
  double two_stage_k_tilt = std::numeric_limits<double>::quiet_NaN(); // --two-stage-k-tilt (b1_2stage)
  double timeout_s = std::numeric_limits<double>::quiet_NaN();        // --timeout-s (NaN: the policy file's)
  std::string on_timeout = "retract";  // --rl-on-timeout retract | handback
  Vec2 hole_offset = Vec2::Zero();     // --inject-hole-offset X Y (m, base xy)
  double hole_yaw_deg = 0.0;           // --inject-hole-yaw-deg
  double probe_bias_deg = 0.0, probe_bias_dir_deg = 0.0;  // --probe-bias-deg / --probe-bias-dir-deg (recorded only:
                                                          // run_protocol passes the biased --board-plane)
  std::string trial_dir;               // --trial-dir
  std::vector<std::pair<std::string, std::string>> meta;  // --trial-meta key=value (repeatable)
  std::string peg_id, hole;            // --peg-id, --hole

  bool enabled() const { return !mode.empty(); }

  // One of this file's flags: consumes its values with next() and returns true.
  template <class Next>
  bool parse(const std::string& arg, Next next) {
    auto num = [&]() { return std::stod(next()); };
    if (arg == "--contact-mode") {
      mode = next();
    } else if (arg == "--contact-policy") {
      policy_file = next();
    } else if (arg == "--contact-shape") {
      shape = next();
    } else if (arg == "--enable-stiffness-mod") {
      stiffness_mod = static_cast<int>(num());
    } else if (arg == "--hold-clamp") {
      hold_clamp = static_cast<int>(num());
    } else if (arg == "--funnel-hold-across") {
      funnel_hold_across = static_cast<int>(num());
    } else if (arg == "--funnel-max-push") {
      funnel_max_push = num();
    } else if (arg == "--funnel-force") {
      funnel_force = num();
    } else if (arg == "--funnel-speed") {
      funnel_speed = num();
    } else if (arg == "--funnel-stall-fraction") {
      funnel_stall_fraction = num();
    } else if (arg == "--funnel-stall-s") {
      funnel_stall_s = num();
    } else if (arg == "--clamp-depth") {
      clamp_depth = num();
    } else if (arg == "--abort-force") {
      abort_force = num();
    } else if (arg == "--abort-torque") {
      abort_torque = num();
    } else if (arg == "--cmd-smooth-ms") {
      cmd_smooth_ms = num();
    } else if (arg == "--wrench-window-ms") {
      wrench_window_ms = static_cast<int>(std::lround(num()));
    } else if (arg == "--dither-tilt-deg") {
      dither_tilt_deg = num();
    } else if (arg == "--dither-hz") {
      dither_hz = num();
    } else if (arg == "--two-stage-depth") {
      two_stage_depth = num();
    } else if (arg == "--two-stage-k-tilt") {
      two_stage_k_tilt = num();
    } else if (arg == "--timeout-s") {
      timeout_s = num();
    } else if (arg == "--rl-on-timeout") {
      on_timeout = next();
    } else if (arg == "--inject-hole-offset") {
      hole_offset.x() = num();
      hole_offset.y() = num();
    } else if (arg == "--inject-hole-yaw-deg") {
      hole_yaw_deg = num();
    } else if (arg == "--probe-bias-deg") {
      probe_bias_deg = num();
    } else if (arg == "--probe-bias-dir-deg") {
      probe_bias_dir_deg = num();
    } else if (arg == "--trial-dir") {
      trial_dir = next();
    } else if (arg == "--trial-meta") {
      const std::string kv = next();
      const size_t eq = kv.find('=');
      if (eq == std::string::npos) {
        throw std::runtime_error("--trial-meta needs key=value");
      }
      meta.emplace_back(kv.substr(0, eq), kv.substr(eq + 1));
    } else if (arg == "--peg-id") {
      peg_id = next();
    } else if (arg == "--hole") {
      hole = next();
    } else {
      return false;
    }
    return true;
  }
};

// Robot-side settings recorded in the header (peg_search's options).
struct RobotInfo {
  Vec6 stiffness = Vec6::Zero();
  double damping_ratio = 1.0, cutoff_hz = 1000.0, force_sign = 1.0, tilt_deg = 0.0, slide_dir_deg = 0.0, approach = 0.0;
  Vec3 tcp = Vec3::Zero();  // peg_axis_x, peg_axis_y, peg_tip_z
  // --hole-tcp: the hand-frame tip the given hole / located xy refer to (the pipeline's tip_offset_tcp_m), and the
  // base-frame xy shift peg_search applied to them (R_EE(start) (tcp - hole_tcp)); NaN / 0 without the flag.
  Vec3 hole_tcp = Vec3::Constant(std::numeric_limits<double>::quiet_NaN());
  Vec2 hole_shift = Vec2::Zero();
  std::string board_plane_source;
  std::array<double, 7> joint_offsets{};
  double load_mass = 0.0;
};

class Trial {
 public:
  Trial(const TrialOptions& t, const RobotInfo& robot, const std::vector<std::string>& argv)
      : t_(t), robot_(robot), argv_(argv), created_(nowIso()) {
    if (t_.mode != "b3d" && t_.mode != "b1_2stage" && t_.mode != "rl") {
      throw std::runtime_error("--contact-mode must be b3d, b1_2stage or rl");
    }
    if (t_.policy_file.empty() || t_.shape.empty() || !std::isfinite(t_.clearance_mm)) {
      throw std::runtime_error("--contact-mode needs --contact-policy, --contact-shape and --clearance-mm");
    }
    if (t_.on_timeout != "retract" && t_.on_timeout != "handback") {
      throw std::runtime_error("--rl-on-timeout must be retract or handback");
    }
    if (t_.mode == "b1_2stage" && !(t_.two_stage_depth > 0.0 && t_.two_stage_k_tilt > 0.0)) {
      throw std::runtime_error("b1_2stage needs --two-stage-depth and --two-stage-k-tilt");
    }
    if (t_.mode != "b1_2stage" && (std::isfinite(t_.two_stage_depth) || std::isfinite(t_.two_stage_k_tilt))) {
      throw std::runtime_error("--two-stage-depth / --two-stage-k-tilt are for --contact-mode b1_2stage");
    }
    if (t_.hold_clamp != 0 && t_.hold_clamp != 1) {
      throw std::runtime_error("--hold-clamp 0 or 1");
    }
    if (t_.funnel_hold_across != 0 && t_.funnel_hold_across != 1) {
      throw std::runtime_error("--funnel-hold-across 0 or 1");
    }
    policy_ = std::make_unique<PolicyFile>(t_.policy_file);
    policy_sha_ = fileSha256(t_.policy_file);
    cc_ = configFromPolicy(*policy_, t_.shape);
    const bool fk_file = policy_->has("fixed_impedance") && policy_->get("fixed_impedance") != 0.0;
    if (t_.stiffness_mod == -1) {
      cc_.fixed_impedance = fk_file;
    } else if (t_.stiffness_mod == 0 || t_.stiffness_mod == 1) {
      cc_.fixed_impedance = t_.stiffness_mod == 0;
    } else {
      throw std::runtime_error("--enable-stiffness-mod 0 or 1");
    }
    cc_.hold_clamp = t_.hold_clamp == 1;
    cc_.prim.funnel_hold_across = t_.funnel_hold_across == 1;
    if (std::isfinite(t_.funnel_max_push)) {
      cc_.prim.max_push = t_.funnel_max_push;
    }
    if (std::isfinite(t_.funnel_force)) {
      cc_.prim.funnel_force = t_.funnel_force;
    }
    if (std::isfinite(t_.funnel_speed)) {
      cc_.prim.funnel_speed = t_.funnel_speed;
    }
    if (std::isfinite(t_.funnel_stall_fraction)) {
      cc_.prim.funnel_stall_fraction = t_.funnel_stall_fraction;
    }
    if (std::isfinite(t_.funnel_stall_s)) {
      cc_.prim.stall_s = t_.funnel_stall_s;
    }
    cc_.clamp_depth = t_.clamp_depth;
    if (std::isfinite(t_.dither_tilt_deg)) {
      cc_.prim.dither_tilt = deg(t_.dither_tilt_deg);
    }
    if (std::isfinite(t_.dither_hz)) {
      cc_.prim.dither_hz = t_.dither_hz;
    }
    if (std::isfinite(t_.timeout_s)) {
      cc_.timeout_steps = static_cast<int>(std::lround(t_.timeout_s / cc_.dt));
    }
    if (t_.mode == "b1_2stage") {
      cc_.prim.soft_depth = t_.two_stage_depth;
      cc_.prim.soft_tilt = t_.two_stage_k_tilt;
      cc_.prim.soft_lateral = 1.0;
      cc_.prim.soft_no_dither = true;
    }
    cc_.k_yaw = robot_.stiffness(5);  // the yaw-lead clip at the robot's yaw stiffness (rl_io_spec §4 step 7)
    cc_.k_nominal = robot_.stiffness.head<3>();
    cc_.safety.enabled = true;
    cc_.check();
    cc_.prim.check();
    rc_.stiffness = robot_.stiffness;
    rc_.abort_force = t_.abort_force;
    rc_.abort_torque = t_.abort_torque;
    if (!(t_.cmd_smooth_ms >= 0.0)) {
      throw std::runtime_error("--cmd-smooth-ms must be >= 0");
    }
    if (t_.wrench_window_ms < 1) {
      throw std::runtime_error("--wrench-window-ms must be >= 1");
    }
    rc_.cmd_smooth_s = t_.cmd_smooth_ms * 1e-3;
    rc_.wrench_window = t_.wrench_window_ms;
    rc_.handback_on_timeout = t_.on_timeout == "handback";
    rc_.hole_offset = t_.hole_offset;
    rc_.hole_yaw_offset = deg(t_.hole_yaw_deg);
    rc_.clearance_mm = t_.clearance_mm;
    rc_.max_steps = cc_.timeout_steps + 20;
    const Vec6 pipeline = (Vec6() << 3000.0, 3000.0, 2000.0, 200.0, 200.0, 30.0).finished();
    if ((robot_.stiffness - pipeline).cwiseAbs().maxCoeff() > 1e-9) {
      warnings_.push_back("robot stiffness is not the pipeline's 3000 3000 2000 200 200 30 (rl_io_spec §4)");
    }
    if (std::abs(robot_.tilt_deg - 4.0) > 1e-9) {
      warnings_.push_back("--tilt-deg is not 4 (the sim's handoff tilt, rl_io_spec §2)");
    }
    if (std::abs(t_.hole_yaw_deg) > 1.5) {
      // The injected yaw moves the yaw target in one step while the dipped peg stays at the true yaw (S2's G0 smoke:
      // 3 deg ends ~30/32 sim episodes at step 1 on the 0.3 rad/s guard; it also sits on §9's 3 deg yaw-jump limit).
      warnings_.push_back("--inject-hole-yaw-deg above 1.5: a handoff yaw jump, not a standing yaw error (rl_io_spec §2)");
    }
    if (!t_.trial_dir.empty()) {
      if (std::ifstream(t_.trial_dir + "/header.json").good()) {
        throw std::runtime_error(t_.trial_dir + "/header.json exists: a trial directory is written once");
      }
      if (shellLine("mkdir -p '" + t_.trial_dir + "' && echo ok") != "ok") {
        throw std::runtime_error("cannot create " + t_.trial_dir);
      }
    }
    source_sha_ = sourceSha256();
    binary_sha_ = fileSha256("/proc/self/exe");
    const std::string dir = CONTACT_SOURCE_DIR;
    if (!dir.empty()) {
      git_head_ = shellLine("git -C '" + dir + "' rev-parse --short HEAD 2>/dev/null");
      git_dirty_ = !shellLine("git -C '" + dir + "' status --porcelain -- . 2>/dev/null").empty();
    }
  }

  // The episode's controller, after tilt_slide is built at the real start (before its run): the lead check.
  void setHoleShift(const Vec2& shift) { robot_.hole_shift = shift; }
  ContactRobot& makeRobot(const tilt_slide::TiltSlide& tilt) {
    robot_ctl_ = std::make_unique<ContactRobot>(cc_, t_.mode == "rl" ? policy_->sharedNetwork() : nullptr,
                                                policy_->shape(t_.shape), rc_);
    robot_ctl_->checkLead(tilt);
    if (robot_ctl_->leadMismatch() > rc_.lead_warn) {
      warnings_.push_back("the robot's lead is " + std::to_string(robot_ctl_->leadMismatch() * 1e3) +
                          " mm from the closest sim lead (> 0.3 mm)");
    }
    writeHeader();
    return *robot_ctl_;
  }

  ContactRobot* robot() { return robot_ctl_.get(); }
  const ControllerConfig& config() const { return cc_; }
  const std::vector<std::string>& warnings() const { return warnings_; }
  const std::string& dir() const { return t_.trial_dir; }
  bool logging() const { return !t_.trial_dir.empty(); }

  std::string summary() const {
    std::ostringstream s;
    s << "contact episode: " << t_.mode << ", " << t_.shape << " " << t_.clearance_mm << " mm, policy "
      << t_.policy_file << " (iteration " << policy_->meta("iteration") << ", sha256 " << policy_sha_.substr(0, 16) << "), "
      << (cc_.fixed_impedance ? "FK" : "VI (stiffness mod)") << ", hold clamp " << cc_.hold_clamp << " at "
      << cc_.clamp_depth * 1e3 << " mm, dither " << cc_.prim.dither_tilt * 180.0 / kPi << " deg " << cc_.prim.dither_hz
      << " Hz, timeout " << cc_.timeout_steps << " steps then " << t_.on_timeout << ", abort " << rc_.abort_force
      << " N / " << rc_.abort_torque << " Nm, funnel push " << cc_.prim.max_push << " N + ff "
      << cc_.prim.funnel_force << " N, hold_across " << cc_.prim.funnel_hold_across << ", stall_frac "
      << cc_.prim.funnel_stall_fraction << ", stall_s " << cc_.prim.stall_s << " s"
      << ", smooth " << rc_.cmd_smooth_s * 1e3 << " ms, wrench_win " << rc_.wrench_window << " ms";
    for (const std::string& w : warnings_) {
      s << "\nWARNING: " << w;
    }
    return s.str();
  }

  // header.json (trial_log_schema §2); written with the lead check (after the start pose is read, before the run).
  void writeHeader() const {
    if (!logging()) {
      return;
    }
    std::ofstream f(t_.trial_dir + "/header.json");
    const std::string trial_id = baseName(t_.trial_dir);
    auto scalar = [&](const char* key) { return policy_->has(key) ? jNum(policy_->get(key)) : std::string("null"); };
    auto metaNum = [&](const char* key) {
      const std::string v = policy_->meta(key);
      return v.empty() ? std::string("null") : v;
    };
    std::string args = "[";
    for (size_t i = 0; i < argv_.size(); ++i) {
      args += (i ? ", " : "") + jStr(argv_[i]);
    }
    args += "]";
    const PrimitiveConfig& p = cc_.prim;
    const ContactRobot* r = robot_ctl_.get();
    f << "{\n  \"schema\": \"trial_log_v1\", \"io_spec\": " << kIoSpec << ", \"trial_id\": " << jStr(trial_id)
      << ", \"created\": " << jStr(created_) << ",\n  \"host\": " << jStr(shellLine("hostname")) << ", \"argv\": " << args
      << ",\n  \"binary_sha256\": " << jStr(binary_sha_) << ", \"source_sha256\": " << jStr(source_sha_)
      << ",\n  \"git\": " << (git_head_.empty() ? std::string("null")  // no repository visible (e.g. the container's /ws)
                                                  : "{\"head\": " + jStr(git_head_) + ", \"dirty\": " + (git_dirty_ ? "true" : "false") + "}")
      << ","
      << "\n  \"mode\": " << jStr(t_.mode) << ",\n  \"policy\": {\"file\": " << jStr(t_.policy_file)
      << ", \"file_sha256\": " << jStr(policy_sha_) << ", \"checkpoint_sha256\": " << jStr(policy_->meta("checkpoint_sha256"))
      << ", \"iteration\": " << metaNum("iteration") << ", \"config_sha256\": " << jStr(policy_->meta("config_sha256"))
      << ", \"export_source_sha256\": " << jStr(policy_->meta("export_source_sha256"))
      << ", \"fixed_impedance\": " << scalar("fixed_impedance") << ", \"hold_clamp_trained\": " << metaNum("hold_clamp_trained")
      << ", \"network_used\": " << (t_.mode == "rl" ? "true" : "false") << "},"
      << "\n  \"flags\": {\"enable_stiffness_mod\": " << (cc_.fixed_impedance ? "false" : "true")
      << ", \"hold_clamp\": " << (cc_.hold_clamp ? "true" : "false")
      << ", \"funnel_hold_across\": " << (cc_.prim.funnel_hold_across ? "true" : "false")
      << ", \"funnel_max_push\": " << jNum(p.max_push)
      << ", \"funnel_force\": " << jNum(p.funnel_force)
      << ", \"funnel_speed\": " << jNum(p.funnel_speed)
      << ", \"funnel_stall_fraction\": " << jNum(p.funnel_stall_fraction)
      << ", \"funnel_stall_s\": " << jNum(p.stall_s)
      << ", \"clamp_depth\": " << jNum(cc_.clamp_depth)
      << ", \"abort_force\": " << jNum(rc_.abort_force) << ", \"abort_torque\": " << jNum(rc_.abort_torque)
      << ", \"cmd_smooth_ms\": " << jNum(rc_.cmd_smooth_s * 1e3)
      << ", \"wrench_window_ms\": " << rc_.wrench_window
      << ", \"dither_tilt_deg\": " << jNum(p.dither_tilt * 180.0 / kPi) << ", \"dither_hz\": " << jNum(p.dither_hz)
      << ", \"two_stage_depth\": " << (t_.mode == "b1_2stage" ? jNum(p.soft_depth) : "null")
      << ", \"two_stage_k_tilt\": " << (t_.mode == "b1_2stage" ? jNum(p.soft_tilt) : "null")
      << ", \"timeout_s\": " << jNum(cc_.timeout_steps * cc_.dt) << ", \"timeout_steps\": " << cc_.timeout_steps
      << ", \"rl_on_timeout\": " << jStr(t_.on_timeout) << ", \"probe_bias_deg\": " << jNum(t_.probe_bias_deg)
      << ", \"probe_bias_dir_deg\": " << jNum(t_.probe_bias_dir_deg) << ", \"probe_bias_pivot\": \"hole_centre\""
      << ", \"hole_offset\": " << jVec(std::array<double, 2>{t_.hole_offset.x(), t_.hole_offset.y()})
      << ", \"hole_yaw_offset_deg\": " << jNum(t_.hole_yaw_deg) << ", \"k_yaw\": " << jNum(cc_.k_yaw)
      << ", \"safety\": {\"workspace_xy\": " << jNum(cc_.safety.workspace_xy) << ", \"below_top\": "
      << jNum(cc_.safety.below_top) << ", \"above_origin\": " << jNum(cc_.safety.above_origin) << ", \"max_jump_p\": "
      << jNum(cc_.safety.max_jump_p) << ", \"max_jump_tilt_deg\": " << jNum(cc_.safety.max_jump_tilt * 180.0 / kPi)
      << ", \"max_jump_yaw_deg\": " << jNum(cc_.safety.max_jump_yaw * 180.0 / kPi) << ", \"max_jump_ff\": "
      << jNum(cc_.safety.max_jump_ff) << "}},"
      << "\n  \"peg\": {\"shape\": " << jStr(t_.shape) << ", \"clearance_mm\": " << jNum(t_.clearance_mm)
      << ", \"hole\": " << jStr(t_.hole) << ", \"peg_id\": " << jStr(t_.peg_id) << ", \"tcp\": {\"peg_axis_x\": "
      << jNum(robot_.tcp.x()) << ", \"peg_axis_y\": " << jNum(robot_.tcp.y()) << ", \"peg_tip_z\": " << jNum(robot_.tcp.z())
      << "}, \"hole_tcp\": " << (std::isfinite(robot_.hole_tcp.x()) ? jVec(robot_.hole_tcp) : "null")
      << ", \"hole_shift\": " << jVec(robot_.hole_shift) << ", \"yaw_period\": " << jNum(cc_.yaw_period)
      << ", \"lead_robot\": " << (r ? jVec(r->leadLocal()) : "null") << ", \"lead_sim_closest\": "
      << (r ? jVec(r->simLead()) : "null") << ", \"lead_mismatch\": " << (r ? jNum(r->leadMismatch()) : "null")
      << ", \"travel_cap_holes\": " << jNum(p.travel_cap_holes) << ", \"hole_length_d\": "
      << (r ? jNum(r->holeLengthD()) : "null") << "},"
      << "\n  \"robot\": {\"stiffness\": " << jVec(robot_.stiffness) << ", \"damping_ratio\": " << jNum(robot_.damping_ratio)
      << ", \"cutoff_hz\": " << jNum(robot_.cutoff_hz) << ", \"force_sign\": " << jNum(robot_.force_sign)
      << ", \"tilt_deg\": " << jNum(robot_.tilt_deg) << ", \"slide_dir_deg\": " << jNum(robot_.slide_dir_deg)
      << ", \"approach\": " << jNum(robot_.approach) << ", \"board_plane\": {\"source\": " << jStr(robot_.board_plane_source)
      << "}, \"joint_offsets\": " << jVec(robot_.joint_offsets) << ", \"load_mass\": " << jNum(robot_.load_mass) << "},"
      << "\n  \"warnings\": [";
    for (size_t i = 0; i < warnings_.size(); ++i) {
      f << (i ? ", " : "") << jStr(warnings_[i]);
    }
    f << "],\n  \"meta\": {";
    for (size_t i = 0; i < t_.meta.size(); ++i) {
      f << (i ? ", " : "") << jStr(t_.meta[i].first) << ": " << jStr(t_.meta[i].second);
    }
    f << "}\n}\n";
  }

  // policy_15hz.csv (trial_log_schema §4).
  void writePolicyCsv() const {
    if (!logging() || !robot_ctl_) {
      return;
    }
    std::ofstream f(t_.trial_dir + "/policy_15hz.csv");
    f << "k,t,t_obs_us,t_policy_done_us,t_cmd_applied_us,prim_phase,t_phase";
    auto cols = [&](const char* name, int n) {
      for (int i = 0; i < n; ++i) {
        f << "," << name << "_" << i;
      }
    };
    cols("q", 6);
    cols("v", 6);
    cols("f_raw", 3);
    cols("f_filt", 3);
    cols("obs", kObs);
    cols("y", kActions);
    cols("a", kActions);
    f << ",clamped";
    cols("base_ctrl", 6);
    cols("base_force", 3);
    cols("base_factor", 6);
    cols("ctrl", 6);
    f << ",cmd_yaw";
    cols("force", 3);
    cols("factor", 6);
    cols("k_mult", 3);
    f << ",depth,depth_prev,lead_h,tip_h,dither_on,two_stage_on,cmd_force";
    cols("wrench", 6);
    f << ",jump_p,jump_tilt_deg,jump_yaw_deg,jump_ff,fault\n";
    f.precision(10);
    auto put = [&](const auto& v) {
      for (int i = 0; i < static_cast<int>(v.size()); ++i) {
        f << "," << v(i);
      }
    };
    for (const StepRecord& r : robot_ctl_->steps()) {
      const StepOutput& o = r.out;
      f << o.k << "," << r.t << "," << r.t_obs_us << "," << r.t_policy_done_us << "," << r.t_cmd_applied_us << ","
        << o.prim_phase << "," << r.t_phase;
      put(r.q);
      put(r.v);
      put(r.f_raw);
      put(o.f_filt);
      put(o.obs);
      put(o.y);
      put(o.a);
      f << "," << (o.clamped ? 1 : 0);
      put(o.base.ctrl);
      put(o.base.force);
      put(o.base.factor);
      put(o.ctrl);
      f << "," << o.cmd_yaw;
      put(o.force);
      put(o.factor);
      put(o.k_mult);
      f << "," << o.depth << "," << o.depth_prev << "," << o.lead_h << "," << o.tip_h << "," << (r.dither_on ? 1 : 0)
        << "," << (r.two_stage_on ? 1 : 0) << "," << o.cmd_force;
      put(r.wrench);
      f << "," << o.jump_p << "," << o.jump_tilt * 180.0 / kPi << "," << o.jump_yaw * 180.0 / kPi << "," << o.jump_ff
        << "," << o.fault << "\n";
    }
  }

  // result.json (trial_log_schema §5). stage / error: peg_search's; tilt: the search (outcomes, probe); exception:
  // the run ended in an exception (a hard limit, a libfranka error).
  void writeResult(const std::string& stage, const std::string& error, const tilt_slide::TiltSlide* tilt,
                   double max_compute_us, double t_run_start) const {
    if (!logging()) {
      return;
    }
    const ContactRobot* r = robot_ctl_.get();
    const bool dipped = r && r->begun();
    std::string outcome = "search_failed";
    std::string after = "hold";
    if (!error.empty()) {
      outcome = dipped && !r->ended() && error.find("speed") != std::string::npos ? "fault:speed" : "exception";
    } else if (!dipped) {
      outcome = tilt && tilt->dipped() ? "search_failed" : "no_dip";
    } else if (r->outcome() == tilt_slide::kInserted) {
      outcome = "success";
    } else if (r->outcome() == tilt_slide::kTimeout) {
      outcome = "timeout";
    } else if (r->outcome() == tilt_slide::kFault) {
      outcome = std::string("fault:") + faultName(r->endFault());
    }
    if (dipped && r->ended()) {
      if (r->outcome() == tilt_slide::kTimeout && rc_.handback_on_timeout) {
        after = std::string("handback:") +
                (tilt && !tilt->outcomes().empty() ? tilt_slide::outcomeName(tilt->outcomes().back()) : "?");
      } else {
        after = "retract";
      }
    }
    // the episode's statistics from the step log
    int steps = 0, clamped = 0, run = 0, k_success = -1;
    double max_depth = -kInf, end_depth = std::numeric_limits<double>::quiet_NaN(), peak = 0.0, sum = 0.0, peak_hold = 0.0;
    int pre = 0;
    std::vector<double> policy_us;
    if (r) {
      for (const StepRecord& s : r->steps()) {
        const StepOutput& o = s.out;
        ++steps;
        clamped += o.clamped ? 1 : 0;
        max_depth = std::max(max_depth, o.depth);
        end_depth = o.depth;
        run = o.depth >= cc_.success_depth ? run + 1 : 0;
        if (run == cc_.success_steps && k_success < 0) {
          k_success = o.k;
        }
        if (o.depth < cc_.clamp_depth) {
          peak = std::max(peak, o.cmd_force);
          sum += o.cmd_force;
          ++pre;
        } else {
          peak_hold = std::max(peak_hold, o.cmd_force);
        }
        policy_us.push_back(s.t_policy_done_us - s.t_obs_us);
      }
    }
    std::sort(policy_us.begin(), policy_us.end());
    auto pct = [](const std::vector<double>& v, double q) {
      return v.empty() ? std::numeric_limits<double>::quiet_NaN() : v[std::min(v.size() - 1, static_cast<size_t>(q * v.size()))];
    };
    std::vector<double> wn;
    if (r) {
      wn.assign(r->wrenchNorm().begin(), r->wrenchNorm().end());
      std::sort(wn.begin(), wn.end());
    }
    const bool success = outcome == "success";
    std::ofstream f(t_.trial_dir + "/result.json");
    f << "{\n  \"schema\": \"trial_log_v1\", \"trial_id\": " << jStr(baseName(t_.trial_dir)) << ", \"stage\": " << jStr(stage)
      << ", \"error\": " << jStr(error) << ",\n  \"outcome\": " << jStr(outcome) << ", \"dipped\": " << (dipped ? "true" : "false")
      << ", \"t_dip\": " << (dipped ? jNum(r->tHandoff() - t_run_start) : "null")
      << ", \"t_success\": " << (success && k_success >= 0 ? jNum(k_success * cc_.dt) : "null")
      << ", \"seated_time\": " << (success && k_success >= 0 ? jNum(k_success * cc_.dt) : "null")
      << ", \"full_depth_no_release\": " << (success ? "true" : "false")
      << ",\n  \"max_depth\": " << (steps ? jNum(max_depth) : "null") << ", \"end_depth\": " << jNum(end_depth)
      << ", \"steps\": " << steps << ", \"clamped_steps\": " << clamped
      << ",\n  \"cmd_force_peak\": " << (pre ? jNum(peak) : "null") << ", \"cmd_force_mean\": " << (pre ? jNum(sum / pre) : "null")
      << ", \"cmd_force_peak_hold\": " << (steps > pre ? jNum(peak_hold) : "null")
      << ",\n  \"wrench_peak\": " << (r ? jNum(r->wrenchPeak()) : "null") << ", \"wrench_p95\": " << jNum(pct(wn, 0.95))
      << ", \"wrench_peak_hold\": " << (r ? jNum(r->wrenchPeakHold()) : "null")
      << ",\n  \"tare3\": " << (r ? jVec(r->tare()) : "null") << ", \"bias_press\": " << (tilt ? jNum(tilt->biasPress()) : "null")
      << ",\n  \"first_step_jump\": ";
    if (r && !r->steps().empty()) {
      const StepOutput& o = r->firstStep();
      f << "{\"p\": " << jNum(o.jump_p) << ", \"tilt_deg\": " << jNum(o.jump_tilt * 180.0 / kPi) << ", \"yaw_deg\": "
        << jNum(o.jump_yaw * 180.0 / kPi) << ", \"ff\": " << jNum(o.jump_ff) << "}";
    } else {
      f << "null";
    }
    f << ",\n  \"safety_events\": [";
    if (r && r->ended() && r->endFault() != kNoFault) {
      f << "{\"t\": " << jNum(r->tEnd() - r->tHandoff()) << ", \"code\": " << r->endFault() << ", \"detail\": "
        << jStr(faultName(r->endFault())) << "}";
    }
    f << "],\n  \"latency_us\": {\"policy_p50\": " << jNum(pct(policy_us, 0.5)) << ", \"policy_p99\": "
      << jNum(pct(policy_us, 0.99)) << ", \"policy_max\": " << jNum(policy_us.empty() ? std::nan("") : policy_us.back())
      << ", \"cmd_p50\": " << jNum(pct(policy_us, 0.5)) << ", \"cmd_max\": "
      << jNum(policy_us.empty() ? std::nan("") : policy_us.back()) << "},"
      << "\n  \"overruns\": " << (r ? r->lateSteps() : 0) << ", \"max_compute_us\": " << jNum(max_compute_us)
      << ",\n  \"after_episode\": " << jStr(dipped ? after : "none") << ",\n  \"search\": {\"lines\": "
      << (tilt ? static_cast<int>(tilt->outcomes().size()) : 0) << ", \"outcomes\": [";
    if (tilt) {
      for (size_t i = 0; i < tilt->outcomes().size(); ++i) {
        f << (i ? ", " : "") << jStr(tilt_slide::outcomeName(tilt->outcomes()[i]));
      }
    }
    f << "], \"probed\": " << (tilt && tilt->probed() ? "true" : "false") << "}\n}\n";
  }

 private:
  static std::string baseName(const std::string& path) {
    std::string p = path;
    while (!p.empty() && p.back() == '/') {
      p.pop_back();
    }
    const size_t slash = p.find_last_of('/');
    return slash == std::string::npos ? p : p.substr(slash + 1);
  }

  TrialOptions t_;
  RobotInfo robot_;
  std::vector<std::string> argv_;
  std::string created_;
  std::unique_ptr<PolicyFile> policy_;
  std::string policy_sha_, source_sha_, binary_sha_, git_head_;
  bool git_dirty_ = false;
  ControllerConfig cc_;
  RobotConfig rc_;
  std::vector<std::string> warnings_;
  std::unique_ptr<ContactRobot> robot_ctl_;
};

}  // namespace contact
