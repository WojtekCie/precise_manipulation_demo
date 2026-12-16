// Real-log observation parity (plan 0S.6 item 8; docs/rl_io_spec.md v2 §1-§3): the C++ robot-state conversions
// (contact_math.h: pegPose, forceSample; eulerRates checked on synthetic motion) and buildObservation
// (contact_controller.h) against S2's Python rebuild of 319 historical robot dips (scripts/d3/reallog_obs.py ->
// logs/d3/reallog_obs.npz, dumped by robot_session/sil/reallog_dump.py).
//
// Per dip: the handoff frame as S2 built it. Per 66 ms tick k: q from the tip and R_EE (FK done by S2), v as S2's
// (finite differences), the force sample from W and the 3-axis tare, the EMA (k = 0 seeded from S2's value: the
// pre-handoff grid is not in the npz), last_ctrl = B0's target at the tick (k > 0), the phase one-hot from tilt_slide's
// phase, prev_action at k = 0. Pass: every finite observation within 1e-5.
//
//   contact_reallog_test robot_session/sil/out/reallog_inputs.txt

#include <cmath>
#include <fstream>
#include <iostream>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "contact_controller.h"

using namespace contact;

namespace {

std::vector<double> numbers(std::istringstream& in) {
  std::vector<double> v;
  std::string s;
  while (in >> s) {
    v.push_back(std::stod(s));
  }
  return v;
}

Mat3 mat(const std::vector<double>& v, size_t at) {
  Mat3 m;
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) {
      m(r, c) = v[at + 3 * r + c];
    }
  }
  return m;
}

Vec3 vec3(const std::vector<double>& v, size_t at) { return Vec3(v[at], v[at + 1], v[at + 2]); }

// eulerRates against finite differences of a smooth synthetic motion (the robot's J dq angular part).
double eulerRateCheck() {
  std::mt19937 rng(3);
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  double worst = 0.0;
  for (int t = 0; t < 2000; ++t) {
    const Vec3 ypr(3.0 * u(rng), 0.3 * u(rng), 0.3 * u(rng));
    const Vec3 rate(u(rng), u(rng), u(rng));
    const double h = 1e-6;
    const Mat3 r0 = rotations(ypr - 0.5 * h * rate), r1 = rotations(ypr + 0.5 * h * rate);
    const Eigen::AngleAxisd delta(r1 * r0.transpose());
    const Vec3 omega = delta.axis() * delta.angle() / h;
    worst = std::max(worst, (eulerRates(ypr, omega) - rate).cwiseAbs().maxCoeff());
  }
  return worst;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::cerr << "usage: contact_reallog_test <reallog_inputs.txt>" << std::endl;
    return 2;
  }
  std::ifstream file(argv[1]);
  std::string line;
  if (!std::getline(file, line) || line != "reallog_v1") {
    std::cerr << "not a reallog_v1 file: " << argv[1] << std::endl;
    return 2;
  }
  const double rate_err = eulerRateCheck();

  struct Dip {
    std::string shape;
    ObsFrame frame;
    Mat3 hand = Mat3::Identity();
    Vec3 tare = Vec3::Zero();
    Vec2 slope = Vec2::Zero();
    Vec3 f_filt = Vec3::Zero();
  };
  std::map<int, Dip> dips;
  const std::map<int, int> phase_of = {{25, 0}, {17, 1}, {18, 2}};
  double worst = 0.0, worst_force = 0.0, worst_level = 0.0, worst_across = 0.0;
  std::array<double, kObs> worst_col{};
  int rows = 0, skipped = 0, worst_dip = -1, worst_k = -1, worst_index = -1;
  while (std::getline(file, line)) {
    std::istringstream in(line);
    std::string kind;
    int i = 0;
    in >> kind >> i;
    if (kind == "dip") {
      Dip dip;
      in >> dip.shape;
      const std::vector<double> v = numbers(in);
      ObsFrame& f = dip.frame;
      f.yaw_period = v[0];
      f.d = Vec2(v[1], v[2]);
      f.across = Vec2(-f.d(1), f.d(0));
      worst_across = std::max(worst_across, (f.across - Vec2(v[3], v[4])).cwiseAbs().maxCoeff());
      f.origin = vec3(v, 5);
      f.yaw0 = v[8];
      f.level = Vec2(v[9], v[10]);
      f.lead_local = vec3(v, 11);
      const Vec3 point = vec3(v, 14);
      dip.slope = Vec2(v[17], v[18]);
      f.plane = Plane{point(2) - dip.slope.dot(point.head<2>()), dip.slope};
      dip.hand = mat(v, 19);
      dip.tare = vec3(v, 28);
      dips[i] = dip;
      continue;
    }
    if (kind != "row") {
      std::cerr << "bad line: " << line.substr(0, 40) << std::endl;
      return 2;
    }
    Dip& dip = dips.at(i);
    int k = 0;
    in >> k;
    const std::vector<double> v = numbers(in);
    // phase, tip 1, R_EE 4, v_lin 13, rates 16, W 19, p_d 25, R_d 28, f_raw_d 37, obs 40
    const Vec6 q = pegPose(vec3(v, 1), mat(v, 4), dip.hand);
    Vec6 vel;
    vel << vec3(v, 13), vec3(v, 16);
    const Vec3 f_raw = forceSample(vec3(v, 19), dip.tare, pegRotation(mat(v, 4), dip.hand), dip.frame.yaw0);
    VecObs ref;
    for (int j = 0; j < kObs; ++j) {
      ref(j) = v[40 + j];
    }
    const auto phase = phase_of.find(static_cast<int>(v[0]));
    if (!std::isfinite(ref(0)) || phase == phase_of.end()) {
      ++skipped;
      continue;
    }
    const Vec3 f_raw_ref = vec3(v, 37);
    worst_force = std::max(worst_force, (0.1 * dip.frame.toD(f_raw) - f_raw_ref).cwiseAbs().maxCoeff());
    if (k == 0) {
      // S2's EMA after the handoff tick's update, back from D to the sensor axes.
      const Vec3 fd = 10.0 * ref.segment<3>(20);
      dip.f_filt << fd(0) * dip.frame.d + fd(1) * dip.frame.across, fd(2);
      worst_level = std::max(worst_level, (levelAt(q(3), dip.slope) - dip.frame.level).cwiseAbs().maxCoeff());
    } else {
      dip.f_filt = 0.25 * f_raw + 0.75 * dip.f_filt;
    }
    const Vec6 last_ctrl = k == 0 ? q : pegPose(vec3(v, 25), mat(v, 28), dip.hand);
    VecAct prev = VecAct::Zero();
    prev.segment<3>(6).setConstant(0.75);
    VecObs x;
    buildObservation(dip.frame, q, vel, dip.f_filt, last_ctrl, phase->second, prev, ObsNoise{}, x);
    for (int j = 0; j < kObs; ++j) {
      if (!std::isfinite(ref(j))) {
        continue;
      }
      const double e = std::abs(x(j) - ref(j));
      worst_col[j] = std::max(worst_col[j], e);
      if (e > worst) {
        worst = e;
        worst_dip = i;
        worst_k = k;
        worst_index = j;
      }
    }
    ++rows;
  }
  std::cout << dips.size() << " dips, " << rows << " ticks compared (" << skipped << " outside funnel / upright / hold)"
            << std::endl;
  std::cout << "max |C++ - S2| observation " << worst << " (dip " << worst_dip << ", k " << worst_k << ", index "
            << worst_index << "); force sample " << worst_force << " (x0.1 N); level at the measured yaw "
            << worst_level << " rad; across " << worst_across << "; Euler rates vs finite differences " << rate_err
            << std::endl;
  std::cout << "per index:";
  for (int j = 0; j < kObs; ++j) {
    std::cout << " " << j << ":" << worst_col[j];
  }
  std::cout << std::endl;
  const bool ok = rows > 0 && worst < 1e-5 && worst_force < 1e-5 && rate_err < 1e-5 && worst_across < 1e-9;
  std::cout << (ok ? "all passed" : "FAILED") << std::endl;
  return ok ? 0 : 1;
}
