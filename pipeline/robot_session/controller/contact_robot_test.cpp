// The contact episode's plumbing on tilt_slide_test's toy plant (tilt_slide_plant.h; no robot, no libfranka):
// tilt_slide.h with contact_handoff -> the 3-axis free-air tare -> the search -> the dip -> ContactRobot
// (contact_robot.h: B3d, or with a policy file its network) -> the episode's end -> tilt_slide's release, lift, done.
// The toy plant is not the simulation: this checks the wiring, not the policy's success.
//
//   contact_robot_test [policy_v3.txt]
//
// Checks: one tare and one handoff; the handoff frame (d, yaw0, tilt0, board top, lead) as tilt_slide's; steps on the
// 66 ms grid; the first step's jumps inside the envelope; the end handed back (tilt_slide finishes, its outcome
// recorded); a fault (an injected 80 N wrench) ends the episode at once and tilt_slide still releases and lifts; the
// lead check refuses a policy whose sim lead is > 1 mm off.

#include <cstdio>
#include <functional>
#include <iostream>
#include <string>

#include "contact_toy.h"
#include "contact_trial.h"
#include "tilt_slide_plant.h"

using contact::ContactRobot;
using contact::CycleCommand;
using tilt_slide_test::Plant;

namespace {

using contact_toy::b3dConfig;
using contact_toy::kStart;
using contact_toy::plantShape;
using contact_toy::searchConfig;

struct Result {
  bool ok = true;
  int outcome = -1, fault = 0, steps = 0, handoffs = 0, tares = 0;
  double t_handoff = 0.0, t_end = 0.0, t_total = 0.0;
  std::vector<int> lines;
};

using Maker = std::function<ContactRobot*(const tilt_slide::TiltSlide&)>;
using After = std::function<void(const tilt_slide::TiltSlide&)>;

// One run: the search with the contact handoff, the episode by make(tilt_slide) (built at the start, its lead checked).
// inject(t_since_handoff) adds to the wrench's z. The cycle order is peg_search's: the episode, then tilt_slide.
Result runWith(const char* name, const Maker& make, const std::function<double(double)>& inject = nullptr,
               int expect_outcome = -1, int expect_fault = 0, const After& after = nullptr) {
  Result res;
  Plant plant;
  const double dt = 0.001;
  tilt_slide::Command c{};
  tilt_slide::TiltSlide ts(searchConfig(), plant.p, plant.rotation(kStart));
  ContactRobot& robot = *make(ts);
  const double mismatch = robot.leadMismatch();
  Eigen::Vector3d previous = plant.p;
  double time = 0.0;
  int steps = 0;
  int last_tick = -1, grid_errors = 0;
  double first_jump_p = -1.0, first_jump_tilt = 0.0, first_jump_ff = 0.0;
  while (!c.finished) {
    time += dt;
    tilt_slide::Vector6d twist = tilt_slide::Vector6d::Zero();
    twist.head<3>() = (plant.p - previous) / dt;
    previous = plant.p;
    double fz = plant.f_ext_z(c);
    if (inject && robot.begun() && !robot.ended()) {
      fz += inject(time - robot.tHandoff());
    }
    tilt_slide::Vector6d wrench = tilt_slide::Vector6d::Zero();
    wrench(2) = fz;
    ts.observeWrench(wrench);
    const CycleCommand& cmd = robot.cycle(ts, time, plant.p, plant.rotation(kStart), twist, wrench);
    c = ts.step(dt, plant.p, plant.rotation(kStart), twist, fz);
    tilt_slide::Command applied = c;
    if (cmd.active) {
      applied.p_d = cmd.p_d;
      applied.rotation_d = cmd.rotation_d;
      applied.force = ts.biasPress() - cmd.feed_forward.z();
      if (cmd.rl_tick != last_tick) {
        // the k-th step on the first cycle at or after t_handoff + k dt
        const double t = time - robot.tHandoff();
        if (cmd.rl_tick != last_tick + 1 || t < cmd.rl_tick * 0.066 - 0.0005 || t > cmd.rl_tick * 0.066 + 0.0015) {
          ++grid_errors;
        }
        last_tick = cmd.rl_tick;
      }
    }
    plant.step(dt, applied, kStart);
    if (++steps > 600000) {
      std::printf("%s: FAIL, still running at phase %d\n", name, c.phase);
      res.ok = false;
      return res;
    }
  }
  if (!robot.steps().empty()) {
    const contact::StepOutput& o = robot.steps().front().out;
    first_jump_p = o.jump_p;
    first_jump_tilt = o.jump_tilt;
    first_jump_ff = o.jump_ff;
  }
  res.lines = ts.outcomes();
  res.outcome = robot.outcome();
  res.fault = robot.endFault();
  res.steps = static_cast<int>(robot.steps().size());
  res.handoffs = ts.handoffs();
  res.tares = ts.tare3s();
  res.t_handoff = robot.tHandoff();
  res.t_end = robot.tEnd();
  res.t_total = time;
  const contact::Handoff& h = robot.handoff();
  const bool frame_ok = std::abs(h.d.x() - 1.0) < 1e-12 && std::abs(h.tilt0 - 4.0 * M_PI / 180.0) < 1e-12 &&
                        std::abs(h.yaw) < 1e-9 && std::abs(h.board_top_z - ts.planeHeight(ts.expectedHole().head<2>())) < 1e-12;
  res.ok = robot.begun() && robot.ended() && res.handoffs == 1 && res.tares == 1 && grid_errors == 0 && frame_ok &&
           first_jump_p >= 0.0 && first_jump_p <= 0.015 && first_jump_tilt <= 8.0 * M_PI / 180.0 &&
           first_jump_ff <= 25.0 && (expect_outcome < 0 || res.outcome == expect_outcome) &&
           res.fault == expect_fault && res.lines.size() == 1;
  std::printf("%s: handoff at %.2f s (tare %d, lead mismatch %.2f mm), %d steps, end at %.2f s: %s%s%s; first step "
              "jumps %.2f mm, %.2f deg, %.1f N; grid errors %d; tilt_slide line %s, done at %.2f s -> %s\n",
              name, res.t_handoff, res.tares, mismatch * 1e3, res.steps, res.t_end,
              tilt_slide::outcomeName(res.outcome), res.fault ? " " : "",
              res.fault ? contact::faultName(res.fault) : "", first_jump_p * 1e3, first_jump_tilt * 180.0 / M_PI,
              first_jump_ff, grid_errors, res.lines.empty() ? "-" : tilt_slide::outcomeName(res.lines.back()),
              res.t_total, res.ok ? "ok" : "FAIL");
  if (after) {
    after(ts);
  }
  return res;
}

Result run(const char* name, contact::ControllerConfig cc, std::shared_ptr<const contact::Network> net,
           const contact::RobotConfig& rc, double lead_error,
           const std::function<double(double)>& inject = nullptr, int expect_outcome = -1, int expect_fault = 0) {
  std::unique_ptr<ContactRobot> holder;
  return runWith(
      name,
      [&](const tilt_slide::TiltSlide& ts) {
        holder = std::make_unique<ContactRobot>(cc, net, plantShape(ts, lead_error), rc);
        holder->checkLead(ts);
        return holder.get();
      },
      inject, expect_outcome, expect_fault);
}

}  // namespace

int main(int argc, char** argv) {
  int failures = 0;
  contact::RobotConfig rc;
  const contact::ControllerConfig cc = b3dConfig();
  failures += !run("B3d (the toy plant inserts only within 0.23 deg of upright: the 0.8 deg dither times out)", cc,
                   nullptr, rc, 0.0, nullptr, tilt_slide::kTimeout).ok;
  contact::ControllerConfig still = cc;
  still.prim.dither_tilt = 0.0;
  failures += !run("B3d without dither", still, nullptr, rc, 0.0, nullptr, tilt_slide::kInserted).ok;
  failures += !run("B3d, 80 N injected 0.5 s into the episode", cc, nullptr, rc, 0.0,
                   [](double t) { return t > 0.5 ? 80.0 : 0.0; }, tilt_slide::kFault, contact::kFaultForce).ok;
  contact::ControllerConfig short_cc = cc;
  short_cc.timeout_steps = 10;
  failures += !run("B3d, 10-step timeout (retract)", short_cc, nullptr, rc, 0.0, nullptr, tilt_slide::kTimeout).ok;
  {
    contact::RobotConfig handback = rc;
    handback.handback_on_timeout = true;
    failures += !run("B3d, 10-step timeout (handback)", short_cc, nullptr, handback, 0.0, nullptr,
                     tilt_slide::kTimeout).ok;
  }
  if (argc > 1) {
    const contact::PolicyFile policy(argv[1]);
    contact::ControllerConfig pc = contact::configFromPolicy(policy, "round");
    failures += !run("policy", pc, policy.sharedNetwork(), rc, 0.0).ok;
    bool refused = false;
    try {
      run("policy, sim lead 2 mm off", pc, policy.sharedNetwork(), rc, 0.002);
    } catch (const std::exception& e) {
      refused = std::string(e.what()).find("not running the policy") != std::string::npos;
      std::printf("policy, sim lead 2 mm off: refused (\"%s\") -> %s\n", e.what(), refused ? "ok" : "FAIL");
    }
    failures += !refused;
    // contact_trial.h (peg_search's --contact-mode b3d --trial-dir): the policy file's constants, the trial files.
    contact::TrialOptions to;
    to.mode = "b3d";
    to.policy_file = argv[1];
    to.shape = "round";
    to.clearance_mm = 0.2;
    to.trial_dir = argc > 2 ? argv[2] : "";
    to.meta.emplace_back("protocol", "toy");
    contact::RobotInfo info;
    info.stiffness << 3000.0, 3000.0, 2000.0, 200.0, 200.0, 30.0;
    info.tilt_deg = 4.0;
    contact::Trial trial(to, info, {"contact_robot_test", argv[1]});
    std::printf("%s\n", trial.summary().c_str());
    failures += !runWith(
        "trial (B3d with the policy file's constants)",
        [&](const tilt_slide::TiltSlide& ts) { return &trial.makeRobot(ts); }, nullptr, -1, 0,
        [&](const tilt_slide::TiltSlide& ts) {
          trial.writePolicyCsv();
          trial.writeResult("done", "", &ts, 0.0, 0.0);
        }).ok;
  }
  std::printf(failures ? "%d FAILED\n" : "all passed\n", failures);
  return failures ? 1 : 0;
}
