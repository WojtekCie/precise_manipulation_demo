// The real-time mock (D3 item 11; runs Fri 08:30-11:00 on an idle 827): peg_search's per-cycle contact code
// (ContactRobot::cycle with the policy network inline, then tilt_slide's step, then the command merge) in a 1 kHz
// SCHED_FIFO loop on absolute deadlines, as libfranka's control thread would run it. No robot, no libfranka: the
// Cartesian impedance law and the network round trip are not in it (the law is ~20 us of Eigen on the robot).
//
//   contact_rt_mock record STATES.csv [options]   the toy plant closed loop (tilt_slide_plant.h) at 1 kHz; writes the
//                                                 states it fed in and the commands it got, one row per cycle
//   contact_rt_mock replay STATES.csv [options]   feeds a recorded state log back at 1 kHz into a fresh controller and
//                                                 checks that every command is bit-identical to the recorded one
//   options: --policy FILE (else B3d)  --episodes N (record; default 1)  --timing OUT.csv  --fifo PRIO (default 80;
//            0 = normal scheduling)  --cpu K (pin)  --fast (no sleeping: compute time only)  --dither-off
//            record only: --inject-force T N (N added to the wrench's z from T s after the handoff: the force abort)
//                         --inject-nan T (one cycle's wrench x NaN at T s after the handoff: the NaN guard)
//            (the injected states are recorded, so a replay repeats them)
//
// Per cycle, CLOCK_MONOTONIC: t_deadline (the tick), t_obs (the state taken: the wake-up), t_policy_done (after
// ContactRobot::cycle, i.e. the network on a step tick), t_cmd_applied (the command ready for libfranka), and the
// heap allocations in the cycle (operator new counted). Summary: wake-up lateness, compute (t_cmd_applied - t_obs)
// for step and other cycles, overruns (t_cmd_applied after the next tick), allocations inside the episode.

#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <time.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <new>
#include <sstream>
#include <string>
#include <vector>

#include "contact_toy.h"
#include "contact_trial.h"
#include "tilt_slide_plant.h"

static std::atomic<long> g_allocations{0};
void* operator new(std::size_t size) {
  ++g_allocations;
  if (void* p = std::malloc(size ? size : 1)) {
    return p;
  }
  throw std::bad_alloc();
}
void* operator new[](std::size_t size) { return operator new(size); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

namespace {

using contact::ContactRobot;
using contact::CycleCommand;
using contact_toy::kStart;
using tilt_slide::Vector6d;

constexpr int kStateCols = 1 + 3 + 9 + 6 + 6;           // time, p, R (row-major), twist, wrench
constexpr int kCmdCols = 3 + 9 + 1 + 6 + 3 + 4;         // p_d, R_d, force, stiffness, ff, active, rl_tick, phase, finished
const char* kHeader =
    "episode,time,p_x,p_y,p_z,r00,r01,r02,r10,r11,r12,r20,r21,r22,v_x,v_y,v_z,w_x,w_y,w_z,f_x,f_y,f_z,t_x,t_y,t_z,"
    "pd_x,pd_y,pd_z,rd00,rd01,rd02,rd10,rd11,rd12,rd20,rd21,rd22,force,k_x,k_y,k_z,k_rx,k_ry,k_rz,ff_x,ff_y,ff_z,"
    "active,rl_tick,phase,finished";

struct Row {
  int episode = 0;
  double s[kStateCols];
  double c[kCmdCols];
};

struct Tick {
  int episode;
  long k;
  int64_t deadline, obs, policy_done, cmd_applied;  // ns from the run's start
  long allocations;
  int phase, rl_tick;
  bool stepped, in_episode;
};

int64_t nowNs() {
  timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return static_cast<int64_t>(t.tv_sec) * 1000000000LL + t.tv_nsec;
}

timespec toTimespec(int64_t ns) {
  timespec t;
  t.tv_sec = static_cast<time_t>(ns / 1000000000LL);
  t.tv_nsec = static_cast<long>(ns % 1000000000LL);
  return t;
}

struct Options {
  std::string mode, states, policy, timing;
  int episodes = 1, fifo = 80, cpu = -1;
  bool fast = false, dither_off = false;
  double inject_force_t = -1.0, inject_force_n = 0.0, inject_nan_t = -1.0;
};

Options parse(int argc, char** argv) {
  Options o;
  if (argc < 3) {
    throw std::runtime_error("usage: contact_rt_mock record|replay STATES.csv [--policy F] [--episodes N] "
                             "[--timing OUT.csv] [--fifo PRIO] [--cpu K] [--fast] [--dither-off]");
  }
  o.mode = argv[1];
  o.states = argv[2];
  if (o.mode != "record" && o.mode != "replay") {
    throw std::runtime_error("mode is record or replay");
  }
  for (int i = 3; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) {
        throw std::runtime_error(a + " needs a value");
      }
      return argv[++i];
    };
    if (a == "--policy") {
      o.policy = next();
    } else if (a == "--episodes") {
      o.episodes = std::stoi(next());
    } else if (a == "--timing") {
      o.timing = next();
    } else if (a == "--fifo") {
      o.fifo = std::stoi(next());
    } else if (a == "--cpu") {
      o.cpu = std::stoi(next());
    } else if (a == "--fast") {
      o.fast = true;
    } else if (a == "--dither-off") {
      o.dither_off = true;
    } else if (a == "--inject-force") {
      o.inject_force_t = std::stod(next());
      o.inject_force_n = std::stod(next());
    } else if (a == "--inject-nan") {
      o.inject_nan_t = std::stod(next());
    } else {
      throw std::runtime_error("unknown option " + a);
    }
  }
  return o;
}

std::vector<Row> readStates(const std::string& path) {
  std::ifstream f(path);
  if (!f) {
    throw std::runtime_error("cannot read " + path);
  }
  std::string line;
  std::getline(f, line);
  if (line != kHeader) {
    throw std::runtime_error(path + ": not a contact_rt_mock state log (header differs)");
  }
  std::vector<Row> rows;
  while (std::getline(f, line)) {
    if (line.empty()) {
      continue;
    }
    std::stringstream ss(line);
    std::string cell;
    Row r;
    std::getline(ss, cell, ',');
    r.episode = std::stoi(cell);
    for (double& v : r.s) {
      std::getline(ss, cell, ',');
      v = std::strtod(cell.c_str(), nullptr);
    }
    for (double& v : r.c) {
      std::getline(ss, cell, ',');
      v = std::strtod(cell.c_str(), nullptr);
    }
    rows.push_back(r);
  }
  return rows;
}

void writeStates(const std::string& path, const std::vector<Row>& rows) {
  FILE* f = std::fopen(path.c_str(), "w");
  if (!f) {
    throw std::runtime_error("cannot write " + path);
  }
  std::fprintf(f, "%s\n", kHeader);
  for (const Row& r : rows) {
    std::fprintf(f, "%d", r.episode);
    for (double v : r.s) {
      std::fprintf(f, ",%.17g", v);
    }
    for (double v : r.c) {
      std::fprintf(f, ",%.17g", v);
    }
    std::fprintf(f, "\n");
  }
  std::fclose(f);
}

void packState(Row& r, double time, const Eigen::Vector3d& p, const Eigen::Matrix3d& R, const Vector6d& twist,
               const Vector6d& wrench) {
  r.s[0] = time;
  for (int i = 0; i < 3; ++i) r.s[1 + i] = p(i);
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) r.s[4 + 3 * i + j] = R(i, j);
  for (int i = 0; i < 6; ++i) r.s[13 + i] = twist(i);
  for (int i = 0; i < 6; ++i) r.s[19 + i] = wrench(i);
}

void unpackState(const Row& r, double& time, Eigen::Vector3d& p, Eigen::Matrix3d& R, Vector6d& twist,
                 Vector6d& wrench) {
  time = r.s[0];
  for (int i = 0; i < 3; ++i) p(i) = r.s[1 + i];
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) R(i, j) = r.s[4 + 3 * i + j];
  for (int i = 0; i < 6; ++i) twist(i) = r.s[13 + i];
  for (int i = 0; i < 6; ++i) wrench(i) = r.s[19 + i];
}

// The command peg_search applies this cycle (its callback's merge): the episode's target, stiffness and the force
// (tilt_slide's bias press minus the episode's z feed-forward) while active; tilt_slide's otherwise.
void packCommand(double* c, const tilt_slide::Command& ts_cmd, const CycleCommand& cmd, double bias_press,
                 const contact::Vec6& nominal) {
  const Eigen::Vector3d p_d = cmd.active ? cmd.p_d : ts_cmd.p_d;
  const Eigen::Matrix3d R_d = cmd.active ? cmd.rotation_d : ts_cmd.rotation_d;
  const double force = cmd.active ? bias_press - cmd.feed_forward.z() : ts_cmd.force;
  const contact::Vec6 k = cmd.active ? cmd.stiffness : nominal;
  for (int i = 0; i < 3; ++i) c[i] = p_d(i);
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) c[3 + 3 * i + j] = R_d(i, j);
  c[12] = force;
  for (int i = 0; i < 6; ++i) c[13 + i] = k(i);
  for (int i = 0; i < 3; ++i) c[19 + i] = cmd.feed_forward(i);
  c[22] = cmd.active ? 1.0 : 0.0;
  c[23] = cmd.rl_tick;
  c[24] = ts_cmd.phase;
  c[25] = ts_cmd.finished ? 1.0 : 0.0;
}

void setupRealtime(const Options& o) {
  if (mlockall(MCL_CURRENT | MCL_FUTURE) != 0) {
    std::fprintf(stderr, "[mock] warning: mlockall failed (%s)\n", std::strerror(errno));
  }
  if (o.cpu >= 0) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(o.cpu, &set);
    if (pthread_setaffinity_np(pthread_self(), sizeof(set), &set) != 0) {
      std::fprintf(stderr, "[mock] warning: could not pin to CPU %d\n", o.cpu);
    }
  }
  if (o.fifo > 0) {
    sched_param sp{};
    sp.sched_priority = o.fifo;
    const int err = pthread_setschedparam(pthread_self(), SCHED_FIFO, &sp);
    if (err != 0) {
      std::fprintf(stderr, "[mock] warning: SCHED_FIFO %d refused (%s): timings are not real-time\n", o.fifo,
                   std::strerror(err));
    }
  }
}

double quantile(std::vector<double> v, double q) {
  if (v.empty()) {
    return 0.0;
  }
  std::sort(v.begin(), v.end());
  return v[static_cast<size_t>(q * (v.size() - 1))];
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const Options o = parse(argc, argv);
    std::unique_ptr<contact::PolicyFile> policy;
    contact::ControllerConfig cc = contact_toy::b3dConfig();
    std::shared_ptr<const contact::Network> net;
    if (!o.policy.empty()) {
      policy = std::make_unique<contact::PolicyFile>(o.policy);
      cc = contact::configFromPolicy(*policy, "round");
      net = policy->sharedNetwork();
    }
    if (o.dither_off) {
      cc.prim.dither_tilt = 0.0;
    }
    const contact::RobotConfig rc;
    std::vector<Row> recorded;
    if (o.mode == "replay") {
      recorded = readStates(o.states);
      if (recorded.empty()) {
        throw std::runtime_error(o.states + " has no rows");
      }
    }
    const int episodes = o.mode == "replay" ? recorded.back().episode + 1 : o.episodes;
    std::vector<Row> rows;
    std::vector<Tick> ticks;
    const size_t reserve = o.mode == "replay" ? recorded.size() : static_cast<size_t>(episodes) * 60000;
    rows.reserve(o.mode == "record" ? reserve : 0);
    ticks.reserve(reserve);
    setupRealtime(o);

    const double dt = 0.001;
    const int64_t period = 1000000;  // ns
    double max_cmd_diff = 0.0;
    long diff_rows = 0, replay_index = 0;
    std::vector<std::string> outcomes;
    const int64_t t0 = nowNs();
    int64_t deadline = t0;
    for (int e = 0; e < episodes; ++e) {
      tilt_slide_test::Plant plant;
      tilt_slide::Command c{};
      tilt_slide::TiltSlide ts(contact_toy::searchConfig(), plant.p, plant.rotation(kStart));
      ContactRobot robot(cc, net, contact_toy::plantShape(ts, 0.0), rc);
      robot.checkLead(ts);
      Eigen::Vector3d previous = plant.p;
      double time = 0.0;
      long k = 0;
      int last_tick = -1;
      bool nan_injected = false;
      deadline = nowNs();  // the episode's setup is outside the 1 kHz grid
      while (!c.finished) {
        deadline += period;
        if (!o.fast) {
          const timespec ts_deadline = toTimespec(deadline);
          clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts_deadline, nullptr);
        }
        Tick tick{};
        tick.episode = e;
        tick.k = k;
        tick.deadline = deadline - t0;
        const long alloc0 = g_allocations.load(std::memory_order_relaxed);
        tick.obs = nowNs() - t0;
        // the state of this cycle
        Eigen::Vector3d p;
        Eigen::Matrix3d R;
        Vector6d twist = Vector6d::Zero(), wrench = Vector6d::Zero();
        if (o.mode == "record") {
          time += dt;
          p = plant.p;
          R = plant.rotation(kStart);
          twist.head<3>() = (plant.p - previous) / dt;
          previous = plant.p;
          wrench(2) = plant.f_ext_z(c);
          if (robot.begun()) {
            const double since = time - robot.tHandoff();
            if (o.inject_force_t >= 0.0 && since >= o.inject_force_t) {
              wrench(2) += o.inject_force_n;
            }
            if (o.inject_nan_t >= 0.0 && since >= o.inject_nan_t && !nan_injected) {
              wrench(0) = std::numeric_limits<double>::quiet_NaN();  // one cycle, the first at or after T
              nan_injected = true;
            }
          }
        } else {
          if (replay_index >= static_cast<long>(recorded.size()) || recorded[replay_index].episode != e) {
            throw std::runtime_error("replay: the controller runs longer than the log (episode " +
                                     std::to_string(e) + ", cycle " + std::to_string(k) + ")");
          }
          unpackState(recorded[replay_index], time, p, R, twist, wrench);
        }
        ts.observeWrench(wrench);
        const CycleCommand& cmd = robot.cycle(ts, time, p, R, twist, wrench);
        tick.policy_done = nowNs() - t0;
        c = ts.step(dt, p, R, twist, wrench(2));
        double command[kCmdCols];
        packCommand(command, c, cmd, ts.biasPress(), rc.stiffness);
        tick.cmd_applied = nowNs() - t0;
        tick.allocations = g_allocations.load(std::memory_order_relaxed) - alloc0;
        tick.phase = c.phase;
        tick.rl_tick = cmd.rl_tick;
        tick.stepped = cmd.active && cmd.rl_tick != last_tick;
        tick.in_episode = robot.begun() && !robot.ended();
        if (cmd.active) {
          last_tick = cmd.rl_tick;
        }
        ticks.push_back(tick);
        // outside the timed section: the plant, the log
        if (o.mode == "record") {
          Row r;
          r.episode = e;
          packState(r, time, p, R, twist, wrench);
          std::memcpy(r.c, command, sizeof(command));
          rows.push_back(r);
          tilt_slide::Command applied = c;
          if (cmd.active) {
            applied.p_d = cmd.p_d;
            applied.rotation_d = cmd.rotation_d;
            applied.force = ts.biasPress() - cmd.feed_forward.z();
          }
          if (!applied.p_d.allFinite()) {
            applied = c;  // never feed the plant a NaN target (the controller has faulted by then)
          }
          plant.step(dt, applied, kStart);
        } else {
          const Row& r = recorded[replay_index++];
          double d = 0.0;
          for (int i = 0; i < kCmdCols; ++i) {
            d = std::max(d, std::abs(command[i] - r.c[i]));
          }
          max_cmd_diff = std::max(max_cmd_diff, d);
          diff_rows += d != 0.0;
        }
        if (++k > 600000) {
          throw std::runtime_error("episode " + std::to_string(e) + " still running after 600 s");
        }
      }
      if (o.mode == "replay" && replay_index < static_cast<long>(recorded.size()) &&
          recorded[replay_index].episode == e) {
        throw std::runtime_error("replay: the controller finished before the log's episode " + std::to_string(e));
      }
      int clamped = 0;
      for (const auto& r : robot.steps()) {
        clamped += r.out.clamped;
      }
      outcomes.push_back(std::string(tilt_slide::outcomeName(robot.outcome())) +
                         (robot.endFault() ? std::string(" ") + contact::faultName(robot.endFault()) : "") + ", " +
                         std::to_string(robot.steps().size()) + " steps (" + std::to_string(clamped) +
                         " hold-clamped), end at " + std::to_string(robot.tEnd() - robot.tHandoff()) +
                         " s after the handoff, tilt_slide " +
                         (ts.outcomes().empty() ? std::string("-") : tilt_slide::outcomeName(ts.outcomes().back())) +
                         " (phase " + std::to_string(c.phase) + "), " + std::to_string(k) + " cycles");
    }
    munlockall();
    if (o.mode == "record") {
      writeStates(o.states, rows);
    }
    if (!o.timing.empty()) {
      FILE* f = std::fopen(o.timing.c_str(), "w");
      if (!f) {
        throw std::runtime_error("cannot write " + o.timing);
      }
      std::fprintf(f, "episode,k,t_deadline_us,t_obs_us,t_policy_done_us,t_cmd_applied_us,allocations,phase,rl_tick,"
                      "stepped,in_episode\n");
      for (const Tick& t : ticks) {
        std::fprintf(f, "%d,%ld,%.3f,%.3f,%.3f,%.3f,%ld,%d,%d,%d,%d\n", t.episode, t.k, t.deadline * 1e-3,
                     t.obs * 1e-3, t.policy_done * 1e-3, t.cmd_applied * 1e-3, t.allocations, t.phase, t.rl_tick,
                     t.stepped, t.in_episode);
      }
      std::fclose(f);
    }
    // summary
    std::vector<double> late, step_us, other_us, policy_us;
    long overruns = 0, alloc_episode = 0, alloc_ticks_episode = 0, alloc_total = 0, alloc_step_ticks = 0;
    for (const Tick& t : ticks) {
      late.push_back((t.obs - t.deadline) * 1e-3);
      const double compute = (t.cmd_applied - t.obs) * 1e-3;
      (t.stepped ? step_us : other_us).push_back(compute);
      if (t.stepped) {
        policy_us.push_back((t.policy_done - t.obs) * 1e-3);
        alloc_step_ticks += t.allocations > 0;
      }
      overruns += t.cmd_applied > t.deadline + period;
      alloc_total += t.allocations;
      if (t.in_episode) {
        alloc_episode += t.allocations;
        alloc_ticks_episode += t.allocations > 0;
      }
    }
    std::printf("[mock] %s %s, %s, %d episode(s), %zu cycles, %s\n", o.mode.c_str(), o.states.c_str(),
                o.policy.empty() ? "B3d" : ("policy " + o.policy).c_str(), episodes, ticks.size(),
                o.fast ? "fast (no sleep)" : (o.fifo > 0 ? "SCHED_FIFO 1 kHz" : "normal scheduling 1 kHz"));
    for (size_t i = 0; i < outcomes.size(); ++i) {
      std::printf("[mock]   episode %zu: %s\n", i, outcomes[i].c_str());
    }
    if (!o.fast) {
      std::printf("[mock] wake-up late (us): p50 %.1f p99 %.1f p99.9 %.1f max %.1f\n", quantile(late, 0.5),
                  quantile(late, 0.99), quantile(late, 0.999), quantile(late, 1.0));
    }
    std::printf("[mock] compute t_obs -> t_cmd_applied (us): step cycles (%zu) p50 %.1f p99 %.1f max %.1f; "
                "other cycles p50 %.1f p99 %.1f max %.1f\n",
                step_us.size(), quantile(step_us, 0.5), quantile(step_us, 0.99), quantile(step_us, 1.0),
                quantile(other_us, 0.5), quantile(other_us, 0.99), quantile(other_us, 1.0));
    std::printf("[mock] step cycles t_obs -> t_policy_done (us): p50 %.1f max %.1f\n", quantile(policy_us, 0.5),
                quantile(policy_us, 1.0));
    std::printf("[mock] overruns (command after the next tick): %ld\n", overruns);
    std::printf("[mock] heap allocations: %ld in all cycles; inside the episode %ld (in %ld cycles; %ld step "
                "cycles)\n",
                alloc_total, alloc_episode, alloc_ticks_episode, alloc_step_ticks);
    if (o.mode == "replay") {
      std::printf("[mock] replay: commands vs the recorded ones: max |diff| %.3g, %ld rows differ -> %s\n",
                  max_cmd_diff, diff_rows, diff_rows == 0 ? "bit-identical" : "DIFFERENT");
      return diff_rows == 0 && overruns == 0 ? 0 : 1;
    }
    return overruns == 0 ? 0 : 1;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "contact_rt_mock: %s\n", e.what());
    return 2;
  }
}
