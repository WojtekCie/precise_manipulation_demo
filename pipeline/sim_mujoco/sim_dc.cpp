// peg_search tilt-slide against MuJoCo (2026-12-17; no robot): the DC-jack demo's physics simulation.
//
//   sim_dc --scene scene.xml --out run.csv --q q1 .. q7 [--max-time s] [--seed n] [--f-noise N] [--f-drift N]
//          [--torque-noise Nm] [--fric-visible 0..1] -- <peg_search's own arguments: robot-ip tilt-slide log.csv options...>
//
// The controller is the robot's: peg_search.cpp's option parser, helpers and result writer are compiled in unchanged
// (build/peg_search_core.inc: peg_search.cpp up to main, without the libfranka headers), the TiltSlide state machine
// (tilt_slide.h) unchanged; the 1 kHz loop below is a copy of peg_search.cpp's tilt-slide callback (the tilt-mode
// parts of `auto callback = [&](const franka::RobotState& state, ...)`: the force guard, the hold stiffness, the
// safety limits and the stiffness law), with libfranka's state and model taken from MuJoCo:
//   - q: MuJoCo's joint angles are the true ones; the robot measures q - --joint-offsets, and peg_search's TCP and
//     Jacobian (arm_angle.h with the offsets, as on the robot) see the true pose;
//   - mass and coriolis: MuJoCo's (the arm's 7 dofs; gravity is compensated by MuJoCo's gravcomp, as the robot does);
//   - O_F_ext_hat_K (ownWrench): pinv(J^T) (tau_J - g) with tau_J the link-side joint torque: the commanded torque
//     less the rotor inertia (armature) and less the share of the joint friction (frictionloss, damping) on the
//     motor's side of the torque sensor (1 - --fric-visible); the rest, on the link's side, the sensors see as an
//     external force (2026-12-16 robot: every descent in the air lags 2-3 mm behind its goal and the estimate moves
//     by 2-7 N with it, the commanded wrench = the measured one: --fric-visible 1, the default);
//     plus white noise (--f-noise, N) and a drifting bias (--f-drift, N per sqrt(s)).
// Writes the run's 1 kHz log in peg_search's format (--out), <out>.live.csv (pipeline/tools/live_plot.py),
// <out>.truth.csv (the plug's true tip, the contact force on the plug, the spring), and --result as peg_search does.

#include "peg_search_core.inc"

#include <mujoco/mujoco.h>

#include <cstdio>
#include <random>

namespace {

struct SimArgs {
  std::string scene, out;
  Vector7d q = Vector7d::Zero();
  bool have_q = false;
  double max_time = 600.0;
  unsigned seed = 1;
  double f_noise = 0.0, f_drift = 0.0, torque_noise = 0.0, fric_visible = 1.0;
  int substeps = 0;  // 0: 1 ms / the model's timestep
};

struct Ids {
  int qadr[7], dadr[7];
  int plug_body, tip_site, hand_tip_site, jack_site, spring_qadr;
  std::vector<int> plug_geoms;
};

}  // namespace

int main(int argc, char** argv) {
  SimArgs a;
  int split = -1;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) {
        std::cerr << arg << " needs a value" << std::endl;
        std::exit(2);
      }
      return argv[++i];
    };
    if (arg == "--") {
      split = i;
      break;
    } else if (arg == "--scene") {
      a.scene = next();
    } else if (arg == "--out") {
      a.out = next();
    } else if (arg == "--q") {
      for (int k = 0; k < 7; ++k) a.q(k) = std::stod(next());
      a.have_q = true;
    } else if (arg == "--max-time") {
      a.max_time = std::stod(next());
    } else if (arg == "--seed") {
      a.seed = static_cast<unsigned>(std::stoul(next()));
    } else if (arg == "--f-noise") {
      a.f_noise = std::stod(next());
    } else if (arg == "--f-drift") {
      a.f_drift = std::stod(next());
    } else if (arg == "--torque-noise") {
      a.torque_noise = std::stod(next());
    } else if (arg == "--fric-visible") {
      a.fric_visible = std::stod(next());
    } else if (arg == "--substeps") {
      a.substeps = std::stoi(next());
    } else {
      std::cerr << "unknown option " << arg << std::endl;
      return 2;
    }
  }
  if (split < 0 || a.scene.empty() || a.out.empty() || !a.have_q) {
    std::cerr << "usage: sim_dc --scene X --out run.csv --q q1..q7 [...] -- <peg_search args>" << std::endl;
    return 2;
  }
  std::vector<char*> pa;
  static char prog[] = "peg_search";
  pa.push_back(prog);
  for (int i = split + 1; i < argc; ++i) pa.push_back(argv[i]);
  if (pa.size() < 4 || std::string(pa[2]) != "tilt-slide") {
    std::cerr << "only tilt-slide is simulated" << std::endl;
    return 2;
  }

  std::string stage = "options";
  std::unique_ptr<tilt_slide::TiltSlide> tilt;
  Options o;
  Eigen::Vector3d result_start = Eigen::Vector3d::Constant(std::nan("")), result_end = result_start;
  mjModel* m = nullptr;
  mjData* d = nullptr;
  try {
    o = parseOptions(static_cast<int>(pa.size()), pa.data());
    stage = "connect";
    char error[1000] = "";
    m = mj_loadXML(a.scene.c_str(), nullptr, error, sizeof error);
    if (!m) fail(std::string("scene: ") + error);
    d = mj_makeData(m);
    Ids ids{};
    for (int k = 0; k < 7; ++k) {
      const int j = mj_name2id(m, mjOBJ_JOINT, ("joint" + std::to_string(k + 1)).c_str());
      if (j < 0) fail("scene: no joint" + std::to_string(k + 1));
      ids.qadr[k] = m->jnt_qposadr[j];
      ids.dadr[k] = m->jnt_dofadr[j];
    }
    ids.plug_body = mj_name2id(m, mjOBJ_BODY, "plug");
    ids.tip_site = mj_name2id(m, mjOBJ_SITE, "plug_tip");
    ids.hand_tip_site = mj_name2id(m, mjOBJ_SITE, "hand_tip");
    ids.jack_site = mj_name2id(m, mjOBJ_SITE, "jack_axis");
    const int spring_j = mj_name2id(m, mjOBJ_JOINT, "spring");
    ids.spring_qadr = spring_j >= 0 ? m->jnt_qposadr[spring_j] : -1;
    for (int g = 0; g < m->ngeom; ++g) {
      if (m->geom_bodyid[g] == ids.plug_body) ids.plug_geoms.push_back(g);
    }
    if (ids.plug_body < 0 || ids.tip_site < 0 || ids.jack_site < 0) fail("scene: no plug / plug_tip / jack_axis");
    const int substeps = a.substeps > 0 ? a.substeps : std::max(1, static_cast<int>(std::lround(0.001 / m->opt.timestep)));
    const double dt = substeps * m->opt.timestep;

    // The robot's own frames: F_T_EE = flangeToTip (peg_search sets NE_T_EE so), q measured = true - offsets.
    const Eigen::Affine3d f_t_ee = flangeToTip(o);
    auto qTrue = [&]() {
      Vector7d q;
      for (int k = 0; k < 7; ++k) q(k) = d->qpos[ids.qadr[k]];
      return q;
    };
    auto dqTrue = [&]() {
      Vector7d v;
      for (int k = 0; k < 7; ++k) v(k) = d->qvel[ids.dadr[k]];
      return v;
    };
    for (int k = 0; k < 7; ++k) d->qpos[ids.qadr[k]] = a.q(k) + o.joint_offsets(k);
    mj_forward(m, d);
    {
      // MuJoCo's hand tip against peg_search's FK (the same nominal Panda kinematics: they must agree).
      const Eigen::Affine3d fk = arm_angle::tcp(qTrue(), f_t_ee);
      const Eigen::Vector3d site(d->site_xpos[3 * ids.hand_tip_site], d->site_xpos[3 * ids.hand_tip_site + 1],
                                 d->site_xpos[3 * ids.hand_tip_site + 2]);
      const double off = (fk.translation() - site).norm();
      std::cout << "sim: MuJoCo hand tip vs peg_search FK " << off * 1e3 << " mm" << std::endl;
      if (off > 2e-4) fail("sim: MuJoCo's Panda kinematics differ from arm_angle.h's by " + std::to_string(off * 1e3) + " mm");
    }

    const Vector7d full_joint_gain = (Vector7d() << 75.0, 75.0, 50.0, 50.0, 40.0, 25.0, 25.0).finished();
    const Vector7d joint_gain = o.nullspace_scale * full_joint_gain;
    const Vector7d joint_damping = (1.5 * 2.0 * full_joint_gain.array().sqrt()).matrix();
    auto tcpOf = [&](const Vector7d& q_meas) -> Eigen::Affine3d { return arm_angle::tcp(q_meas + o.joint_offsets, f_t_ee); };
    auto jacOf = [&](const Vector7d& q_meas) -> arm_angle::Matrix67d {
      return arm_angle::jacobian(q_meas + o.joint_offsets, f_t_ee);
    };

    std::mt19937 rng(a.seed);
    std::normal_distribution<double> gauss(0.0, 1.0);
    Vector7d tau_link = Vector7d::Zero();  // tau_J - g of the last physics step
    Eigen::Vector3d f_drift = Eigen::Vector3d::Zero();
    auto ownWrench = [&](const Vector7d& q_meas) -> Vector6d {
      const arm_angle::Matrix67d j = jacOf(q_meas);
      Vector7d tau = tau_link;
      if (a.torque_noise > 0.0) {
        for (int k = 0; k < 7; ++k) tau(k) += a.torque_noise * gauss(rng);
      }
      const Eigen::Matrix<double, 6, 6> jjt = j * j.transpose();
      Vector6d w = jjt.ldlt().solve(j * tau);
      for (int k = 0; k < 3; ++k) w(k) += f_drift(k) + a.f_noise * gauss(rng);
      return w;
    };

    const Vector7d start_q = qTrue() - o.joint_offsets;
    const Eigen::Affine3d start = tcpOf(start_q);
    const Eigen::Vector3d start_p = start.translation();
    const Eigen::Matrix3d start_rotation = start.linear();
    result_start = result_end = start_p;
    tilt = std::make_unique<tilt_slide::TiltSlide>(o.tilt, start_p, start_rotation);

    std::FILE* log = std::fopen(a.out.c_str(), "w");
    if (!log) fail("cannot write " + a.out);
    std::fprintf(log, "time,traj_time,phase,segment,press");
    for (const char* name : {"q", "dq", "tau_J", "tau_d"})
      for (int k = 0; k < 7; ++k) std::fprintf(log, ",%s%d", name, k);
    std::fprintf(log, ",p_x,p_y,p_z,r_x,r_y,r_z,p_d_x,p_d_y,p_d_z,r_d_x,r_d_y,r_d_z,f_ext_fx,f_ext_fy,f_ext_fz,f_ext_tx,"
                      "f_ext_ty,f_ext_tz,psi,psi_d\n");
    const std::string stem = a.out.size() > 4 && a.out.substr(a.out.size() - 4) == ".csv" ? a.out.substr(0, a.out.size() - 4) : a.out;
    std::FILE* live = std::fopen((stem + ".live.csv").c_str(), "w");
    std::FILE* truth = std::fopen((stem + ".truth.csv").c_str(), "w");
    std::FILE* qlog = std::fopen((stem + ".qpos.csv").c_str(), "w");  // the scene's state at 50 Hz (render.py)
    std::fprintf(live, "t,phase,line,tip_z_mm,goal_z_mm,board_z_mm,lead_z_mm,hole_dip_mm,along_n,across_n,down_n\n");
    std::fprintf(truth, "t,phase,tip_x,tip_y,tip_z,tip_j_x,tip_j_y,tip_j_z,axis_tilt_deg,contact_fx,contact_fy,contact_fz,"
                        "n_contacts,spring_mm,grasp_x_mm,grasp_y_mm,grasp_z_mm,grasp_rx_deg,grasp_ry_deg,grasp_rz_deg\n");

    // The tilt-mode state of peg_search's callback.
    double time = 0.0;
    int tilt_phase = 0, tilt_line = 0;
    bool tilt_finished = false;
    Eigen::Vector3d f_bias = Eigen::Vector3d::Zero(), f_filt = Eigen::Vector3d::Zero();
    bool f_bias_set = false;
    double over_time = 0.0, hold_k_blend = 0.0;
    const bool force_guard = (o.force_search_xy > 0.0 || o.force_search_z > 0.0 || o.force_hold_xy > 0.0 ||
                              o.force_hold_z > 0.0 || o.force_air > 0.0 || o.force_display > 0.0);
    std::vector<mjtNum> full_m(static_cast<size_t>(m->nv) * m->nv);
    long tick = 0;
    stage = "run";
    std::cout << "sim: dt " << dt * 1e3 << " ms (" << substeps << " x " << m->opt.timestep * 1e3 << " ms), start tip "
              << start_p.transpose() << std::endl;

    while (!tilt_finished) {
      if (time > a.max_time) fail("sim: --max-time reached");
      time += dt;
      ++tick;
      const Vector7d q = qTrue() - o.joint_offsets;  // what the robot measures
      const Vector7d dq = dqTrue();
      mj_fullM(m, d, full_m.data());
      Matrix7d mass;
      Vector7d coriolis;
      for (int r = 0; r < 7; ++r) {
        for (int c = 0; c < 7; ++c) mass(r, c) = full_m[static_cast<size_t>(ids.dadr[r]) * m->nv + ids.dadr[c]];
        coriolis(r) = d->qfrc_bias[ids.dadr[r]] - d->qfrc_gravcomp[ids.dadr[r]];
      }
      const arm_angle::Matrix67d jacobian = jacOf(q);
      const Eigen::Affine3d transform = tcpOf(q);
      const Eigen::Vector3d p = transform.translation();
      result_end = p;
      const Vector6d twist = jacobian * dq;
      const Vector6d own = ownWrench(q);

      // ---- copy of peg_search.cpp's callback, tilt mode ----
      Eigen::Vector3d p_d;
      Eigen::Matrix3d rotation_d;
      Vector6d twist_d = Vector6d::Zero();
      double force = 0.0;
      const tilt_slide::Command command = tilt->step(dt, p, transform.linear(), twist, own(2));
      p_d = command.p_d;
      rotation_d = command.rotation_d;
      twist_d = command.twist_d;
      force = command.force;
      tilt_phase = command.phase;
      tilt_line = command.line;
      tilt_finished = command.finished;
      double along = 0.0, across = 0.0, down = 0.0;
      if (force_guard) {
        const Eigen::Vector3d f = own.head<3>();
        const bool still_air = tilt_phase == tilt_slide::kTare || tilt_phase == tilt_slide::kTilt;
        if (!f_bias_set) {
          f_bias = f;
          f_bias_set = true;
        } else if (still_air) {
          f_bias += (f - f_bias) * std::min(1.0, dt / 0.3);
        }
        f_filt += ((f - f_bias) - f_filt) * std::min(1.0, dt / 0.02);
        const Eigen::Vector3d dd = tilt->slideDir();
        const Eigen::Vector3d aa = Eigen::Vector3d::UnitZ().cross(dd);
        along = f_filt.dot(dd);
        across = f_filt.dot(aa);
        const double lateral = f_filt.head<2>().norm();
        down = -f_filt.z();
        const bool hold_phase = tilt_phase == tilt_slide::kUpright || tilt_phase == tilt_slide::kHold ||
                                tilt_phase == tilt_slide::kRelease || tilt_phase == tilt_slide::kRetry;
        const bool air_phase = tilt_phase == tilt_slide::kMove || tilt_phase == tilt_slide::kTilt ||
                               tilt_phase == tilt_slide::kLift || tilt_phase == tilt_slide::kTare ||
                               tilt_phase == tilt_slide::kDone;
        const double lim_xy = air_phase ? o.force_air : hold_phase ? o.force_hold_xy : o.force_search_xy;
        const double lim_z = air_phase ? o.force_air : hold_phase ? o.force_hold_z : o.force_search_z;
        const bool freeze_mode = o.upright_max_lateral > 0.0 && hold_phase;
        if (freeze_mode && tilt_phase == tilt_slide::kUpright && lateral > o.upright_max_lateral) {
          tilt->freezeUpright();
        }
        const bool over = (!freeze_mode && lim_xy > 0.0 &&
                           (std::abs(along) > lim_xy || std::abs(across) > lim_xy || lateral > lim_xy)) ||
                          (lim_z > 0.0 && std::abs(down) > lim_z);
        over_time = over ? over_time + dt : 0.0;
        if (over_time >= 0.03) {
          char text[300];
          std::snprintf(text, sizeof text,
                        "force limit (phase %d, line %d): along %.1f, across %.1f, lateral %.1f N (limit %.1f); "
                        "down %.1f N (limit %.1f), over it for 30 ms: stopped",
                        tilt_phase, tilt_line, along, across, lateral, lim_xy, down, lim_z);
          fail(text);
        }
      }
      if ((p - p_d).head<2>().norm() > o.max_lateral_error) {
        fail("lateral tracking error above --max-lateral-error");
      }
      if (p.z() < start_p.z() - o.max_descent) {
        fail("tip below the start height by more than --max-descent");
      }
      Vector6d error;
      error.head<3>() = p - p_d;
      Eigen::Quaterniond orientation(transform.linear());
      const Eigen::Quaterniond orientation_d(rotation_d);
      if (orientation_d.coeffs().dot(orientation.coeffs()) < 0.0) {
        orientation.coeffs() = -orientation.coeffs();
      }
      const Eigen::Quaterniond error_quaternion(orientation.inverse() * orientation_d);
      error.tail<3>() << error_quaternion.x(), error_quaternion.y(), error_quaternion.z();
      error.tail<3>() = -transform.linear() * error.tail<3>();
      const Matrix7d mass_inverse = mass.ldlt().solve(Matrix7d::Identity());
      Matrix6d task_inertia_inverse = jacobian * mass_inverse * jacobian.transpose();
      task_inertia_inverse = 0.5 * (task_inertia_inverse + task_inertia_inverse.transpose());
      const Eigen::LDLT<Matrix6d> task_inertia_ldlt(task_inertia_inverse);
      if (task_inertia_ldlt.info() != Eigen::Success || !task_inertia_ldlt.isPositive()) {
        fail("task inertia not positive definite (near a singularity)");
      }
      const Matrix6d task_inertia = task_inertia_ldlt.solve(Matrix6d::Identity());
      if (twist.head<3>().norm() > o.max_tip_speed) {
        fail("tip speed " + std::to_string(twist.head<3>().norm()) + " m/s above --max-tip-speed");
      }
      const bool upright_rot = tilt_phase == tilt_slide::kUpright && o.max_upright_rot_speed > 0.0;
      const double rot_limit = upright_rot ? std::max(o.max_rot_speed, o.max_upright_rot_speed) : o.max_rot_speed;
      if (twist.tail<3>().norm() > rot_limit) {
        fail("rotation speed " + std::to_string(twist.tail<3>().norm()) + " rad/s above " +
             (upright_rot ? "--max-upright-rot-speed" : "--max-rot-speed"));
      }
      if (dq.cwiseAbs().maxCoeff() > o.max_joint_speed) {
        fail("joint speed " + std::to_string(dq.cwiseAbs().maxCoeff()) + " rad/s above --max-joint-speed");
      }
      Vector6d wrench;
      {
        Vector6d scaled = error;
        scaled.tail<3>() *= 2.0;
        Vector6d k = o.stiffness;
        if (o.hold_stiffness.minCoeff() > 0.0) {
          const bool in_hold = tilt_phase == tilt_slide::kHold || tilt_phase == tilt_slide::kRetry;
          hold_k_blend = std::clamp(hold_k_blend + (in_hold ? dt : -dt) / 0.3, 0.0, 1.0);
          k = o.stiffness + hold_k_blend * (o.hold_stiffness - o.stiffness);
        }
        const Vector6d damping = 2.0 * o.damping_ratio * (k.cwiseProduct(task_inertia.diagonal())).array().sqrt();
        wrench = -k.cwiseProduct(scaled) - damping.cwiseProduct(twist - twist_d);
      }
      wrench(2) -= force;
      Vector7d tau_d = jacobian.transpose() * wrench + coriolis;
      const Eigen::Matrix<double, 7, 6> jacobian_bar = mass_inverse * jacobian.transpose() * task_inertia;
      const Matrix7d nullspace = Matrix7d::Identity() - jacobian.transpose() * jacobian_bar.transpose();
      tau_d += nullspace * (joint_gain.cwiseProduct(start_q - q) - joint_damping.cwiseProduct(dq));
      // ---- end of the copy ----

      // The robot: the torques for dt (MuJoCo's gravcomp is the robot's gravity), then the sensors.
      for (int k = 0; k < 7; ++k) d->ctrl[k] = tau_d(k);
      Vector7d fric = Vector7d::Zero();
      for (int s = 0; s < substeps; ++s) {
        mj_step(m, d);
      }
      for (int i = 0; i < d->nefc; ++i) {
        if (d->efc_type[i] == mjCNSTR_FRICTION_DOF) {
          for (int k = 0; k < 7; ++k) {
            if (d->efc_id[i] == ids.dadr[k]) fric(k) += d->efc_force[i];
          }
        }
      }
      for (int k = 0; k < 7; ++k) {
        const int v = ids.dadr[k];
        tau_link(k) = d->qfrc_actuator[v] + (1.0 - a.fric_visible) * (d->qfrc_damper[v] + fric(k)) -
                      m->dof_armature[v] * d->qacc[v];
      }
      if (a.f_drift > 0.0) {
        for (int k = 0; k < 3; ++k) f_drift(k) += a.f_drift * std::sqrt(dt) * gauss(rng);
      }

      // Logs: peg_search's 1 kHz log; the live view at 50 Hz; the truth at 100 Hz.
      std::fprintf(log, "%.3f,0,%d,%d,%.6g", time, tilt_phase, tilt_line, force);
      for (int k = 0; k < 7; ++k) std::fprintf(log, ",%.9g", q(k));
      for (int k = 0; k < 7; ++k) std::fprintf(log, ",%.9g", dq(k));
      for (int k = 0; k < 7; ++k) std::fprintf(log, ",%.6g", tau_link(k) + d->qfrc_gravcomp[ids.dadr[k]]);
      for (int k = 0; k < 7; ++k) std::fprintf(log, ",%.6g", tau_d(k));
      const Eigen::Vector3d r = vectorFromRotation(transform.linear() * start_rotation.transpose());
      const Eigen::Vector3d r_d = vectorFromRotation(rotation_d * start_rotation.transpose());
      std::fprintf(log, ",%.9g,%.9g,%.9g,%.6g,%.6g,%.6g,%.9g,%.9g,%.9g,%.6g,%.6g,%.6g", p.x(), p.y(), p.z(), r.x(), r.y(),
                   r.z(), p_d.x(), p_d.y(), p_d.z(), r_d.x(), r_d.y(), r_d.z());
      for (int k = 0; k < 6; ++k) std::fprintf(log, ",%.6g", own(k));
      std::fprintf(log, ",%.6g,nan\n", arm_angle::psi(q + o.joint_offsets));
      if (tick % 20 == 0) {
        std::fprintf(live, "%.3f,%d,%d,%.4f,%.4f,%.4f,%.4f,%.4f,%.2f,%.2f,%.2f\n", time, tilt_phase, tilt_line,
                     p.z() * 1e3, p_d.z() * 1e3, tilt->boardZ() * 1e3, tilt->leadZ() * 1e3, tilt->holeDip() * 1e3,
                     along, across, down);
      }
      if (tick % 20 == 0) {
        std::fprintf(qlog, "%.3f,%d", time, tilt_phase);
        for (int k = 0; k < m->nq; ++k) std::fprintf(qlog, ",%.8g", d->qpos[k]);
        std::fprintf(qlog, "\n");
      }
      if (tick % 10 == 0) {
        const mjtNum* ts = d->site_xpos + 3 * ids.tip_site;
        const mjtNum* js = d->site_xpos + 3 * ids.jack_site;
        const mjtNum* jr = d->site_xmat + 9 * ids.jack_site;
        const mjtNum* tr = d->site_xmat + 9 * ids.tip_site;
        double rel[3] = {ts[0] - js[0], ts[1] - js[1], ts[2] - js[2]}, loc[3];
        for (int i = 0; i < 3; ++i) loc[i] = jr[i] * rel[0] + jr[3 + i] * rel[1] + jr[6 + i] * rel[2];
        // The plug's axis (site z) against the jack's normal (its z), deg.
        const double cosang = tr[2] * jr[2] + tr[5] * jr[5] + tr[8] * jr[8];
        double fc[3] = {0, 0, 0};
        int nc = 0;
        for (int i = 0; i < d->ncon; ++i) {
          const mjContact& con = d->contact[i];
          const bool g1 = m->geom_bodyid[con.geom[0]] == ids.plug_body, g2 = m->geom_bodyid[con.geom[1]] == ids.plug_body;
          if (!g1 && !g2) continue;
          mjtNum cf[6];
          mj_contactForce(m, d, i, cf);
          // cf in the contact frame (normal first); to world, the force on geom[1]'s body (the plug if g2).
          double w[3];
          for (int k = 0; k < 3; ++k) w[k] = con.frame[k] * cf[0] + con.frame[3 + k] * cf[1] + con.frame[6 + k] * cf[2];
          const double sgn = g2 ? 1.0 : -1.0;
          for (int k = 0; k < 3; ++k) fc[k] += sgn * w[k];
          ++nc;
        }
        int gq = m->jnt_qposadr[mj_name2id(m, mjOBJ_JOINT, "grasp_t0")];
        std::fprintf(truth, "%.3f,%d,%.7f,%.7f,%.7f,%.7f,%.7f,%.7f,%.3f,%.3f,%.3f,%.3f,%d,%.4f,%.4f,%.4f,%.4f,%.3f,%.3f,%.3f\n",
                     time, tilt_phase, ts[0], ts[1], ts[2], loc[0], loc[1], loc[2],
                     std::acos(std::clamp(std::abs(cosang), 0.0, 1.0)) * 180.0 / M_PI, fc[0], fc[1], fc[2], nc,
                     ids.spring_qadr >= 0 ? d->qpos[ids.spring_qadr] * 1e3 : 0.0, d->qpos[gq] * 1e3,
                     d->qpos[gq + 1] * 1e3, d->qpos[gq + 2] * 1e3, d->qpos[gq + 3] * 180 / M_PI,
                     d->qpos[gq + 4] * 180 / M_PI, d->qpos[gq + 5] * 180 / M_PI);
      }
      if (tick % 5000 == 0) {
        std::cout << "sim t " << time << " s, phase " << tilt_phase << ", line " << tilt_line << ", tip z "
                  << (p.z() - tilt->boardZ()) * 1e3 << " mm over the board" << std::endl;
      }
    }
    std::fclose(log);
    std::fclose(live);
    std::fclose(truth);
    std::fclose(qlog);
    stage = "done";
    std::cout << "sim: finished at " << time << " s; outcomes:";
    for (int outcome : tilt->outcomes()) std::cout << " " << tilt_slide::outcomeName(outcome);
    std::cout << "; step-overs " << tilt->steps() << ", pin stalls " << tilt->pinStalls() << ", upright freezes "
              << tilt->uprightFreezes() << std::endl;
    writeResult(o.result_path, tilt.get(), stage, "", result_start, result_end);
  } catch (const std::exception& e) {
    std::cout << "sim: stopped (" << stage << "): " << e.what() << std::endl;
    if (tilt) {
      std::cout << "sim: outcomes:";
      for (int outcome : tilt->outcomes()) std::cout << " " << tilt_slide::outcomeName(outcome);
      std::cout << "; step-overs " << tilt->steps() << ", pin stalls " << tilt->pinStalls() << ", upright freezes "
                << tilt->uprightFreezes() << std::endl;
    }
    writeResult(o.result_path, tilt.get(), stage, e.what(), result_start, result_end);
    if (d) mj_deleteData(d);
    if (m) mj_deleteModel(m);
    return 1;
  }
  mj_deleteData(d);
  mj_deleteModel(m);
  return 0;
}
