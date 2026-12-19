// The flat search for the DC jack (tilt_slide.h find_only, 2026-12-18) against a geometric plant (no robot):
//   ./flat_find_test [--mc <runs> <seed>] [--trace]
// The slide runs along +x here, which is the board's +y: from the housing's wide bottom strip over the barrel. About the
// barrel's axis the housing is x -6.3..4.3, y -4.3..4.3 mm (CAD), its top h above the metal (z 0), the barrel 3.246 mm in
// radius with its mouth rounded out to 3.396 mm, the centre pin's 1 mm dome flush with the top, the contact spring 4.7 mm
// down. The housing (with all of it) may be tilted. The plug's face is an annulus (bore 1.05-1.095, sleeve 2.71 mm),
// sampled; it may lean against what the controller thinks (the lean's calibration error).
// Contact: z is a mass on the impedance's spring and damper with joint friction, stopped by the highest support under
// the face; xy creeps once the spring beats the friction on the face, the slope and the joints; a steeper step is a wall.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "tilt_slide.h"

namespace {

struct World {
  Eigen::Vector2d c{0.0, 0.0};          // the barrel's axis
  double h = 0.0006;                    // the housing's top at the axis above the metal
  Eigen::Vector2d slope{0.0, 0.0};      // the housing's tilt (dz/dx, dz/dy)
  bool hole = true;
  double pin_proud = 0.0;

  double top(const Eigen::Vector2d& q) const {
    const Eigen::Vector2d r = q - c;
    const double tilt = slope.dot(r);
    if (r.x() < -0.0063 || r.x() > 0.0043 || std::abs(r.y()) > 0.0043) {
      return tilt;  // the metal, parallel to the housing
    }
    if (!hole) {
      return h + tilt;
    }
    static const double R[] = {0.003396, 0.003390, 0.003308, 0.003268, 0.003250, 0.003246};
    static const double D[] = {0.0, 0.000008, 0.000054, 0.000104, 0.000154, 0.0002};
    const double rho = r.norm();
    if (rho >= R[0]) {
      return h + tilt;
    }
    if (rho <= 0.001) {
      return h + tilt + pin_proud - 0.001 + std::sqrt(1e-6 - rho * rho);
    }
    for (int i = 1; i < 6; ++i) {
      if (rho >= R[i]) {
        const double t = (R[i - 1] - rho) / (R[i - 1] - R[i]);
        return h + tilt - (D[i - 1] + t * (D[i] - D[i - 1]));
      }
    }
    return h + tilt - 0.0105;
  }
};

struct Plant {
  World w;
  double r_in = 0.001095, r_out = 0.00271;
  double mu = 0.3, joint_z = 1.5, joint_xy = 0.7;  // N
  double mass = 4.0;
  Eigen::Vector3d k{3000.0, 3000.0, 2000.0};
  Eigen::Vector2d lean_error{0.0, 0.0};  // rad, the face's slope the controller does not know of
  Eigen::Vector3d p{0.0, 0.0, 0.0};
  double vz = 0.0, normal = 0.0;
  Eigen::Vector2d side{0.0, 0.0};  // N, the world's push on the plug sideways
  Eigen::Matrix3d r = Eigen::Vector3d(1.0, -1.0, -1.0).asDiagonal();
  std::vector<Eigen::Vector2d> face;

  void build() {
    face.clear();
    for (int i = 0; i <= 10; ++i) {
      const double radius = r_in + (r_out - r_in) * i / 10.0;
      const int n = i == 0 || i == 10 ? 120 : 60;
      for (int a = 0; a < n; ++a) {
        face.push_back(radius * Eigen::Vector2d(std::cos(2.0 * M_PI * a / n), std::sin(2.0 * M_PI * a / n)));
      }
    }
  }
  double support(const Eigen::Vector2d& xy) const {
    const Eigen::Vector3d axis = r.col(2);  // into the solid
    const Eigen::Vector2d s = Eigen::Vector2d(-axis.x() / axis.z(), -axis.y() / axis.z()) + lean_error;
    double z = -1.0;
    for (const Eigen::Vector2d& f : face) {
      z = std::max(z, w.top(xy + f) - s.dot(f));
    }
    if (w.hole && (xy - w.c).norm() < 0.0012) {
      z = std::max(z, w.h - 0.0047);
    }
    return z;
  }
  void step(double dt, const tilt_slide::Command& c) {
    r = Eigen::Quaterniond(r).slerp(std::min(1.0, dt / 0.05), Eigen::Quaterniond(c.rotation_d)).toRotationMatrix();
    const double dz = 2.0 * std::sqrt(k.z() * mass), dxy = 2.0 * std::sqrt(k.x() * mass);
    double zs = support(p.head<2>());
    double f = k.z() * (c.p_d.z() - p.z()) + dz * (c.twist_d(2) - vz) - c.force;
    const bool resting = p.z() <= zs + 1e-7;
    if (std::abs(vz) < 1e-5 && std::abs(f) < joint_z) {
      f = 0.0;
      vz = 0.0;
    } else {
      f -= (std::abs(vz) < 1e-5 ? (f > 0.0 ? 1.0 : -1.0) : (vz > 0.0 ? 1.0 : -1.0)) * joint_z;
    }
    normal = 0.0;
    if (resting && f < 0.0) {
      normal = -f;
      vz = 0.0;
    } else {
      vz += f / mass * dt;
    }
    const Eigen::Vector2d spring = k.x() * (c.p_d.head<2>() - p.head<2>());
    Eigen::Vector2d g = Eigen::Vector2d::Zero();
    if (normal > 0.0) {
      const double e = 2e-5;
      g = Eigen::Vector2d(support(p.head<2>() + Eigen::Vector2d(e, 0)) - support(p.head<2>() - Eigen::Vector2d(e, 0)),
                          support(p.head<2>() + Eigen::Vector2d(0, e)) - support(p.head<2>() - Eigen::Vector2d(0, e))) / (2 * e);
      if (g.norm() > 1.7) {
        g *= 1.7 / g.norm();
      }
    }
    const Eigen::Vector2d net = spring - normal * g;
    const double slip = net.norm() - mu * normal - joint_xy;
    side = normal > 0.0 ? Eigen::Vector2d(-std::min(net.norm(), mu * normal) * net.normalized() - normal * g)
                        : Eigen::Vector2d::Zero();
    if (slip > 0.0) {
      const Eigen::Vector2d d = net.normalized() * slip / dxy * dt;
      double lo = 0.0, hi = 1.0;
      auto ok = [&](double s) { return support(p.head<2>() + s * d) <= p.z() + s * d.norm() * 1.73 + 1e-8; };
      if (ok(1.0)) {
        lo = 1.0;
      } else {
        for (int i = 0; i < 8; ++i) {
          const double m = 0.5 * (lo + hi);
          (ok(m) ? lo : hi) = m;
        }
        side = -spring;  // a wall
      }
      p.head<2>() += lo * d;
    }
    p.z() += vz * dt;
    zs = support(p.head<2>());
    if (p.z() < zs) {
      p.z() = zs;
      vz = std::max(vz, 0.0);
    }
  }
};

tilt_slide::Config findConfig() {  // what board_pipeline/find.py passes (tuning.yaml flat_search)
  tilt_slide::Config t;
  t.find_only = true;
  t.force_sign = 1.0;
  t.tilt_deg = 0.0;
  t.peg_radius = 0.0;
  t.spiral = false;
  t.probe_points = 0;
  t.located_radius = 0.0;
  t.has_board_plane = true;
  t.has_hole_xy = true;
  t.lateral_stiffness = 3000.0;
  t.yaw_stiffness = 30.0;
  t.contact_force = 6.0;
  t.press = 6.0;
  t.approach = 0.0055;
  t.lift_tolerance = 0.002;
  t.follow_max = 0.0005;
  t.lead_run_up = 0.004875;
  t.lead_end_along = 0.0020;
  t.slide_length = 0.010;
  t.board_ref_travel = 0.0010;
  t.hole_error = 0.0025;
  t.lines = 7;
  t.line_spacing = 0.00064;
  t.lift_at_end = true;
  t.probe_max_tilt_deg = 3.0;
  return t;
}

struct Outcome {
  std::string error, text;
  bool found = false;
  int last = -1;
  double off = 0.0, deepest = 0.0, time = 0.0, side = 0.0, down = 0.0, end_above = 0.0;
  bool forbidden = false;
};

// aim: where the pipeline thinks the axis is, from the real one; height, slope errors of the touched plane.
Outcome run(Plant plant, tilt_slide::Config config, const Eigen::Vector2d& aim, double height_error,
            const Eigen::Vector2d& slope_error, bool trace) {
  Outcome out;
  plant.build();
  config.hole_xy = plant.w.c + aim;
  config.plane_slope = plant.w.slope + slope_error;
  config.plane_point = Eigen::Vector3d(plant.w.c.x(), plant.w.c.y(), plant.w.h + height_error);
  plant.p = Eigen::Vector3d(config.hole_xy.x() - 0.003, config.hole_xy.y() + 0.002, plant.w.h + 0.004);
  const double dt = 0.001;
  tilt_slide::Command c{};
  int n = 0, last_phase = -1;
  double over = 0.0;
  try {
    tilt_slide::TiltSlide ts(config, plant.p, plant.r);
    Eigen::Vector3d before = plant.p;
    while (!c.finished && n < 300000) {
      tilt_slide::Vector6d twist = tilt_slide::Vector6d::Zero();
      twist.head<3>() = (plant.p - before) / dt;
      before = plant.p;
      c = ts.step(dt, plant.p, plant.r, twist, plant.normal);
      plant.step(dt, c);
      ++n;
      out.forbidden = out.forbidden || c.phase == tilt_slide::kUpright || c.phase == tilt_slide::kHold ||
                      c.phase == tilt_slide::kFunnel || c.phase == tilt_slide::kPlunge;
      const double depth = plant.w.h + plant.w.slope.dot(plant.p.head<2>() - plant.w.c) - plant.p.z();
      out.deepest = std::max(out.deepest, depth);
      out.down = std::max(out.down, plant.normal);
      out.side = std::max(out.side, plant.side.norm());
      over = plant.side.norm() > 5.0 || plant.normal > 15.0 ? over + dt : 0.0;
      if (over > 0.03) {
        throw std::runtime_error("force guard: side " + std::to_string(plant.side.norm()) + " N, down " +
                                 std::to_string(plant.normal));
      }
      if (trace && (c.phase != last_phase || (c.phase == tilt_slide::kSlide && n % 250 == 0))) {
        std::printf("   t %6.2f phase %2d line %d face (%6.2f %5.2f) mm from the axis, %6.3f mm below the top, N %.1f\n",
                    n * dt, c.phase, c.line, (plant.p.x() - plant.w.c.x()) * 1e3, (plant.p.y() - plant.w.c.y()) * 1e3,
                    depth * 1e3, plant.normal);
        last_phase = c.phase;
      }
    }
    if (!c.finished) {
      out.error = "still running";
    }
    out.found = ts.found();
    out.last = ts.outcomes().empty() ? -1 : ts.outcomes().back();
    for (int o : ts.outcomes()) {
      out.text += std::string(" ") + tilt_slide::outcomeName(o);
    }
  } catch (const std::exception& e) {
    out.error = e.what();
  }
  out.time = n * dt;
  out.off = (plant.p.head<2>() - plant.w.c).norm();
  out.end_above = plant.p.z() - plant.w.h;
  char tail[256];
  std::snprintf(tail, sizeof tail, " (%.0f s, end %.2f mm off the axis, deepest %.2f mm, side %.1f N, down %.1f N)%s%s",
                out.time, out.off * 1e3, out.deepest * 1e3, out.side, out.down, out.error.empty() ? "" : " threw: ",
                out.error.c_str());
  out.text += tail;
  return out;
}

bool good(const Outcome& r) {  // found, really over the hole, never deep, never straightened or pressed in
  return r.error.empty() && r.found && r.last == tilt_slide::kFound && r.off < 0.00075 && r.deepest < 0.0017 && !r.forbidden;
}

}  // namespace

int main(int argc, char** argv) {
  const bool trace = argc > 1 && std::strcmp(argv[1], "--trace") == 0;
  tilt_slide::Config cfg = findConfig();
  auto env = [](const char* name, double scale, double& v) {
    if (const char* s = std::getenv(name)) v = std::atof(s) * scale;
  };
  env("FF_SPACING", 1e-3, cfg.line_spacing);
  env("FF_DEPTH", 1e-3, cfg.find_depth);
  env("FF_END", 1e-3, cfg.lead_end_along);
  env("FF_START", 1e-3, cfg.lead_run_up);
  env("FF_PRESS", 1.0, cfg.press);
  env("FF_STALL", 1e-3, cfg.find_stall_lead);
  if (argc > 1 && std::strcmp(argv[1], "--mc") == 0) {
    const int runs = argc > 2 ? std::atoi(argv[2]) : 100;
    std::mt19937 rng(argc > 3 ? std::atoi(argv[3]) : 1);
    auto u = [&](double a, double b) { return std::uniform_real_distribution<double>(a, b)(rng); };
    int ok = 0, not_found = 0, false_find = 0, errors = 0, deep = 0;
    double longest = 0.0, total = 0.0;
    for (int i = 0; i < runs; ++i) {
      Plant p;
      p.w.h = u(0.0002, 0.001);
      const double tilt = u(0.0, cfg.probe_max_tilt_deg) * M_PI / 180.0, way = u(0.0, 2.0 * M_PI);
      p.w.slope = std::tan(tilt) * Eigen::Vector2d(std::cos(way), std::sin(way));
      p.w.pin_proud = u(-0.00005, 0.00005);
      if (std::getenv("FF_PIN_FLUSH")) p.w.pin_proud = -std::abs(p.w.pin_proud);
      p.mu = u(0.15, 0.45);
      p.joint_z = u(0.0, 3.0);
      p.joint_xy = u(0.0, 1.5);
      p.mass = u(3.0, 6.0);
      p.r_in = u(0.00105, 0.0011);
      const double lean = u(0.0, 1.0) * M_PI / 180.0, lw = u(0.0, 2.0 * M_PI);
      p.lean_error = lean * Eigen::Vector2d(std::cos(lw), std::sin(lw));
      const Eigen::Vector2d aim(u(-0.0014, 0.0014), u(-0.002, 0.002));
      const double height = u(-0.0001, 0.0001);
      const double se = u(0.0, 0.7) * M_PI / 180.0, sw = u(0.0, 2.0 * M_PI);
      Eigen::Vector2d slope_error = se * Eigen::Vector2d(std::cos(sw), std::sin(sw));
      if (const char* s = std::getenv("FF_UNDER")) slope_error -= std::atof(s) * p.w.slope;  // the touches read it flatter
      if ((p.w.slope + slope_error).norm() > std::tan(cfg.probe_max_tilt_deg * M_PI / 180.0)) {  // find.py stops there
        slope_error.setZero();
      }
      const Outcome r = run(p, cfg, aim, height, slope_error, false);
      ok += good(r);
      errors += !r.error.empty();
      not_found += r.error.empty() && !r.found;
      false_find += r.found && r.off >= 0.00075;
      deep += r.deepest >= 0.0017;
      longest = std::max(longest, r.time);
      total += r.time;
      if (!good(r)) {
        std::printf("mc %d h %.2f tilt %.1f mu %.2f joint %.1f/%.1f lean %.1f aim %+.2f %+.2f slope err %.1f:%s\n", i,
                    p.w.h * 1e3, tilt * 57.3, p.mu, p.joint_z, p.joint_xy, lean * 57.3, aim.x() * 1e3, aim.y() * 1e3,
                    se * 57.3, r.text.c_str());
      }
    }
    std::printf("mc: %d of %d good; not found %d, false finds %d, errors %d, too deep %d; mean %.0f s, longest %.0f s\n",
                ok, runs, not_found, false_find, errors, deep, total / runs, longest);
    return false_find || deep ? 1 : 0;
  }
  int failures = 0;
  auto check = [&](const char* name, const Outcome& r, bool pass) {
    std::printf("%s:%s -> %s\n", name, r.text.c_str(), pass ? "ok" : "FAIL");
    failures += pass ? 0 : 1;
  };
  const Eigen::Vector2d none(0.0, 0.0);
  for (double h : {0.0002, 0.0005, 0.00075, 0.001}) {
    Plant p;
    p.w.h = h;
    char name[80];
    std::snprintf(name, sizeof name, "housing %.2f mm", h * 1e3);
    const Outcome r = run(p, cfg, none, 0.0, none, trace);
    check(name, r, good(r));
  }
  for (const Eigen::Vector2d& s : {Eigen::Vector2d(0.034, 0.0), Eigen::Vector2d(-0.034, 0.0), Eigen::Vector2d(0.0, 0.034),
                                   Eigen::Vector2d(0.052, 0.0), Eigen::Vector2d(-0.052, 0.0), Eigen::Vector2d(0.0, 0.052),
                                   Eigen::Vector2d(0.0, -0.052), Eigen::Vector2d(0.0345, -0.0243)}) {
    Plant p;
    p.w.slope = s;
    char name[80];
    std::snprintf(name, sizeof name, "housing tilted %.1f deg (%.3f, %.3f)", std::atan(s.norm()) * 180.0 / M_PI, s.x(), s.y());
    const Outcome r = run(p, cfg, none, 0.0, none, trace);
    check(name, r, good(r));
  }
  for (const Eigen::Vector2d& aim : {Eigen::Vector2d(0.0014, 0.0), Eigen::Vector2d(-0.0014, 0.0),
                                     Eigen::Vector2d(0.0, 0.0019), Eigen::Vector2d(0.0, -0.0019)}) {
    Plant p;
    char name[80];
    std::snprintf(name, sizeof name, "aim off (%.1f, %.1f) mm", aim.x() * 1e3, aim.y() * 1e3);
    const Outcome r = run(p, cfg, aim, 0.0, none, trace);
    check(name, r, good(r));
  }
  {
    Plant p;
    p.w.hole = false;
    p.w.slope = Eigen::Vector2d(0.01, -0.01);
    const Outcome r = run(p, cfg, none, 0.00005, Eigen::Vector2d(0.017, 0.0), trace);
    check("no hole there (slope 1 deg wrong): no false find, lifted", r, r.error.empty() && !r.found && r.end_above > 0.003);
  }
  {
    Plant p;  // the whole housing missed: the plug lands on the metal
    const Outcome r = run(p, cfg, Eigen::Vector2d(-0.0065, 0.0), 0.0, none, trace);
    check("landing on the metal: ends at once, lifted", r,
          r.error.empty() && !r.found && r.last == tilt_slide::kOffSquare && r.end_above > 0.003);
  }
  for (int bad = 0; bad < 3; ++bad) {  // options that could press the plug in are refused
    tilt_slide::Config t = cfg;
    if (bad == 0) t.tilt_deg = 4.0;
    if (bad == 1) t.plunge_board_z = 0.0;
    if (bad == 2) t.find_max_depth = 0.005;
    const Outcome r = run(Plant{}, t, none, 0.0, none, false);
    check("refused options", r, !r.error.empty() && r.time == 0.0);
  }
  std::printf(failures ? "%d FAILED\n" : "all passed\n", failures);
  return failures ? 1 : 0;
}
