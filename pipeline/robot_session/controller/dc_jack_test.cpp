// The tilt-slide controller (tilt_slide.h) against a geometric plant of the DC-jack demo (2026-12-11; no robot):
//   ./dc_jack_test [--sweep]
// The plant, in the switch's back panel frame turned so that the slide runs along +x (the panel at z = 0):
//   - the jack's housing: a block 8.6 mm along the slide x 10.6 mm across (CAD), housing_h above the panel (CAD
//     0.2 mm; on the real one 0.5-1 mm), the barrel's axis 6.3 mm from its -y side;
//   - the barrel: 3.246 mm radius, its mouth rounded out to 3.396 mm over the top 0.2 mm (CAD sections), 10.5 mm deep;
//   - the centre pin: a 1 mm hemisphere, its top flush with the housing's (CAD), the pin below it;
//   - the contact spring 4.7 mm down: deeper only while pressed with spring_force;
//   - the plug: a 5.5 mm sleeve around a 2.1 mm bore (its face an annulus, its edges sharp), 9.5 mm long.
// Quasi-static contact: the plug rests on the highest support under its face (sampled), slides sideways once the xy
// spring (3000 N/m, the pipeline's --stiffness) and the support's slope under the pressing force beat friction (mu),
// and stops at walls (a support step steeper than 60 deg). The tilted plug binds on the pin once its bore is deep on
// it (the pin's 0.046 mm clearance and 0.03 mm of the bore's spring, over the tilt).
// The controller's options are the pipeline's for the DC jack (config/dc_demo.yaml): tilt 4 deg, 7 lines 0.64 mm
// apart, the touches' level plane, the step-over (1 mm, the pin's dip up to 0.4 mm), its line end 8 mm past the
// housing's stall.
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

struct Jack {
  Eigen::Vector2d c{0.0, 0.0};  // the barrel's axis
  double h = 0.0005;  // housing top above the panel
  double hx0 = -0.0043, hx1 = 0.0043, hy0 = -0.0063, hy1 = 0.0043;  // the housing about the axis
  // The panel's opening the housing stands in (CAD: 0.3 mm about it along the slide), its gap deep.
  double ox0 = -0.0046, ox1 = 0.0046, oy0 = -0.00649, oy1 = 0.00501;
  double gap_depth = 0.002;
  double bore = 0.003246;
  double depth = 0.0105;
  double pin = 0.001;  // the dome's radius
  double spring_depth = 0.0047;  // the sleeve contact spring (CAD)
  double yaw = 0.0;  // rad, the jack's x (the housing's edges) from the slide's (vision's yaw error)
  // m: the housing's top falls linearly to the panel over this width at its edges (0: a sharp vertical edge). Robot
  // 2026-12-16: the plug crept up the housing's edge with a growing push instead of stopping at it; a slope under
  // 60 deg lets the plant's plug climb it once the push beats the slope and friction, as there.
  double chamfer = 0.0;

  Eigen::Vector2d local(const Eigen::Vector2d& q) const { return Eigen::Rotation2Dd(-yaw) * (q - c); }
  Eigen::Vector2d world(double x, double y) const { return c + Eigen::Rotation2Dd(yaw) * Eigen::Vector2d(x, y); }

  // The solid's top under q.
  double top(const Eigen::Vector2d& q) const {
    const Eigen::Vector2d r = local(q);
    if (r.x() < hx0 || r.x() > hx1 || r.y() < hy0 || r.y() > hy1) {
      return (r.x() < ox0 || r.x() > ox1 || r.y() < oy0 || r.y() > oy1) ? 0.0 : -gap_depth;
    }
    if (chamfer > 0.0) {
      const double inside = std::min({r.x() - hx0, hx1 - r.x(), r.y() - hy0, hy1 - r.y()});
      if (inside < chamfer) {
        return h * inside / chamfer;
      }
    }
    static const double R[] = {0.003396, 0.003390, 0.003308, 0.003268, 0.003250, 0.003246};
    static const double D[] = {0.0, 0.000008, 0.000054, 0.000104, 0.000154, 0.0002};
    const double rho = r.norm();
    if (rho >= R[0]) {
      return h;
    }
    if (rho <= pin) {
      return h - pin + std::sqrt(pin * pin - rho * rho);
    }
    if (rho < R[5]) {
      return h - depth;
    }
    for (int i = 1; i < 6; ++i) {
      if (rho >= R[i]) {
        const double t = (R[i - 1] - rho) / (R[i - 1] - R[i]);
        return h - (D[i - 1] + t * (D[i] - D[i - 1]));
      }
    }
    return h;
  }
};

struct DcPlant {
  Jack jack;
  double r_out = 0.00275, r_in = 0.00105;
  double plug_length = 0.0095;
  double mu = 0.3;
  double k_xy = 3000.0, k_z = 2000.0;
  double spring_force = 8.0;  // N
  double pin_clear = 0.000046 * 2.0 + 0.00003;  // the bore's play on the pin, both sides plus its spring
  double tilt_offset = 0.0;  // rad: the plug's face tilted this much more than the hand along the slide (the grasp)
  double z_stiction = 0.0;  // m: z moves only once its rest is this far off (joint stiction)
  // The robot's 2026-12-16 search: stopped by the housing's outer edge, the plug still went on at ~90 % of the
  // target's speed (riding up, slipping in the fingers) while the push grew. creep: that fraction of a move the
  // housing's outer edge blocks still happens (from the panel, outside the barrel); the face then rests on the housing.
  double creep = 0.0;
  Eigen::Vector2d last_target = Eigen::Vector2d::Constant(std::nan(""));

  Eigen::Vector3d p{0.0, 0.0, 0.003};  // the face centre (the TCP)
  double phi = 0.0, yaw = 0.0;
  double z_free = 0.003;
  bool spring_open = false;
  double deepest = 1.0;  // the face's lowest z

  Eigen::Matrix3d rotation(const Eigen::Matrix3d& start) const {
    return Eigen::AngleAxisd(phi, Eigen::Vector3d::UnitY()).toRotationMatrix() *
           Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitZ()).toRotationMatrix() * start;
  }

  bool onPin(const Eigen::Vector2d& xy) const { return (xy - jack.c).norm() < r_in - jack.pin + 0.00003; }
  double faceTilt() const { return phi + tilt_offset; }

  // The lowest face-centre height at xy: no face point below the solid, the pin's binding, the spring, the plug's length.
  // The face (the annulus between r_in and r_out about xy; its cos(tilt) foreshortening neglected) is the plane
  // z_c - (x - xy.x) tan(tilt): over a flat part of the solid the highest demand is at that part's largest x within the
  // annulus, a vertex of their boundaries (the annulus' circles, the barrel's mouth profile and pin circles, the
  // housing's edges) or a circle's front point; on the mouth's fillet likewise (its profile is steeper than the tilt);
  // on the dome at the point whose normal is the face's (if within the annulus), else on the annulus' circles.
  double support(const Eigen::Vector2d& xy) const {
    const double t = std::tan(faceTilt());
    const Eigen::Vector2d& c = jack.c;
    static const double rings[] = {0.003396, 0.003390, 0.003308, 0.003268, 0.003250, 0.003246};
    std::vector<Eigen::Vector2d> q;
    q.reserve(96);
    auto inAnnulus = [&](const Eigen::Vector2d& v) {
      const double r = (v - xy).norm();
      return r >= r_in - 1e-9 && r <= r_out + 1e-9;
    };
    auto add = [&](const Eigen::Vector2d& v) {
      if (inAnnulus(v)) q.push_back(v);
    };
    auto circles = [&](const Eigen::Vector2d& a, double ra, const Eigen::Vector2d& b, double rb) {
      const Eigen::Vector2d d = b - a;
      const double n = d.norm();
      if (n < 1e-12 || n > ra + rb || n < std::abs(ra - rb)) return;
      const double x = (ra * ra - rb * rb + n * n) / (2.0 * n);
      const double y = std::sqrt(std::max(0.0, ra * ra - x * x));
      const Eigen::Vector2d u = d / n, w(-u.y(), u.x());
      add(a + x * u + y * w);
      add(a + x * u - y * w);
    };
    // The housing's and the panel opening's edges (turned by the jack's yaw): their corners and crossings.
    const double boxes[2][4] = {{jack.hx0, jack.hx1, jack.hy0, jack.hy1}, {jack.ox0, jack.ox1, jack.oy0, jack.oy1}};
    auto segment = [&](const Eigen::Vector2d& a, const Eigen::Vector2d& b, double r) {
      const Eigen::Vector2d d = b - a, f = a - xy;
      const double A = d.dot(d), B = 2.0 * f.dot(d), C = f.dot(f) - r * r, disc = B * B - 4.0 * A * C;
      if (A < 1e-18 || disc < 0.0) return;
      for (double s : {(-B - std::sqrt(disc)) / (2.0 * A), (-B + std::sqrt(disc)) / (2.0 * A)}) {
        if (s >= 0.0 && s <= 1.0) add(a + s * d);
      }
    };
    for (const auto& b : boxes) {
      const Eigen::Vector2d k[4] = {jack.world(b[0], b[2]), jack.world(b[1], b[2]), jack.world(b[1], b[3]),
                                    jack.world(b[0], b[3])};
      for (int i = 0; i < 4; ++i) {
        add(k[i]);
        for (double r : {r_in, r_out}) segment(k[i], k[(i + 1) % 4], r);
      }
    }
    for (double r : {r_in, r_out}) {
      add(xy + Eigen::Vector2d(r, 0.0));  // the circle's front point
      add(xy - Eigen::Vector2d(r, 0.0));  // ... and its back point (a face tilted back: its +x edge raised)
      for (double rho : rings) circles(xy, r, c, rho);
      circles(xy, r, c, jack.pin);
    }
    for (double rho : rings) {
      add(c + Eigen::Vector2d(rho, 0.0));
      add(c - Eigen::Vector2d(rho, 0.0));
    }
    add(c + Eigen::Vector2d(jack.pin, 0.0));
    add(c - Eigen::Vector2d(jack.pin, 0.0));
    if (jack.chamfer > 0.0) {  // the sloped band: its inner corners, its edges' crossings, the circles sampled
      const double ch = jack.chamfer;
      const Eigen::Vector2d k[4] = {jack.world(jack.hx0 + ch, jack.hy0 + ch), jack.world(jack.hx1 - ch, jack.hy0 + ch),
                                    jack.world(jack.hx1 - ch, jack.hy1 - ch), jack.world(jack.hx0 + ch, jack.hy1 - ch)};
      for (int i = 0; i < 4; ++i) {
        add(k[i]);
        for (double r : {r_in, r_out}) segment(k[i], k[(i + 1) % 4], r);
      }
      for (double r : {r_in, r_out}) {
        for (int i = 0; i < 72; ++i) {
          const double a = 2.0 * M_PI * i / 72.0;
          add(xy + r * Eigen::Vector2d(std::cos(a), std::sin(a)));
        }
      }
    }
    // At a boundary the higher side holds the face up.
    auto demand = [&](const Eigen::Vector2d& v) {
      const double e = 1e-8;
      double top = jack.top(v);
      for (const Eigen::Vector2d& o : {Eigen::Vector2d(e, 0.0), Eigen::Vector2d(-e, 0.0), Eigen::Vector2d(0.0, e),
                                       Eigen::Vector2d(0.0, -e)}) {
        top = std::max(top, jack.top(v + o));
      }
      return top + (v.x() - xy.x()) * t;
    };
    double z = -1.0;
    for (const Eigen::Vector2d& v : q) z = std::max(z, demand(v));
    // The dome: its point under the face's normal, else the most demanding point of the annulus' circles over it.
    const double R = jack.pin;
    const Eigen::Vector2d star = c + Eigen::Vector2d(R * std::sin(faceTilt()), 0.0);
    if (inAnnulus(star)) {
      z = std::max(z, demand(star));
    } else {
      for (double r : {r_in, r_out}) {
        const double n = (c - xy).norm();
        if (n > r + R || n < r - R || n < R - r) continue;
        const double base = std::atan2(c.y() - xy.y(), c.x() - xy.x());
        const double half = std::acos(std::clamp((r * r + n * n - R * R) / (2.0 * r * n), -1.0, 1.0));
        double best = -1.0, best_a = base;
        for (int k = 0; k <= 64; ++k) {
          const double a = base - half + 2.0 * half * k / 64.0;
          const double v = demand(xy + r * Eigen::Vector2d(std::cos(a), std::sin(a)));
          if (v > best) best = v, best_a = a;
        }
        double lo = best_a - half / 32.0, hi = best_a + half / 32.0;
        for (int k = 0; k < 30; ++k) {  // golden section about the best sample
          const double m1 = hi - 0.618 * (hi - lo), m2 = lo + 0.618 * (hi - lo);
          if (demand(xy + r * Eigen::Vector2d(std::cos(m1), std::sin(m1))) >
              demand(xy + r * Eigen::Vector2d(std::cos(m2), std::sin(m2)))) {
            hi = m2;
          } else {
            lo = m1;
          }
        }
        const double a = 0.5 * (lo + hi);
        z = std::max({z, best, demand(xy + r * Eigen::Vector2d(std::cos(a), std::sin(a)))});
      }
    }
    if (onPin(xy)) {
      const double ta = std::abs(t);
      if (ta > 1e-9) {
        z = std::max(z, jack.h - jack.pin - pin_clear / ta);
      }
      if (!spring_open) {
        z = std::max(z, jack.h - jack.spring_depth);
      }
    }
    return std::max(z, jack.h - plug_length);
  }

  // Moves xy toward xy + delta as far as no wall (support step steeper than 60 deg above z) stops it.
  void move(const Eigen::Vector2d& delta) {
    const double n = delta.norm();
    if (n < 1e-12) {
      return;
    }
    const double wall = std::tan(60.0 * M_PI / 180.0);
    auto ok = [&](double f) { return support(p.head<2>() + f * delta) <= p.z() + f * n * wall + 1e-9; };
    double lo = 0.0, hi = 1.0;
    if (ok(1.0)) {
      lo = 1.0;
    } else {
      for (int i = 0; i < 10; ++i) {
        const double mid = 0.5 * (lo + hi);
        (ok(mid) ? lo : hi) = mid;
      }
    }
    p.head<2>() += lo * delta;
  }

  // The face's push on the support: the z spring's from the impedance's rest (the target less the feed-forward).
  double downForce(const tilt_slide::Command& c) const {
    return std::max(0.0, k_z * (p.z() - c.p_d.z()) + std::max(0.0, c.force));
  }

  void step(double dt, const tilt_slide::Command& c, const Eigen::Matrix3d& start) {
    const Eigen::Matrix3d r = c.rotation_d * start.transpose();
    const double yaw_d = std::atan2(r(1, 0) - r(0, 1), r(0, 0) + r(1, 1));
    const Eigen::AngleAxisd commanded(r * Eigen::AngleAxisd(-yaw_d, Eigen::Vector3d::UnitZ()).toRotationMatrix());
    const double phi_d = commanded.angle() * commanded.axis().y();
    yaw += (yaw_d - yaw) * dt / 0.05;
    phi += (phi_d - phi) * dt / 0.05;
    // The impedance's rest: the z target less the press feed-forward over the z stiffness (nothing under the face:
    // the press takes it down).
    const double rest = c.p_d.z() - std::max(0.0, c.force) / k_z;
    if (z_stiction > 0.0) {
      z_free = std::clamp(z_free, rest - z_stiction, rest + z_stiction);
    } else {
      z_free += (rest - z_free) * dt / 0.3;
    }
    double zs = support(p.head<2>());
    const bool resting = z_free <= zs + 1e-9;
    const Eigen::Vector2d spring = k_xy * (c.p_d.head<2>() - p.head<2>());
    if (resting) {
      const double f = downForce(c);
      if (f >= spring_force && onPin(p.head<2>()) && p.z() <= jack.h - jack.spring_depth + 1e-6) {
        spring_open = true;
      }
      const double e = 2e-5;
      Eigen::Vector2d g((support(p.head<2>() + Eigen::Vector2d(e, 0.0)) - support(p.head<2>() - Eigen::Vector2d(e, 0.0))) / (2 * e),
                        (support(p.head<2>() + Eigen::Vector2d(0.0, e)) - support(p.head<2>() - Eigen::Vector2d(0.0, e))) / (2 * e));
      const bool at_wall = g.norm() > 1.7;
      if (at_wall) {
        g *= 1.7 / g.norm();  // a wall: move() stops at it
      }
      // creep: against the housing's outer edge from the panel, the face goes on at that fraction of the target's
      // motion along the slide (x), onto the housing (its support lifts it).
      if (creep > 0.0 && at_wall && p.z() < jack.h - 1e-6 && (p.head<2>() - jack.c).norm() > jack.bore + r_out &&
          last_target.allFinite() && c.p_d.x() > p.x()) {
        p.x() += creep * std::max(0.0, c.p_d.x() - last_target.x());
      }
      const Eigen::Vector2d net = spring - f * g;
      const double slip = net.norm() - mu * f;
      if (slip > 0.0) {
        const double step = std::min(slip / k_xy, 0.1 * dt);
        move(net / net.norm() * step);
      }
    } else {
      move((c.p_d.head<2>() - p.head<2>()) * std::min(1.0, dt / 0.03));
    }
    if (spring_open && p.z() > jack.h - jack.spring_depth + 0.0005) {
      spring_open = false;
    }
    last_target = c.p_d.head<2>();
    zs = support(p.head<2>());
    p.z() = std::max(z_free, zs);
    deepest = std::min(deepest, p.z());
  }

  double f_ext_z(const tilt_slide::Command& c) const {
    return p.z() <= support(p.head<2>()) + 1e-9 ? downForce(c) : 0.0;
  }
};

tilt_slide::Config dcConfig() {
  tilt_slide::Config t;
  t.force_sign = 1.0;  // the plant's force is up positive
  t.tilt_deg = 4.0;
  t.lateral_stiffness = 3000.0;
  t.yaw_stiffness = 30.0;
  t.contact_force = 6.0;
  t.wiggle_amp_deg = 0.25;
  t.approach = 0.003;
  t.spiral = false;
  t.peg_radius = 0.00275;
  t.lead_run_up = 0.0096;
  // pipeline insert's: tilt_leads.yaml dc_jack's 17.85 mm (run-up + error + far rim + 3 mm) + insert.slide_lag_margin_m
  t.slide_length = 0.02185;
  t.lines = 7;
  t.line_spacing = 0.00064;
  t.hole_error = 0.002;
  t.located_radius = 0.002;
  t.probe_points = 0;
  t.has_board_plane = true;  // the touches' plane: the panel, level
  t.board_ref_travel = 0.002;
  t.has_hole_xy = true;
  t.step_lift = 0.001;
  t.step_max = 4;
  t.step_max_dip = 0.0004;
  t.step_end_after = 0.008;
  t.press = 3.0;  // N, the search (by hand 2026-12-16: 2-3 N slides it in; dc_demo.yaml tilt_slide_args)
  t.hold_force = 12.0;  // N, upright in the barrel (by hand: ~12 N seats it)
  t.insert_depth = 0.0045;  // the pipeline's default for the jack: just short of the contact spring (CAD 4.7 mm)
  // 2026-12-16, after the robot's first search (dc_demo.yaml tilt_slide_args): the top tilted back (the face's
  // leading edge raised, the trailing edge the lead), the run-up so that the tip starts where it did (12.35 mm before
  // the hole: lead_run_up - peg_radius), the slide target at most 1.6 mm ahead of the tip (~4.8 N; the robot's slide
  // on the panel lagged 1.0-1.2 mm), held there 0.15 s = a stall, the line end 12 mm past a step's stall (the
  // trailing lead is 5.5 mm behind the leading edge that stalls), the descent's contact at 3 N.
  t.tilt_back = true;
  t.lead_run_up = 0.0151;
  t.slide_max_lead = 0.0016;
  t.slide_pin_time = 0.15;
  t.step_end_after = 0.012;
  t.contact_force = 3.0;
  // The board follow at most 0.5 mm below the plain target (~1 N at 2000 N/m; 3 mm, ~6 N, before): a plug riding up
  // the housing reads as floating above the panel's plane and the follow pressed it down ever harder (simulated 11 N
  // in the search; the robot's 7.6 N 2026-12-16).
  t.follow_max = 0.0005;
  // The line ends once the trailing lead is 1.5 mm past the expected centre (the tip 4.25 mm past it): before the
  // housing's far edge (4.3 mm, less the 2 mm hole error), where the lead would drop off it (a false dip).
  t.lead_end_along = 0.0015;
  // 2026-12-16 17:30, the robot's tilt-back runs (insert/2026-12-16_172958): the plug stopped 8 mm into the slide with
  // the target 1.2-1.4 mm ahead (2.6-3.2 N along), short of the 1.6 mm cap, while ~2 N across (friction of the
  // plug's off-axis grip) took the lateral sum over the 5 N guard first: no step-over. Now the cap at 0.8 mm (~2 N),
  // held 0.1 s, the preload under it (the robot's free slide lagged 0-0.2 mm), and the tilt 6 deg (the leading
  // edge 0.57 mm up instead of 0.38 mm).
  t.tilt_deg = 6.0;  // 8 deg: 1 of 3 heights failed, 10-12: shallow dips (the tilted face catches the far rim)
  t.preload = 0.0005;
  t.slide_max_lead = 0.0008;
  t.slide_pin_time = 0.1;
  if (const char* v = std::getenv("DC_TILT")) t.tilt_deg = std::atof(v);
  if (const char* v = std::getenv("DC_CAP")) t.slide_max_lead = std::atof(v) * 1e-3;  // mm
  if (const char* v = std::getenv("DC_PRELOAD")) t.preload = std::atof(v) * 1e-3;  // mm
  if (const char* v = std::getenv("DC_PIN")) t.slide_pin_time = std::atof(v);  // s
  if (const char* v = std::getenv("DC_DIP_DROP")) t.dip_drop = std::atof(v) * 1e-3;  // mm, the relative hole test
  if (const char* v = std::getenv("DC_DIP_WINDOW")) t.dip_window = std::atof(v);  // s
  return t;
}

// The search as it ran on the robot 2026-12-16 (16:29): tilted forward, the slide target unbounded.
tilt_slide::Config forwardConfig() {
  tilt_slide::Config t = dcConfig();
  t.tilt_back = false;
  t.lead_run_up = 0.0096;
  t.slide_max_lead = 0.0;
  t.step_end_after = 0.008;
  t.contact_force = 6.0;
  t.follow_max = 0.003;
  t.lead_end_along = std::nan("");
  return t;
}

struct Result {
  std::string error;
  std::vector<int> outcomes;
  int steps = 0;
  double time = 0.0;
  double off = 0.0;  // final face centre from the axis
  double z = 0.0;
  // N, the largest while the face rests (slide, funnel, step-over): the xy spring's push along the slide (the target
  // ahead of the tip), and the face's push down (the z spring and the feed-forward); and the down push before the hold.
  double push = 0.0, down = 0.0, down_search = 0.0;
  int pin_stalls = 0;
};

double debug_t0 = 0.0, debug_t1 = 0.0;  // DC_DEBUG="t0 t1": every 10 ms between them
std::FILE* record = nullptr;  // --record: every 20 ms, for tools/dc_jack_anim.py

Result simulate(DcPlant plant, tilt_slide::Config config, const Eigen::Vector2d& vision, bool trace = false) {
  config.hole_xy = vision;
  const Eigen::Matrix3d start = Eigen::Vector3d(1.0, -1.0, -1.0).asDiagonal();
  const double dt = 0.001;
  plant.p = Eigen::Vector3d(vision.x() - config.lead_run_up + (config.tilt_back ? 1.0 : -1.0) * config.peg_radius,
                            vision.y(), 0.003);
  plant.z_free = plant.p.z();
  tilt_slide::Command c{};
  Result res;
  int n = 0, last_phase = -1;
  try {
    tilt_slide::TiltSlide ts(config, plant.p, plant.rotation(start));
    Eigen::Vector3d previous = plant.p;
    while (!c.finished) {
      tilt_slide::Vector6d twist = tilt_slide::Vector6d::Zero();
      twist.head<3>() = (plant.p - previous) / dt;
      previous = plant.p;
      c = ts.step(dt, plant.p, plant.rotation(start), twist, plant.f_ext_z(c));
      plant.step(dt, c, start);
      if (plant.p.z() <= plant.support(plant.p.head<2>()) + 1e-9) {
        const double down = plant.downForce(c);
        res.down = std::max(res.down, down);
        if (c.phase == tilt_slide::kSlide || c.phase == tilt_slide::kFunnel || c.phase == tilt_slide::kStep ||
            c.phase == tilt_slide::kPreload || c.phase == tilt_slide::kPress || c.phase == tilt_slide::kDescend) {
          res.down_search = std::max(res.down_search, down);
          res.push = std::max(res.push, plant.k_xy * (c.p_d.x() - plant.p.x()));
        }
      }
      if (trace && c.phase != last_phase) {
        const Eigen::Vector2d rel = plant.p.head<2>() - plant.jack.c;
        std::printf("    t %6.2f phase %2d line %d  face (%6.2f, %5.2f) mm from the axis, z %6.3f mm (housing %4.2f), "
                    "tilt %4.2f deg\n", n * dt, c.phase, c.line, rel.x() * 1e3, rel.y() * 1e3, plant.p.z() * 1e3,
                    plant.jack.h * 1e3, plant.phi * 180.0 / M_PI);
        last_phase = c.phase;
      }
      if (record && n % 20 == 0) {
        const Eigen::Vector3d rel(plant.p.x() - plant.jack.c.x(), plant.p.y() - plant.jack.c.y(), plant.p.z());
        std::fprintf(record, "%.3f,%d,%d,%.5f,%.5f,%.5f,%.4f,%.4f,%.5f,%.5f,%.5f,%.3f,%.3f,%d\n", n * dt, c.phase, c.line,
                     rel.x() * 1e3, rel.y() * 1e3, rel.z() * 1e3, plant.faceTilt() * 180.0 / M_PI,
                     plant.yaw * 180.0 / M_PI, (c.p_d.x() - plant.jack.c.x()) * 1e3,
                     (c.p_d.y() - plant.jack.c.y()) * 1e3, c.p_d.z() * 1e3, c.force, plant.f_ext_z(c), ts.steps());
      }
      if (debug_t1 > debug_t0 && n * dt >= debug_t0 && n * dt <= debug_t1 && n % 10 == 0) {
        const Eigen::Vector2d rel = plant.p.head<2>() - plant.jack.c;
        std::printf("      t %7.3f ph %2d tip (%7.3f %6.3f %7.3f) target (%7.3f %6.3f %7.3f) mm  support %7.3f  force %5.2f "
                    "f_ext %5.2f phi %5.2f\n", n * dt, c.phase, rel.x() * 1e3, rel.y() * 1e3, plant.p.z() * 1e3,
                    (c.p_d.x() - plant.jack.c.x()) * 1e3, (c.p_d.y() - plant.jack.c.y()) * 1e3, c.p_d.z() * 1e3,
                    plant.support(plant.p.head<2>()) * 1e3, c.force, plant.f_ext_z(c), plant.phi * 180.0 / M_PI);
      }
      if (++n > 900000) {
        res.error = "still running";
        break;
      }
    }
    res.outcomes = ts.outcomes();
    res.steps = ts.steps();
    res.pin_stalls = ts.pinStalls();
  } catch (const std::exception& e) {
    res.error = e.what();
  }
  res.time = n * dt;
  res.off = (plant.p.head<2>() - plant.jack.c).norm();
  res.z = plant.p.z() - plant.jack.h;
  return res;
}

std::string describe(const Result& r) {
  std::string s = r.error.empty() ? "" : "threw \"" + r.error + "\"";
  for (int o : r.outcomes) {
    s += std::string(s.empty() ? "" : " ") + tilt_slide::outcomeName(o);
  }
  char tail[260];
  std::snprintf(tail, sizeof tail, " (%.0f s, %d step-overs, %d cap stalls, push along max %.1f N, down max %.1f N in "
                "the search, %.1f N overall, face %.2f mm off the axis, %.2f mm below the housing top)",
                r.time, r.steps, r.pin_stalls, r.push, r.down_search, r.down, r.off * 1e3, -r.z * 1e3);
  return s + tail;
}

bool inserted(const Result& r) {
  return r.error.empty() && !r.outcomes.empty() && r.outcomes.back() == tilt_slide::kInserted;
}

}  // namespace

int main(int argc, char** argv) {
  const bool sweep = argc > 1 && std::strcmp(argv[1], "--sweep") == 0;
  if (argc > 1 && std::strcmp(argv[1], "--table") == 0) {
    // The dip region (tilt_leads.yaml): lead positions from the barrel's axis (along the slide, across it) at which
    // the 4 deg plug, its reference the housing top, dips at least 0.1 mm (the pin's dome under the face included).
    DcPlant p;
    p.phi = 4.0 * M_PI / 180.0;
    p.jack.h = 0.0005;
    const double r = p.r_out;
    for (double y = 0.0; y <= 0.00201; y += 0.00005) {
      std::printf("across %+.2f:", y * 1e3);
      bool in = false;
      double first = 0.0;
      for (double x = -0.005; x <= 0.0045; x += 0.00001) {
        const Eigen::Vector2d face(x - r * std::cos(p.phi), y);
        const double dip = p.jack.h - (p.support(face) - r * std::sin(p.phi));
        if (!in && dip >= 0.0001) {
          in = true;
          first = x;
        } else if (in && dip < 0.0001) {
          in = false;
          std::printf(" [%.2f, %.2f]", first * 1e3, x * 1e3);
        }
      }
      if (in) std::printf(" [%.2f, end]", first * 1e3);
      std::printf("\n");
    }
    return 0;
  }
  if (const char* d = std::getenv("DC_DEBUG")) {
    std::sscanf(d, "%lf %lf", &debug_t0, &debug_t1);
  }
  const bool trace = argc > 1 && std::strcmp(argv[1], "--trace") == 0;
  int failures = 0;
  auto expect = [&](const char* name, const Result& r, bool want_inserted) {
    const bool ok = inserted(r) == want_inserted;
    std::printf("%s: %s -> %s\n", name, describe(r).c_str(), ok ? "ok" : "FAIL");
    failures += ok ? 0 : 1;
  };
  DcPlant base;
  base.jack.c = Eigen::Vector2d(0.020, 0.0);
  // DC_FORWARD=1: the search as it ran on the robot 2026-12-16 (forwardConfig) in every mode, for comparison.
  const bool forward = std::getenv("DC_FORWARD") && std::strcmp(std::getenv("DC_FORWARD"), "1") == 0;
  const tilt_slide::Config dc = forward ? forwardConfig() : dcConfig();
  if (argc > 2 && std::strcmp(argv[1], "--record") == 0) {
    // --record <csv> [housing mm] [vision off along mm] [across mm] [mu] [depth mm] [hold N] [spring N]: one run, its trace for the animation
    // (tools/dc_jack_anim.py); the first line holds the jack and the run's settings.
    DcPlant p = base;
    p.jack.h = argc > 3 ? std::atof(argv[3]) * 1e-3 : 0.0006;
    const Eigen::Vector2d off(argc > 4 ? std::atof(argv[4]) * 1e-3 : 0.0, argc > 5 ? std::atof(argv[5]) * 1e-3 : 0.0);
    p.mu = argc > 6 ? std::atof(argv[6]) : 0.3;
    tilt_slide::Config dc = forward ? forwardConfig() : dcConfig();  // [insert depth mm] [hold N] [contact spring N]
    p.jack.chamfer = std::getenv("DC_CHAMFER") ? std::atof(std::getenv("DC_CHAMFER")) * 1e-3 : 0.0;  // mm
    p.creep = std::getenv("DC_CREEP") ? std::atof(std::getenv("DC_CREEP")) : 0.0;
    dc.insert_depth = argc > 7 ? std::atof(argv[7]) * 1e-3 : dc.insert_depth;
    dc.hold_force = argc > 8 ? std::atof(argv[8]) : dc.hold_force;
    p.spring_force = argc > 9 ? std::atof(argv[9]) : p.spring_force;
    record = std::fopen(argv[2], "w");
    if (!record) {
      std::perror(argv[2]);
      return 1;
    }
    std::fprintf(record, "# housing_mm=%.3f off_along_mm=%.2f off_across_mm=%.2f mu=%.2f press_N=%.1f hold_N=%.1f "
                 "insert_depth_mm=%.2f spring_N=%.1f r_out_mm=%.3f r_in_mm=%.3f plug_mm=%.2f\n", p.jack.h * 1e3, off.x() * 1e3,
                 off.y() * 1e3, p.mu, dc.press, dc.hold_force, dc.insert_depth * 1e3, p.spring_force, p.r_out * 1e3, p.r_in * 1e3,
                 p.plug_length * 1e3);
    std::fprintf(record, "t,phase,line,x,y,z,tilt,yaw,tx,ty,tz,force,f_ext,steps\n");
    const Result r = simulate(p, dc, p.jack.c - off);
    std::fprintf(record, "# result: %s\n", describe(r).c_str());
    std::fclose(record);
    std::printf("%s\n", describe(r).c_str());
    return inserted(r) ? 0 : 1;
  }
  if (argc > 1 && std::strcmp(argv[1], "--capture") == 0) {  // one line, the barrel this far across it
    tilt_slide::Config one = dc;
    one.lines = 1;
    for (double across = 0.0; across <= 0.00081; across += 0.00005) {
      for (double mu : {0.15, 0.3, 0.45}) {
        DcPlant p = base;
        p.mu = mu;
        const Result r = simulate(p, one, p.jack.c - Eigen::Vector2d(0.0, across));
        std::printf("one line %.2f mm across the axis, mu %.2f: %s\n", across * 1e3, mu, describe(r).c_str());
      }
    }
    return 0;
  }
  if (argc > 1 && std::strcmp(argv[1], "--mc") == 0) {  // --mc <runs> <seed>: everything at random
    const int n = argc > 2 ? std::atoi(argv[2]) : 100;
    std::mt19937 rng(argc > 3 ? std::atoi(argv[3]) : 1);
    auto u = [&](double a, double b) { return std::uniform_real_distribution<double>(a, b)(rng); };
    int good = 0;
    for (int i = 0; i < n; ++i) {
      DcPlant p = base;
      p.jack.h = u(0.0002, 0.001);
      p.mu = u(0.15, 0.45);
      p.jack.yaw = u(-2.0, 2.0) * M_PI / 180.0;
      p.tilt_offset = u(-1.0, 1.0) * M_PI / 180.0;
      p.z_stiction = u(0.0, 1.0) < 0.5 ? 0.0 : u(0.0, 0.0006);
      p.spring_force = u(4.0, 10.0);
      p.jack.chamfer = u(0.0, 1.0) < 0.5 ? 0.0 : u(0.0001, 0.0006);
      p.creep = u(0.0, 1.0) < 0.5 ? 0.0 : u(0.5, 0.95);
      const Eigen::Vector2d off(u(-0.002, 0.002), u(-0.0015, 0.0015));
      const Result r = simulate(p, dc, p.jack.c - off);
      good += inserted(r) ? 1 : 0;
      std::printf("mc %3d creep %.2f h %.2f chamfer %.2f mu %.2f yaw %+.1f tilt %+.2f stiction %.2f vision off %+.2f %+.2f: %s%s\n", i,
                  p.creep, p.jack.h * 1e3, p.jack.chamfer * 1e3, p.mu, p.jack.yaw * 180.0 / M_PI, p.tilt_offset * 180.0 / M_PI, p.z_stiction * 1e3,
                  off.x() * 1e3, off.y() * 1e3, describe(r).c_str(), inserted(r) ? "" : "  <--");
    }
    std::printf("mc: %d of %d inserted\n", good, n);
    return 0;
  }
  {
    tilt_slide::Config old = forwardConfig();
    old.step_max_dip = 0.0;  // the pin's stall taken for the far wall
    DcPlant p = base;
    expect("forward, pin, step_max_dip 0 (the far wall's upright at the pin)", simulate(p, old, p.jack.c, trace), false);
  }
  {  // the robot's 2026-12-16 search, for its forces: the plug creeps on at the housing's edge (no stall)
    DcPlant p = base;
    p.jack.h = 0.0006;
    p.creep = 0.9;
    const Result r = simulate(p, forwardConfig(), p.jack.c, trace);
    std::printf("as on the robot 2026-12-16 (forward, unbounded), housing 0.6 mm, creep 0.9: %s (informative)\n",
                describe(r).c_str());
  }
  int over = 0;
  for (double creep : {0.0, 0.9}) {
  for (double ch : {0.0, 0.0004}) {
    for (double h : {0.0002, 0.0005, 0.00075, 0.001}) {
      DcPlant p = base;
      p.jack.h = h;
      p.jack.chamfer = ch;
      p.creep = creep;
      char name[160];
      std::snprintf(name, sizeof name, "housing %.2f mm, edge %s%s, vision exact", h * 1e3,
                    ch > 0.0 ? "sloped 0.4 mm" : "sharp", creep > 0.0 ? ", creeping 0.9" : "");
      const Result r = simulate(p, dc, p.jack.c, trace);
      expect(name, r, true);
      if (!forward && (r.push > 6.0 || r.down_search > 8.0)) {
        std::printf("  FAIL: push %.1f N (at most 6), down %.1f N in the search (at most 8)\n", r.push, r.down_search);
        ++over;
      }
    }
  }
  }
  failures += over;
  if (!sweep) {
    std::printf(failures ? "%d FAILED\n" : "all passed\n", failures);
    return failures ? 1 : 0;
  }
  int runs = 0, good = 0;
  const double only_h = argc > 2 ? std::atof(argv[2]) * 1e-3 : 0.0;  // --sweep <housing mm>: that height only
  double max_push = 0.0, max_down = 0.0;
  for (double ch : {0.0, 0.0004}) {
  for (double h : {0.0002, 0.0005, 0.001}) {
    if (only_h > 0.0 && std::abs(h - only_h) > 1e-6) {
      continue;
    }
    for (double mu : {0.15, 0.3, 0.45}) {
      for (double along : {-0.002, -0.001, 0.0, 0.001, 0.002}) {
        for (double across : {-0.0015, -0.0008, -0.0003, 0.0, 0.0003, 0.0008, 0.0015}) {
          DcPlant p = base;
          p.jack.h = h;
          p.jack.chamfer = ch;
          p.mu = mu;
          const Result r = simulate(p, dc, p.jack.c - Eigen::Vector2d(along, across));
          ++runs;
          good += inserted(r) ? 1 : 0;
          max_push = std::max(max_push, r.push);
          max_down = std::max(max_down, r.down_search);
          std::printf("h %.1f edge %.1f mu %.2f vision off %+.1f along %+.1f across: %s%s\n", h * 1e3, ch * 1e3, mu,
                      along * 1e3, across * 1e3, describe(r).c_str(), inserted(r) ? "" : "  <--");
        }
      }
    }
  }
  }
  std::printf("sweep: %d of %d inserted; push along at most %.1f N, down in the search at most %.1f N\n", good, runs,
              max_push, max_down);
  return failures ? 1 : 0;
}
