// The toy plant's search and shape setup for the contact episode (shared by contact_robot_test and contact_rt_mock):
// tilt_slide_test's search config with the contact handoff, the plant's start rotation, the shape table entry whose
// lead is the plant's, and stage 1's B3d defaults. The toy plant is not the simulation (tilt_slide_plant.h).
#pragma once

#include "contact_robot.h"
#include "tilt_slide.h"

namespace contact_toy {

inline tilt_slide::Config searchConfig() {
  tilt_slide::Config config;  // tilt_slide_test's
  config.yaw_stiffness = 30.0;
  config.approach = 0.002;
  config.force_sign = 1.0;
  config.spiral = false;
  config.lead_run_up = 0.0085;
  config.slide_length = 0.018;
  config.lines = 1;
  config.line_spacing = 0.00075;
  config.spiral_pitch = 0.003;
  config.spiral_radius = 0.006;
  config.located_radius = 0.0;
  config.contact_handoff = true;
  config.tilt_deg = 4.0;
  return config;
}

inline const Eigen::Matrix3d kStart = Eigen::Vector3d(1.0, -1.0, -1.0).asDiagonal();  // the plant's start (EE down)

// The shape table entry for the plant: H = kStart (P upright = the start), the lead at the plant's.
inline contact::ShapeInfo plantShape(const tilt_slide::TiltSlide& ts, double lead_error) {
  contact::ShapeInfo s;
  s.name = "round";
  s.hand_in_peg = kStart;
  const Eigen::Vector3d lead = kStart * ts.upright().transpose() * ts.leadOffsetUpright();
  s.leads.resize(1, 7);
  s.leads << 0.2, 1.0, 0.0, lead.x() + lead_error, lead.y(), lead.z(), 0.0122;
  return s;
}

inline contact::ControllerConfig b3dConfig() {
  contact::ControllerConfig cc;  // stage 1's B3d defaults (contact_primitive.h, contact_controller.h)
  cc.prim.dither_tilt = 0.013963;
  cc.prim.dither_hz = 0.5;
  cc.prim.travel_cap_holes = contact::kInf;
  return cc;
}

}  // namespace contact_toy
