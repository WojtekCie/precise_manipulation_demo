// The residual contact policy's file and network (docs/rl_io_spec.md v2 §10): 36 observations -> rsl_rl's
// observation normaliser -> 1-layer LSTM -> ELU MLP -> 10 actions (the Gaussian's mean). Written by
// peg_board_env/export_policy.py --contact (`policy_v3`). The search policy of D1 (21 / 4, 2 LSTM layers) moved to
// search_policy.h.
//
// File: "policy_v3", then blocks "name rows cols" + rows * cols numbers (row-major), and lines "meta <key> <value>"
// (provenance: hashes, the checkpoint's path). No inf / nan in blocks (0 encodes "none" where stated).
//
// The weights are shared and immutable (Network); each episode owns a Network::State (LSTM h, c and scratch), so
// act() allocates nothing.

#pragma once

#include <cmath>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <Eigen/Dense>

namespace contact {

constexpr int kObs = 36;
constexpr int kActions = 10;
constexpr int kIoSpec = 2;
using VecObs = Eigen::Matrix<double, kObs, 1>;
using VecAct = Eigen::Matrix<double, kActions, 1>;
using Blocks = std::map<std::string, Eigen::MatrixXd>;

[[noreturn]] inline void fail(const std::string& message) { throw std::runtime_error("contact policy: " + message); }

inline const Eigen::MatrixXd& block(const Blocks& b, const std::string& name, int rows, int cols) {
  const auto it = b.find(name);
  if (it == b.end()) {
    fail("the policy file has no block " + name);
  }
  if ((rows >= 0 && it->second.rows() != rows) || (cols >= 0 && it->second.cols() != cols)) {
    fail("block " + name + " is " + std::to_string(it->second.rows()) + "x" + std::to_string(it->second.cols()) +
         ", expected " + std::to_string(rows) + "x" + std::to_string(cols));
  }
  return it->second;
}

inline double scalar(const Blocks& b, const std::string& name) { return block(b, name, 1, 1)(0, 0); }

// The network: normaliser, LSTM (PyTorch gate order i, f, g, o; one layer), MLP with ELU between layers.
class Network {
 public:
  struct State {
    Eigen::VectorXd x, gates, h, c;
    std::vector<Eigen::VectorXd> layers;
  };

  explicit Network(const Blocks& b) {
    mean_ = block(b, "norm_mean", 1, kObs).transpose();
    std_ = block(b, "norm_std", 1, kObs).transpose();
    eps_ = scalar(b, "norm_eps");
    w_ih_ = block(b, "lstm0_weight_ih", -1, kObs);
    hidden_ = static_cast<int>(w_ih_.rows()) / 4;
    if (hidden_ * 4 != w_ih_.rows() || hidden_ <= 0) {
      fail("lstm0_weight_ih rows are not 4 x hidden");
    }
    w_hh_ = block(b, "lstm0_weight_hh", 4 * hidden_, hidden_);
    bias_ = (block(b, "lstm0_bias_ih", 1, 4 * hidden_) + block(b, "lstm0_bias_hh", 1, 4 * hidden_)).transpose();
    if (b.count("lstm1_weight_ih")) {
      fail("more than one LSTM layer (this runtime has one, as stage 1)");
    }
    int in = hidden_;
    for (int i = 0; b.count("mlp" + std::to_string(i) + "_weight"); ++i) {
      const Eigen::MatrixXd& w = block(b, "mlp" + std::to_string(i) + "_weight", -1, in);
      mlp_w_.push_back(w);
      mlp_b_.push_back(block(b, "mlp" + std::to_string(i) + "_bias", 1, static_cast<int>(w.rows())).transpose());
      in = static_cast<int>(w.rows());
    }
    if (mlp_w_.empty() || in != kActions) {
      fail("the MLP does not map the LSTM state to 10 actions");
    }
    // The normaliser in float, as rsl_rl's (float32 observations, parameters and arithmetic).
    mean_f_ = mean_.cast<float>();
    scale_f_ = std_.cast<float>().array() + static_cast<float>(eps_);
  }

  State newState() const {
    State s;
    s.x = Eigen::VectorXd::Zero(kObs);
    s.gates = Eigen::VectorXd::Zero(4 * hidden_);
    s.h = Eigen::VectorXd::Zero(hidden_);
    s.c = Eigen::VectorXd::Zero(hidden_);
    for (const Eigen::MatrixXd& w : mlp_w_) {
      s.layers.push_back(Eigen::VectorXd::Zero(w.rows()));
    }
    return s;
  }

  static void reset(State& s) {
    s.h.setZero();
    s.c.setZero();
  }

  // y = the network's output for obs (before the normaliser); advances the LSTM state. No allocation.
  void act(const VecObs& obs, State& s, VecAct& y) const {
    for (int i = 0; i < kObs; ++i) {  // float32 normaliser, then double
      const float o = static_cast<float>(obs(i));
      s.x(i) = static_cast<double>((o - mean_f_(i)) / scale_f_(i));
    }
    s.gates.noalias() = w_ih_ * s.x;
    s.gates.noalias() += w_hh_ * s.h;
    s.gates += bias_;
    const int n = hidden_;
    for (int j = 0; j < n; ++j) {
      const double ig = sigmoid(s.gates(j));
      const double fg = sigmoid(s.gates(n + j));
      const double gg = std::tanh(s.gates(2 * n + j));
      const double og = sigmoid(s.gates(3 * n + j));
      s.c(j) = fg * s.c(j) + ig * gg;
      s.h(j) = og * std::tanh(s.c(j));
    }
    const Eigen::VectorXd* in = &s.h;
    for (size_t k = 0; k < mlp_w_.size(); ++k) {
      Eigen::VectorXd& out = s.layers[k];
      out.noalias() = mlp_w_[k] * (*in);
      out += mlp_b_[k];
      if (k + 1 < mlp_w_.size()) {
        for (int j = 0; j < out.size(); ++j) {
          out(j) = out(j) > 0.0 ? out(j) : std::expm1(out(j));
        }
      }
      in = &out;
    }
    y = s.layers.back();
  }

  int hidden() const { return hidden_; }
  const VecObs& mean() const { return mean_; }
  const VecObs& std() const { return std_; }
  double eps() const { return eps_; }

 private:
  static double sigmoid(double v) { return 1.0 / (1.0 + std::exp(-v)); }

  VecObs mean_, std_;
  double eps_ = 0.0;
  Eigen::Matrix<float, kObs, 1> mean_f_;
  Eigen::Array<float, kObs, 1> scale_f_;
  int hidden_ = 0;
  Eigen::MatrixXd w_ih_, w_hh_;
  Eigen::VectorXd bias_;
  std::vector<Eigen::MatrixXd> mlp_w_;
  std::vector<Eigen::VectorXd> mlp_b_;
};

// One shape's constants from the sim (rl_io_spec §8): its leads per clearance (d and lead_local in P, the hole's
// extent along d), hand_in_peg, yaw period, the primitive's travel cap (0: none).
struct ShapeInfo {
  std::string name;
  double yaw_period = 0.0;
  double travel_cap_holes = 0.0;
  Eigen::Matrix3d hand_in_peg = Eigen::Matrix3d::Identity();
  // rows: clearance_mm, d_x, d_y (P frame), lead x, y, z (P frame, m), hole_length_d (m)
  Eigen::MatrixXd leads;
};

// The policy file: the network, the contact / primitive constants of the training run, the shape table, provenance.
class PolicyFile {
 public:
  explicit PolicyFile(const std::string& path) : path_(path) {
    read(path);
    if (static_cast<int>(std::lround(scalar(blocks_, "io_spec"))) != kIoSpec) {
      fail(path + " has io_spec " + std::to_string(scalar(blocks_, "io_spec")) + ", this runtime is " +
           std::to_string(kIoSpec) + " (docs/rl_io_spec.md)");
    }
    if (std::lround(scalar(blocks_, "obs")) != kObs || std::lround(scalar(blocks_, "actions")) != kActions) {
      fail("obs / actions are not 36 / 10");
    }
    network_ = std::make_shared<Network>(blocks_);
    for (const char* name : {"round", "hexagon", "rectangle", "l_shape", "triangle"}) {
      const std::string s(name);
      if (!blocks_.count("shape_" + s)) {
        continue;
      }
      const Eigen::MatrixXd& row = block(blocks_, "shape_" + s, 1, 2);
      ShapeInfo info;
      info.name = s;
      info.yaw_period = row(0, 0);
      info.travel_cap_holes = row(0, 1);
      info.hand_in_peg = block(blocks_, "hand_" + s, 3, 3);
      info.leads = block(blocks_, "leads_" + s, -1, 7);
      if ((info.hand_in_peg.transpose() * info.hand_in_peg - Eigen::Matrix3d::Identity()).norm() > 1e-6) {
        fail("hand_" + s + " is not a rotation");
      }
      shapes_[s] = info;
    }
  }

  bool has(const std::string& name) const { return blocks_.count(name) > 0; }
  double get(const std::string& name) const { return scalar(blocks_, name); }
  const Eigen::MatrixXd& get(const std::string& name, int rows, int cols) const { return block(blocks_, name, rows, cols); }
  const Network& network() const { return *network_; }
  std::shared_ptr<const Network> sharedNetwork() const { return network_; }
  const ShapeInfo& shape(const std::string& name) const {
    const auto it = shapes_.find(name);
    if (it == shapes_.end()) {
      fail(path_ + " has no shape " + name);
    }
    return it->second;
  }
  const std::map<std::string, std::string>& meta() const { return meta_; }
  std::string meta(const std::string& key) const {
    const auto it = meta_.find(key);
    return it == meta_.end() ? std::string() : it->second;
  }
  const std::string& path() const { return path_; }

 private:
  void read(const std::string& path) {
    std::ifstream file(path);
    if (!file) {
      fail("cannot open " + path);
    }
    std::string magic;
    file >> magic;
    if (magic != "policy_v3") {
      fail(path + " is not a policy_v3 file (export it with export_policy.py --contact; D1 search policies are "
           "policy_v2, search_policy.h)");
    }
    std::string name;
    while (file >> name) {
      if (name == "meta") {
        std::string key, value;
        file >> key;
        std::getline(file, value);
        const size_t start = value.find_first_not_of(' ');
        meta_[key] = start == std::string::npos ? std::string() : value.substr(start);
        continue;
      }
      int rows = 0, cols = 0;
      if (!(file >> rows >> cols) || rows <= 0 || cols <= 0) {
        fail(path + ": bad block header for " + name);
      }
      Eigen::MatrixXd value(rows, cols);
      for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
          if (!(file >> value(r, c)) || !std::isfinite(value(r, c))) {
            fail(path + ": block " + name + " is truncated or not finite");
          }
        }
      }
      blocks_[name] = value;
    }
  }

  std::string path_;
  Blocks blocks_;
  std::map<std::string, std::string> meta_;
  std::shared_ptr<Network> network_;
  std::map<std::string, ShapeInfo> shapes_;
};

}  // namespace contact
