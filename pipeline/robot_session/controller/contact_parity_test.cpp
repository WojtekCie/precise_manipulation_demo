// Open-loop parity of the contact policy (docs/rl_io_spec.md v2 §10, gate G5): the exported network (policy.h) on the
// observation sequences of export_policy.py --contact's reference rollouts.
//
//   ./contact_parity_test ../policies/s1_vi_152.txt ../policies/s1_vi_152_reference.csv
//
// Pass: |C++ - the exported float64 actor| < 1e-5 on every action of every step (the reference's ref* columns); the
// difference to rsl_rl's float32 actor (rsl* columns) is reported. Also: act() allocates nothing and its time.

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <new>
#include <sstream>
#include <string>
#include <vector>

#include "policy.h"

static std::atomic<long> g_allocations{0};
void* operator new(std::size_t size) {
  ++g_allocations;
  if (void* p = std::malloc(size)) {
    return p;
  }
  throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

int main(int argc, char** argv) {
  if (argc != 3) {
    std::cerr << "usage: contact_parity_test <policy.txt> <reference.csv>" << std::endl;
    return 2;
  }
  try {
    const contact::PolicyFile policy(argv[1]);
    const contact::Network& net = policy.network();
    std::ifstream file(argv[2]);
    if (!file) {
      throw std::runtime_error(std::string("cannot open ") + argv[2]);
    }
    std::string line;
    std::getline(file, line);  // header
    std::vector<std::vector<double>> rows;
    while (std::getline(file, line)) {
      std::vector<double> row;
      std::stringstream ss(line);
      std::string cell;
      while (std::getline(ss, cell, ',')) {
        row.push_back(std::stod(cell));
      }
      if (row.size() != 2 + contact::kObs + 2 * contact::kActions) {
        throw std::runtime_error("reference row with " + std::to_string(row.size()) + " columns");
      }
      rows.push_back(row);
    }
    contact::Network::State state = net.newState();
    contact::VecObs obs;
    contact::VecAct y;
    double worst_ref = 0.0, worst_rsl = 0.0, total_us = 0.0, max_us = 0.0;
    int episodes = 0;
    long allocations = 0;
    double last_world = -1.0;
    for (const std::vector<double>& row : rows) {
      if (row[0] != last_world || row[1] == 0.0) {
        if (row[1] != 0.0) {
          throw std::runtime_error("an episode does not start at step 0");
        }
        contact::Network::reset(state);
        last_world = row[0];
        ++episodes;
      }
      for (int i = 0; i < contact::kObs; ++i) {
        obs(i) = row[2 + i];
      }
      const long before = g_allocations.load();
      const auto start = std::chrono::steady_clock::now();
      net.act(obs, state, y);
      const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
      allocations += g_allocations.load() - before;
      total_us += us;
      max_us = std::max(max_us, us);
      for (int i = 0; i < contact::kActions; ++i) {
        worst_rsl = std::max(worst_rsl, std::abs(y(i) - row[2 + contact::kObs + i]));
        worst_ref = std::max(worst_ref, std::abs(y(i) - row[2 + contact::kObs + contact::kActions + i]));
      }
    }
    std::cout << "policy " << argv[1] << " (" << policy.meta("mode") << ", iteration " << policy.meta("iteration")
              << ", checkpoint sha256 " << policy.meta("checkpoint_sha256").substr(0, 16) << ")" << std::endl;
    std::cout << episodes << " episodes, " << rows.size() << " steps: max |C++ - exported float64| " << worst_ref
              << ", max |C++ - rsl_rl float32| " << worst_rsl << std::endl;
    std::cout << "act(): mean " << total_us / rows.size() << " us, max " << max_us << " us, allocations " << allocations
              << std::endl;
    const bool ok = worst_ref < 1e-5 && allocations == 0 && !rows.empty();
    std::cout << (ok ? "all passed" : "FAILED") << std::endl;
    return ok ? 0 : 1;
  } catch (const std::exception& e) {
    std::cerr << e.what() << std::endl;
    return 1;
  }
}
