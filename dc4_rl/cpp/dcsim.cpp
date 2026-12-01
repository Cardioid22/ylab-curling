// Python binding of the official DigitalCurling FCV1 simulator for RL.
//
// Coordinates: sheet coordinates of the DigitalCurling library
// (thrown stone starts at (0, 0) and moves toward +y, tee = (0, 38.405)).
// Angular velocity follows the simulator convention: counter-clockwise positive.
//
// Stone removal follows the official DigitalCurling3 ApplyMove(), except the hog line check:
//   - while moving: removed if it touches a side boundary or is completely past the back line
//   - after all stones stop: removed if it does not reach the hog line
//     (DC4 server keeps a stone that touches the hog line; DC3 required it to be completely past.
//      Checked against the DC4 server simulator.so, see tests/verify_server_sim.py)
// Rules such as the free guard zone are applied in Python (dcrl/rules.py).

#include <array>
#include <cmath>
#include <memory>
#include <thread>
#include <vector>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include "simulator_fcv1.hpp"
#include "simulator_fcv1_factory.hpp"

namespace py = pybind11;
namespace dc = digitalcurling;
namespace sims = digitalcurling::simulators;

namespace {

constexpr int kStones = dc::StoneCoordinate::kStoneMax;  // 16
constexpr float kRadius = dc::Stone::kRadius;              // 0.145
constexpr float kHogLineY = dc::coordinate::kHogLineY;     // 32.004
constexpr float kBackLineY = dc::coordinate::kBackLineY;   // 40.234
constexpr float kSheetWidth = 4.75f;                       // DigitalCurling3 default

struct Frame {
    float t;
    std::vector<std::array<float, 3>> stones;  // (slot, x, y) of moving stones
};

struct ShotResult {
    std::array<float, kStones * 2> pos{};
    std::array<bool, kStones> present{};
    long steps = 0;
    std::vector<Frame> trajectory;
};

class Engine {
public:
    explicit Engine(float seconds_per_frame) {
        sims::SimulatorFCV1Factory factory;
        factory.seconds_per_frame = seconds_per_frame;
        sim_ = factory.CreateSimulator();
    }

    // pos: 16*2 floats, present: 16 flags. The thrown stone index must be absent.
    // record_every > 0: keep the moving stones every `record_every` physics steps (0.1 s = 100 steps)
    ShotResult Run(float const* pos, bool const* present, int shooter,
                   float vx, float vy, float omega, int record_every = 0) {
        sims::ISimulator::AllStones stones;
        for (int i = 0; i < kStones; ++i) {
            if (present[i]) {
                stones[i].emplace(dc::Vector2(pos[2 * i], pos[2 * i + 1]), 0.f,
                                  dc::Vector2(0.f, 0.f), 0.f);
            }
        }
        stones[shooter].emplace(dc::Vector2(0.f, 0.f), 0.f, dc::Vector2(vx, vy), omega);
        sim_->SetStones(stones);

        ShotResult r;
        while (true) {
            auto cur = sim_->GetStones();
            bool removed = false;
            for (auto& s : cur) {
                if (!s) continue;
                float const x = s->position.x, y = s->position.y;
                bool const valid = x + kRadius < kSheetWidth / 2.f
                                && x - kRadius > -kSheetWidth / 2.f
                                && y - kRadius < kBackLineY;
                if (!valid) { s = std::nullopt; removed = true; }
            }
            if (removed) sim_->SetStones(cur);
            bool const stopped = sim_->AreAllStonesStopped();
            if (record_every > 0 && (r.steps % record_every == 0 || stopped)) {
                Frame f{r.steps * sim_->GetSecondsPerFrame(), {}};
                for (int i = 0; i < kStones; ++i) {
                    auto const& s = cur[i];
                    if (s && (i == shooter || s->translational_velocity.Length() > 0.f))
                        f.stones.push_back({static_cast<float>(i), s->position.x, s->position.y});
                }
                if (!f.stones.empty() || stopped) r.trajectory.push_back(std::move(f));
            }
            if (stopped) break;
            sim_->Step();
            ++r.steps;
        }

        auto fin = sim_->GetStones();
        for (int i = 0; i < kStones; ++i) {
            auto const& s = fin[i];
            if (s && s->position.y + kRadius > kHogLineY) {
                r.present[i] = true;
                r.pos[2 * i] = s->position.x;
                r.pos[2 * i + 1] = s->position.y;
            }
        }
        return r;
    }

private:
    std::unique_ptr<sims::ISimulator> sim_;
};

using FArr = py::array_t<float, py::array::c_style | py::array::forcecast>;
using BArr = py::array_t<bool, py::array::c_style | py::array::forcecast>;

// Single shot. Returns (positions (16,2), present (16,), physics steps).
py::tuple simulate(FArr pos, BArr present, int shooter, float vx, float vy, float omega,
                   float seconds_per_frame, int record_every) {
    if (pos.size() != kStones * 2 || present.size() != kStones)
        throw std::invalid_argument("pos must be (16,2) and present (16,)");
    if (shooter < 0 || shooter >= kStones) throw std::invalid_argument("bad shooter index");
    std::vector<float> p(pos.data(), pos.data() + kStones * 2);
    std::array<bool, kStones> pr{};
    for (int i = 0; i < kStones; ++i) pr[i] = present.data()[i];
    ShotResult r;
    {
        py::gil_scoped_release release;
        thread_local std::unique_ptr<Engine> eng;
        thread_local float eng_dt = -1.f;
        if (!eng || eng_dt != seconds_per_frame) { eng = std::make_unique<Engine>(seconds_per_frame); eng_dt = seconds_per_frame; }
        r = eng->Run(p.data(), pr.data(), shooter, vx, vy, omega, record_every);
    }
    FArr out_pos({kStones, 2});
    BArr out_present(kStones);
    std::copy(r.pos.begin(), r.pos.end(), out_pos.mutable_data());
    std::copy(r.present.begin(), r.present.end(), out_present.mutable_data());
    if (record_every <= 0) return py::make_tuple(out_pos, out_present, r.steps);
    py::list traj;
    for (auto const& f : r.trajectory) {
        py::list st;
        for (auto const& s : f.stones) st.append(py::make_tuple(static_cast<int>(s[0]), s[1], s[2]));
        traj.append(py::make_tuple(f.t, st));
    }
    return py::make_tuple(out_pos, out_present, r.steps, traj);
}

// Batch of shots, split over threads.
// pos (B,16,2), present (B,16), shooter (B,), shot (B,3) = (vx, vy, omega).
py::tuple simulate_batch(FArr pos, BArr present, py::array_t<int, py::array::c_style | py::array::forcecast> shooter,
                         FArr shot, int n_threads, float seconds_per_frame) {
    auto const B = static_cast<long>(shooter.size());
    if (pos.size() != B * kStones * 2 || present.size() != B * kStones || shot.size() != B * 3)
        throw std::invalid_argument("shape mismatch");
    FArr out_pos({B, static_cast<long>(kStones), 2L});
    BArr out_present({B, static_cast<long>(kStones)});
    float const* P = pos.data();
    bool const* PR = present.data();
    int const* SH = shooter.data();
    float const* S = shot.data();
    float* OP = out_pos.mutable_data();
    bool* OPR = out_present.mutable_data();
    if (n_threads <= 0) n_threads = static_cast<int>(std::thread::hardware_concurrency());
    {
        py::gil_scoped_release release;
        auto worker = [&](long begin, long end) {
            Engine eng(seconds_per_frame);
            for (long b = begin; b < end; ++b) {
                auto r = eng.Run(P + b * kStones * 2, PR + b * kStones, SH[b], S[3 * b], S[3 * b + 1], S[3 * b + 2]);
                std::copy(r.pos.begin(), r.pos.end(), OP + b * kStones * 2);
                std::copy(r.present.begin(), r.present.end(), OPR + b * kStones);
            }
        };
        std::vector<std::thread> ths;
        long const chunk = (B + n_threads - 1) / n_threads;
        for (long t = 0; t < n_threads; ++t) {
            long const b0 = t * chunk, b1 = std::min(B, b0 + chunk);
            if (b0 >= b1) break;
            ths.emplace_back(worker, b0, b1);
        }
        for (auto& th : ths) th.join();
    }
    return py::make_tuple(out_pos, out_present);
}

// Official inverse model: the shot that passes target_position with target_speed.
// Returns (vx, vy, omega) in simulator convention. spin_ccw: true -> counter-clockwise.
py::tuple calculate_shot(float target_x, float target_y, float target_speed, bool spin_ccw) {
    sims::SimulatorFCV1Factory factory;
    auto base = factory.CreateSimulator();
    auto* fcv1 = static_cast<sims::SimulatorFCV1*>(base.get());
    float const omega = spin_ccw ? 1.f : -1.f;
    auto shot = fcv1->CalculateShot(dc::Vector2(target_x, target_y), target_speed, omega);
    auto v = shot.ToVector2();
    return py::make_tuple(v.x, v.y, shot.angular_velocity);
}

}  // namespace

PYBIND11_MODULE(dcsim, m) {
    m.doc() = "Official DigitalCurling FCV1 simulator bound for RL (dc4_rl)";
    m.attr("N_STONES") = kStones;
    m.attr("STONE_RADIUS") = kRadius;
    m.attr("HOG_LINE_Y") = kHogLineY;
    m.attr("TEE_Y") = dc::coordinate::kTeeLineY;
    m.attr("BACK_LINE_Y") = kBackLineY;
    m.attr("HOUSE_RADIUS") = dc::coordinate::kHouseRadius;
    m.attr("SHEET_WIDTH") = kSheetWidth;
    m.def("simulate", &simulate, py::arg("pos"), py::arg("present"), py::arg("shooter"),
          py::arg("vx"), py::arg("vy"), py::arg("omega"), py::arg("seconds_per_frame") = 0.001f,
          py::arg("record_every") = 0);
    m.def("simulate_batch", &simulate_batch, py::arg("pos"), py::arg("present"), py::arg("shooter"),
          py::arg("shot"), py::arg("n_threads") = 0, py::arg("seconds_per_frame") = 0.001f);
    m.def("calculate_shot", &calculate_shot, py::arg("target_x"), py::arg("target_y"),
          py::arg("target_speed"), py::arg("spin_ccw"));
}
