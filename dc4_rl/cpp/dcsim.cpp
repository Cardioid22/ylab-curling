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
//
// Fast path (fast = true): while only the delivered stone moves and it is far from every other
// stone, no contact is possible, so one physics step is just the FCV1 friction/curl update
// (copied from SimulatorFCV1::Step) followed by Box2D's integration with zero gravity, force and
// damping (c += h * v, a += h * w). Both are evaluated here with the same float expressions, and
// the state is handed to the official simulator well before the stone comes close to another
// stone (early enough that the resting stones are asleep again in Box2D before any contact, as in
// the plain run). tests/verify_fast_path.py checks that the results are bit-identical.

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <memory>
#include <thread>
#include <vector>

#include <box2d/b2_math.h>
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

// One FCV1 velocity update (copy of SimulatorFCV1::Step for one body) + Box2D integration
// (b2Island::Solve with gravity = force = damping = 0 and no contacts).
inline void FastStep(b2Vec2& c, float& a, b2Vec2& v, float& w, float dt) {
    b2Vec2 normalized_stone_velocity = v;
    float stone_speed = normalized_stone_velocity.Normalize();
    float const angular_velocity = w;
    constexpr float kGravity = 9.80665f;
    if (stone_speed > std::numeric_limits<float>::epsilon()) {
        float const longitudinal_acceleration = -(0.00200985f / (stone_speed + 0.06385782f) + 0.00626286f) * kGravity;
        float const new_stone_speed = stone_speed + longitudinal_acceleration * dt;
        if (new_stone_speed <= 0.f) {
            v = b2Vec2_zero;
        } else {
            auto yaw_rate = [&]() -> float {
                if (std::abs(angular_velocity) <= std::numeric_limits<float>::epsilon()) return 0.f;
                return (angular_velocity > 0.f ? 1.0f : -1.0f) * 0.00820f * std::pow(stone_speed, -0.8f);
            };
            float const yaw = yaw_rate() * dt;
            float const longitudinal_velocity = new_stone_speed * std::cos(yaw);
            float const transverse_velocity = new_stone_speed * std::sin(yaw);
            b2Vec2 const& e_longitudinal = normalized_stone_velocity;
            b2Vec2 const e_transverse = e_longitudinal.Skew();
            v = longitudinal_velocity * e_longitudinal + transverse_velocity * e_transverse;
        }
    }
    if (std::abs(angular_velocity) > std::numeric_limits<float>::epsilon()) {
        float const angular_accel = -0.025f / std::max(stone_speed, 0.001f) * dt;
        float new_angular_velocity = 0.f;
        if (std::abs(angular_velocity) <= std::abs(angular_accel)) {
            new_angular_velocity = 0.f;
        } else {
            new_angular_velocity = angular_velocity + angular_accel * angular_velocity / std::abs(angular_velocity);
        }
        w = new_angular_velocity;
    }
    c += dt * v;
    a += dt * w;
}

// Copy of SimulatorFCV1::CalculateShot (official inverse model) in which the single-stone run
// uses FastStep instead of a Box2D world. Bit-identical to the official function
// (tests/verify_fast_path.py --calc).
dc::moves::Shot CalculateShotFast(dc::Vector2 const& target_position, float const target_speed,
                                  float const shot_angular_velocity) {
    using dc::Vector2;

    if (target_speed < 0.f)
        throw std::invalid_argument("SimulatorFCV1::CalculateShot: target_speed must be non-negative.");
    if (target_speed > 4.f)
        throw std::invalid_argument("SimulatorFCV1::CalculateShot: target_speed is too large.");

    auto const target_r = target_position.Length();
    if (target_r < 0.1f)
        throw std::invalid_argument("SimulatorFCV1::CalculateShot: target_position is too close to the origin.");

    float const v0_speed = [target_r, target_speed] {
        if (target_speed <= 0.05f) {
            float constexpr kC0[] = { 0.0005048122574925176,0.2756242531609261 };
            float constexpr kC1[] = { 0.00046669575066030805,-29.898958358378636,-0.0014030973174948508 };
            float constexpr kC2[] = { 0.13968687866736632,0.41120940058777616 };

            float const c0 = kC0[0] * target_r + kC0[1];
            float const c1 = -kC1[0] * std::log(target_r + kC1[1]) + kC1[2];
            float const c2 = kC2[0] * target_r + kC2[1];

            return std::sqrt(c0 * target_speed * target_speed + c1 * target_speed + c2);
        } else if (target_speed <= 1.f) {
            float constexpr kC0[] = { -0.0014309170115803444,0.9858457898438147 };
            float constexpr kC1[] = { -0.0008339331735471273,-29.86751291726946,-0.19811799977982522 };
            float constexpr kC2[] = { 0.13967323742978,0.42816312110477517 };

            float const c0 = kC0[0] * target_r + kC0[1];
            float const c1 = -kC1[0] * std::log(target_r + kC1[1]) + kC1[2];
            float const c2 = kC2[0] * target_r + kC2[1];

            return std::sqrt(c0 * target_speed * target_speed + c1 * target_speed + c2);
        } else {
            float constexpr kC0[] = { 1.0833113118071224e-06,-0.00012132851917870833,0.004578093297561233,0.9767006869364527 };
            float constexpr kC1[] = { 0.07950648211492622,-8.228225657195706,-0.05601306077702578 };
            float constexpr kC2[] = { 0.14140440186382008,0.3875782508767419 };

            float const c0 = kC0[0] * target_r * target_r * target_r + kC0[1] * target_r * target_r + kC0[2] * target_r + kC0[3];
            float const c1 = -kC1[0] * std::log(target_r + kC1[1]) + kC1[2];
            float const c2 = kC2[0] * target_r + kC2[1];

            return std::sqrt(c0 * target_speed * target_speed + c1 * target_speed + c2);
        }
    }();

    if (target_speed >= v0_speed)
        throw std::invalid_argument("SimulatorFCV1::CalculateShot: target_speed is too large for the target_position.");

    float angular_velocity = acos(-1.0) / 2.0 * (shot_angular_velocity > 0 ? 1 : -1);
    Vector2 const delta = [angular_velocity, v0_speed, target_speed] {
        b2Vec2 c(0.f, 0.f), v(0.f, v0_speed);
        float a = 0.f, w = angular_velocity;
        constexpr float kDt = 0.001f;   // SimulatorFCV1Factory default
        while (v.LengthSquared() > std::numeric_limits<float>::epsilon()
               || w > std::numeric_limits<float>::epsilon()) {
            auto const speed = std::hypot(v.x, v.y);
            if (speed <= target_speed) return Vector2(c.x, c.y);
            FastStep(c, a, v, w, kDt);
        }
        return Vector2(c.x, c.y);
    }();

    float const delta_angle = std::atan2(delta.x, delta.y);
    float const target_angle = std::atan2(target_position.y, target_position.x);
    float const v0_angle = target_angle + delta_angle;
    return dc::moves::Shot { v0_speed, angular_velocity, v0_angle };
}

class Engine {
public:
    // A fresh simulator (Box2D world) is created for every shot: a reused world keeps broad-phase
    // and contact history from earlier shots, which changes results at the 1e-6 m level.
    explicit Engine(float seconds_per_frame) : dt_(seconds_per_frame) {}

    // pos: 16*2 floats, present: 16 flags. The thrown stone index must be absent.
    // record_every > 0: keep the moving stones every `record_every` physics steps (0.1 s = 100 steps)
    ShotResult Run(float const* pos, bool const* present, int shooter,
                   float vx, float vy, float omega, int record_every = 0, bool fast = true) {
        sims::ISimulator::AllStones stones;
        for (int i = 0; i < kStones; ++i) {
            if (present[i]) {
                stones[i].emplace(dc::Vector2(pos[2 * i], pos[2 * i + 1]), 0.f,
                                  dc::Vector2(0.f, 0.f), 0.f);
            }
        }
        stones[shooter].emplace(dc::Vector2(0.f, 0.f), 0.f, dc::Vector2(vx, vy), omega);
        {
            sims::SimulatorFCV1Factory factory;
            factory.seconds_per_frame = dt_;
            sim_ = factory.CreateSimulator();
        }
        sim_->SetStones(stones);

        ShotResult r;
        float const dt = sim_->GetSecondsPerFrame();
        auto record = [&](sims::ISimulator::AllStones const& cur, bool stopped) {
            if (record_every > 0 && (r.steps % record_every == 0 || stopped)) {
                Frame f{r.steps * dt, {}};
                for (int i = 0; i < kStones; ++i) {
                    auto const& s = cur[i];
                    if (s && (i == shooter || s->translational_velocity.Length() > 0.f))
                        f.stones.push_back({static_cast<float>(i), s->position.x, s->position.y});
                }
                if (!f.stones.empty() || stopped) r.trajectory.push_back(std::move(f));
            }
        };

        if (fast) {
            b2Vec2 c(0.f, 0.f), v(vx, vy);
            float a = 0.f, w = omega;
            auto shooter_state = [&] {
                stones[shooter].emplace(dc::Vector2(c.x, c.y), a, dc::Vector2(v.x, v.y), w);
            };
            while (true) {
                bool const valid = c.x + kRadius < kSheetWidth / 2.f
                                && c.x - kRadius > -kSheetWidth / 2.f
                                && c.y - kRadius < kBackLineY;
                if (!valid) {               // delivered stone leaves play; the others are at rest
                    stones[shooter] = std::nullopt;
                    sim_->SetStones(stones);
                    record(stones, true);
                    Finish(r);
                    return r;
                }
                bool const stopped = !(v.LengthSquared() > std::numeric_limits<float>::epsilon()
                                       || w > std::numeric_limits<float>::epsilon());
                if (record_every > 0 && (r.steps % record_every == 0 || stopped)) {
                    shooter_state();
                    record(stones, stopped);
                }
                if (stopped) {
                    shooter_state();
                    sim_->SetStones(stones);
                    Finish(r);
                    return r;
                }
                // hand over while the gap is larger than ~0.8 s of travel + 0.3 m
                float const speed = v.Length();
                bool near = false;
                for (int i = 0; i < kStones && !near; ++i) {
                    if (i == shooter || !stones[i]) continue;
                    float const dx = stones[i]->position.x - c.x, dy = stones[i]->position.y - c.y;
                    near = std::sqrt(dx * dx + dy * dy) - 2.f * kRadius < speed * 0.8f + 0.3f;
                }
                if (near) {
                    shooter_state();
                    sim_->SetStones(stones);
                    sim_->Step();
                    ++r.steps;
                    break;              // continue with the official simulator
                }
                FastStep(c, a, v, w, dt);
                ++r.steps;
            }
        }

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
            record(cur, stopped);
            if (stopped) break;
            sim_->Step();
            ++r.steps;
        }
        Finish(r);
        return r;
    }

    void Finish(ShotResult& r) {
        auto fin = sim_->GetStones();
        for (int i = 0; i < kStones; ++i) {
            auto const& s = fin[i];
            if (s && s->position.y + kRadius > kHogLineY) {
                r.present[i] = true;
                r.pos[2 * i] = s->position.x;
                r.pos[2 * i + 1] = s->position.y;
            }
        }
    }

private:
    float dt_;
    std::unique_ptr<sims::ISimulator> sim_;
};

using FArr = py::array_t<float, py::array::c_style | py::array::forcecast>;
using BArr = py::array_t<bool, py::array::c_style | py::array::forcecast>;

// Single shot. Returns (positions (16,2), present (16,), physics steps).
py::tuple simulate(FArr pos, BArr present, int shooter, float vx, float vy, float omega,
                   float seconds_per_frame, int record_every, bool fast) {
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
        r = eng->Run(p.data(), pr.data(), shooter, vx, vy, omega, record_every, fast);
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
                         FArr shot, int n_threads, float seconds_per_frame, bool fast) {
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
                auto r = eng.Run(P + b * kStones * 2, PR + b * kStones, SH[b], S[3 * b], S[3 * b + 1], S[3 * b + 2], 0, fast);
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
py::tuple calculate_shot(float target_x, float target_y, float target_speed, bool spin_ccw, bool fast) {
    float const omega = spin_ccw ? 1.f : -1.f;
    dc::moves::Shot shot;
    if (fast) {
        shot = CalculateShotFast(dc::Vector2(target_x, target_y), target_speed, omega);
    } else {
        thread_local std::unique_ptr<sims::ISimulator> base;
        if (!base) base = sims::SimulatorFCV1Factory().CreateSimulator();
        shot = static_cast<sims::SimulatorFCV1*>(base.get())->CalculateShot(dc::Vector2(target_x, target_y), target_speed, omega);
    }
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
          py::arg("record_every") = 0, py::arg("fast") = true);
    m.def("simulate_batch", &simulate_batch, py::arg("pos"), py::arg("present"), py::arg("shooter"),
          py::arg("shot"), py::arg("n_threads") = 0, py::arg("seconds_per_frame") = 0.001f, py::arg("fast") = true);
    m.def("calculate_shot", &calculate_shot, py::arg("target_x"), py::arg("target_y"),
          py::arg("target_speed"), py::arg("spin_ccw"), py::arg("fast") = true);
}
