// Batched journal training environment. The table layout mirrors env.py.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <new>

namespace {

struct Params {
    double p_loop, p01, p10, blockage_loss, rho, snr_floor, dt;
    double progress_reward, lateness_weight, iteration_cost, completion_reward;
    double miss_penalty, open_reward, lambda_r, lambda_w, kappa_r, kappa_w, stop_eta;
    double innovation, slot_bandwidth, power[2], snr_db[16], snr_lin[16], decay[75];
};

struct Option {
    double back_bits, qexec, utility, ref_qexec, ret_deadline, round_deadline[4];
};

struct Profile {
    double cdf, width, fidelity, reference, reference_index;
    double threshold[3], forward[2];
    Option options[7];
};

// Independent SplitMix64 streams for the channel and each QPU workload.
struct Stream {
    std::uint64_t state;
    std::uint64_t next() {
        std::uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    double uniform() { return static_cast<double>(next() >> 11) * 0x1.0p-53; }
    int index(int n) { return static_cast<int>(uniform() * n); }
};

enum Stage { Pre = 1, Forward, Execute, Return, Post, Decision };

struct Node {
    Stream rng;
    const Profile *profile;
    const Option *option;
    bool loop;
    Stage stage;
    int horizon, kmax, round, pre, qexec, post, start, ready, delivered;
    int initial_pre, initial_post;
    double threshold, progress, forward, back, utility, deadline;

    void choose_option(int shots, int pre_slots, int post_slots) {
        option = &profile->options[shots];
        deadline = option->round_deadline[pre_slots + post_slots - 2];
    }

    void start_round(int shots, int now, const Params &p) {
        stage = Pre;
        start = now;
        ready = delivered = -1;
        ++round;
        if (loop && round == 1) {
            pre = initial_pre;
            post = initial_post;
        } else {
            pre = 1 + rng.index(loop ? 2 : 3);
            post = 1 + rng.index(2);
        }
        choose_option(shots, pre, post);
        forward = profile->forward[round > 1];
        back = option->back_bits;
        qexec = static_cast<int>(option->qexec);
        const double decay = loop ? p.decay[horizon * 25 + round - 1] : 1.0;
        utility = decay * option->utility * profile->fidelity;
    }

    void release(int now, const Params &p, const Profile *open_profiles, int n_open,
                 const Profile *loop_profiles, int n_loop) {
        loop = rng.uniform() < p.p_loop;
        const Profile *first = loop ? loop_profiles : open_profiles;
        const int size = loop ? n_loop : n_open;
        profile = std::upper_bound(first, first + size, rng.uniform(),
            [](double value, const Profile &x) { return value < x.cdf; });
        round = 0;
        progress = 0;
        if (!loop) {
            kmax = 1;
            start_round(rng.index(4), now, p);
            threshold = p.stop_eta * utility;
            return;
        }
        horizon = rng.index(3);
        kmax = 15 + 5 * horizon;
        threshold = profile->threshold[horizon];
        // At first Decision the reference spec is visible, but no stage
        // counters or queues have been loaded. Preserve its deadline at Pre.
        stage = Decision;
        start = ready = delivered = -1;
        forward = back = 0;
        pre = qexec = post = 0;
        initial_pre = 1 + rng.index(2);
        initial_post = 1 + rng.index(2);
        choose_option(static_cast<int>(profile->reference_index), initial_pre, initial_post);
    }

    bool step(const Params &p, int end, int shots, double service, double &total_reward) {
        switch (stage) {
        case Pre:
            if (--pre == 0) stage = Forward;
            break;
        case Forward:
            forward = std::max(0.0, forward - service);
            if (forward == 0) stage = Execute;
            break;
        case Execute:
            if (--qexec == 0) {
                stage = Return;
                ready = end;
            }
            break;
        case Return:
            back = std::max(0.0, back - service);
            if (back == 0) {
                stage = Post;
                delivered = end;
            }
            break;
        case Post: {
            if (--post > 0) break;
            // Match the reference's subtraction of absolute timestamps in
            // seconds. The on-time test at equality is sensitive to rounding.
            const double round_time = end * p.dt - start * p.dt;
            const double return_time = delivered * p.dt - ready * p.dt;
            const double late_r = std::max(0.0, return_time - option->ret_deadline * p.dt);
            const double late_w = std::max(0.0, round_time - deadline * p.dt);
            if (!loop) {
                total_reward += (round_time <= deadline * p.dt ? p.open_reward : 0)
                       - p.lambda_r * late_r - p.lambda_w * late_w;
                return true;
            }
            const double raw = utility * std::exp(-p.kappa_r * late_r - p.kappa_w * late_w);
            const double gained = std::min(raw, std::max(0.0, threshold - progress));
            progress += gained;
            const double late = late_r / std::max(p.dt, option->ret_deadline * p.dt)
                              + late_w / std::max(p.dt, deadline * p.dt);
            total_reward += p.progress_reward * (gained / std::max(1.0, threshold))
                         - p.lateness_weight * late - p.iteration_cost;
            const bool reached = progress >= threshold;
            if (reached) total_reward += p.completion_reward;
            else if (round == kmax) total_reward -= p.miss_penalty;
            if (reached || round == kmax) return true;
            stage = Decision;
            break;
        }
        case Decision:
            if (shots < 0 || shots >= 7) shots = 3;
            start_round(shots, end, p);
            break;
        }
        return false;
    }

    void write_obs(int now, float *out) const {
        out[0] = stage;
        out[1] = loop;
        out[2] = kmax;
        out[3] = round;
        out[4] = progress;
        out[5] = threshold;
        out[6] = forward;
        out[7] = back;
        out[8] = pre;
        out[9] = qexec;
        out[10] = post;
        out[11] = profile->width;
        out[12] = loop ? profile->reference : 0;
        out[13] = profile->fidelity;
        out[14] = option->ret_deadline;
        out[15] = deadline;
        out[16] = ready >= 0 ? now - ready : 0;
        out[17] = start >= 0 ? now - start : 0;
        out[18] = option->ref_qexec;
    }
};

struct Env {
    const Params *params;
    const Profile *open_profiles, *loop_profiles;
    int n_open, n_loop;
    Node nodes[4];
    Stream channel;
    bool blocked[4];
    double fading[4], channel_gain[4];

    void observe(int now, float *out) {
        const Params &p = *params;
        // Two Box–Muller pairs provide four independent Gaussian innovations.
        double noise[4];
        for (int j = 0; j < 4; j += 2) {
            double radius = p.innovation * std::sqrt(-2 * std::log(1 - channel.uniform()));
            double angle = 6.283185307179586 * channel.uniform();
            noise[j] = radius * std::cos(angle);
            noise[j + 1] = radius * std::sin(angle);
        }
        for (int i = 0; i < 4; ++i) {
            float *obs = out + 24 * i;
            nodes[i].write_obs(now, obs);
            if (channel.uniform() < (blocked[i] ? p.p10 : p.p01)) blocked[i] = !blocked[i];
            fading[i] = p.rho * fading[i] + noise[i];
            obs[19] = blocked[i];
            const double shift = fading[i] - (blocked[i] ? p.blockage_loss : 0);
            channel_gain[i] = std::exp(0.23025850929940458 * shift);
            for (int m = 0; m < 4; ++m) obs[20 + m] = p.snr_db[4 * i + m] + shift;
        }
    }

    void step(int end, const int *owners, const float *power, const int *shots,
              float *out, double &total_reward) {
        const Params &p = *params;
        int counts[4] = {}, group_size[2] = {};
        double shares[4] = {}, totals[2] = {};
        for (int m = 0; m < 4; ++m) {
            int i = owners[m];
            if (i >= 0 && i < 4) ++counts[i];
        }
        for (int i = 0; i < 4; ++i) {
            const Stage stage = nodes[i].stage;
            if (!counts[i] || (stage != Forward && stage != Return)) continue;
            const int dir = stage == Return;
            shares[i] = power[i] > 0 && std::isfinite(power[i]) ? power[i] : 0;
            totals[dir] += shares[i];
            ++group_size[dir];
        }
        double per_band[4] = {}, service[4] = {};
        for (int i = 0; i < 4; ++i) {
            const Stage stage = nodes[i].stage;
            if (!counts[i] || (stage != Forward && stage != Return)) continue;
            const int dir = stage == Return;
            const float share = totals[dir] > 0 ? shares[i] / totals[dir] : 1. / group_size[dir];
            per_band[i] = share * p.power[dir] / counts[i];
        }
        for (int m = 0; m < 4; ++m) {
            const int i = owners[m];
            if (i < 0 || i >= 4 || per_band[i] == 0) continue;
            const double snr = std::max(p.snr_floor, p.snr_lin[i * 4 + m] * channel_gain[i]);
            service[i] += p.slot_bandwidth * std::log2(1 + snr * per_band[i]);
        }
        for (int i = 0; i < 4; ++i) {
            if (nodes[i].step(p, end, shots[i], service[i], total_reward)) {
                nodes[i].release(end, p, open_profiles, n_open, loop_profiles, n_loop);
            }
        }
        observe(end, out);
    }
};
} // namespace

extern "C" std::size_t state_size(std::size_t params, std::size_t profile) {
    return params == sizeof(Params) && profile == sizeof(Profile) ? sizeof(Env) : 0;
}

extern "C" void setup(Env *states, int batch, std::uint64_t seed, const Params *params,
                      const Profile *open_profiles, int n_open, const Profile *loop_profiles,
                      int n_loop, float *obs) {
    for (int b = 0; b < batch; ++b) {
        Env &env = *new (states + b) Env{};
        env.params = params;
        env.open_profiles = open_profiles;
        env.loop_profiles = loop_profiles;
        env.n_open = n_open;
        env.n_loop = n_loop;
        Stream master{seed + b};
        env.channel.state = master.next();
        for (Node &node : env.nodes) {
            node.rng.state = master.next();
            node.release(0, *params, open_profiles, n_open, loop_profiles, n_loop);
        }
        env.observe(0, obs + b * 96);
    }
}

extern "C" void advance_system(Env *states, int batch, int end, const int *owners,
                               const float *powers, const int *shots,
                               float *obs, double *rewards) {
    for (int b = 0; b < batch; ++b) {
        const int k = 4 * b;
        rewards[b] = 0;
        states[b].step(end, owners + k, powers + k, shots + k, obs + 96 * b,
                       rewards[b]);
    }
}
