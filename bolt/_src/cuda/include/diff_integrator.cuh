// Adaptive Euler for dbolt.Simulator. The stage graphs supply the same forces as
// their pullbacks. Keep controller state, accepted batch indices and replay on device.
namespace bolt {

constexpr int DIFF_WIDTH = NQ + NV + 2 * NM + NA + 3 * NS;

// Packed as dbolt.State.
__device__ inline StateRef diff_state(const IntArgs& a, int w, float* x) {
    float* act = x + NQ + NV;
    return {a.time + w, x, x + NQ, act + NM, act, act + 2 * NM, reinterpret_cast<vec3*>(act + 2 * NM + NA)};
}

struct DiffCursor {
    int run, rows, accepted, remaining, failed;
};

// A row contains the pre-step state and accepted h of every world. A zero h
// denotes an identity step. All-rejected rows are overwritten on the next trial.
extern "C" __global__ void __launch_bounds__(128) bolt_diff_accept(
    const __grid_constant__ IntArgs a, const __grid_constant__ IntOptions o,
    const double* end, const bool* limited, int* active, DiffCursor* cursor,
    float* state, float* full, float* half, float* tape, int n) {
    const int w = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (w >= n) return;
    const size_t offset = size_t(w) * DIFF_WIDTH;
    float* x = state + offset;
    float* row = tape + (size_t(cursor->rows) * n + w) * (DIFF_WIDTH + 1);
    const bool done = a.integration_done[w];
    bool accept = false;
    const float h = a.actual_step_size[w];
    if (!done) {
        const LaneModel lm = load_model(a, lane);
        const LaneWeights wt = load_weights(a, lane, lm);
        const LaneState y0 = load(diff_state(a, w, x), lane, lm);
        const LaneState y1 = load(diff_state(a, w, full + offset), lane, lm);
        const LaneState y2 = load(diff_state(a, w, half + offset), lane, lm);
        const float error = o.use_inf_norm ? state_error<true>(lane, lm, wt, y2, y1, y0)
                                           : state_error<false>(lane, lm, wt, y2, y1, y0);
        __syncwarp();
        if (lane == 0) {
            const float step = a.step_size[w];
            float prev = a.prev_error[w];
            accept = a.step_accepted[w];
            const float next = adjust_step_size(o, step, error, limited[w], prev, accept);
            const double t = end[w], target = a.next_time[w];
            const bool valid = isfinite(h) && isfinite(target) && (h > 0 || (h == 0 && target == y0.time));
            const bool exhausted = a.steps_attempted[w] >= 100000 && (!accept || t < target);
            const bool failed = !valid || exhausted || (!accept && next >= step);
            accept = accept && !failed;
            a.step_size[w] = next;
            a.error[w] = error;
            a.integration_failed[w] = failed;
            a.step_accepted[w] = accept;
            if (accept) {
                a.prev_error[w] = prev;
                a.time[w] = t;
                atomicExch(&cursor->accepted, 1);
            }
            if (failed) atomicExch(&cursor->failed, 1);
            if (failed || (accept && t >= target)) {
                a.integration_done[w] = true;
                atomicSub(active, 1);
            }
        }
        accept = __shfl_sync(0xffffffff, int(accept), 0) != 0;
    }
    if (lane == 0) row[DIFF_WIDTH] = accept ? h : 0.f;
    for (int i = lane; i < DIFF_WIDTH; i += 32) {
        row[i] = x[i];
        if (accept) x[i] = half[offset + i];
    }
}

extern "C" __global__ void bolt_diff_commit(DiffCursor* cursor, const int* active, int capacity) {
    cursor->rows += cursor->accepted;
    cursor->accepted = 0;
    cursor->remaining = *active;
    cursor->run = *active && cursor->rows < capacity && !cursor->failed;
}

// Read accepted batches in reverse for the VJP. In forward replay, use the
// prescribed h and save the new trajectory's inputs for its own backward.
extern "C" __global__ void bolt_diff_replay(const DiffCursor* cursor, float* tape, float* state,
                                            float* h, int n, int reverse) {
    const int w = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (w >= n) return;
    const int r = reverse ? cursor->run - 1 : cursor->rows - cursor->run;
    float* row = tape + (size_t(r) * n + w) * (DIFF_WIDTH + 1);
    float* x = state + size_t(w) * DIFF_WIDTH;
    if (lane == 0) h[w] = row[DIFF_WIDTH];
    for (int i = lane; i < DIFF_WIDTH; i += 32) {
        if (reverse) x[i] = row[i];
        else row[i] = x[i];
    }
}

}  // namespace bolt
