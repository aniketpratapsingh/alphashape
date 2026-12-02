// PatchMatch cost core, shared by the two pm_* kernels.
//
// One lane owns one *active* pixel of the checkerboard colour: the 64 lanes of
// a workgroup cover the 64 pixels of one colour in an 8x16 output tile, so no
// lane is ever idle. Only the neighbour view records are staged in shared
// memory (1.5 KB); everything else is read from global memory, where the tile's
// overlapping windows are served from cache. That keeps shared-memory pressure
// low enough for several workgroups per core, which the branchy, divergent
// inner loop needs to hide latency.
//
// The cost is the CPU's multiview_cost(), term for term and in the same order:
// ZNCC per neighbour over the same sampled window, the 75%-of-window visibility
// quorum that makes k_eff = min(best_k, votes), per-neighbour costs clamped to
// [0, 2] and a sentinel of 2.0.

const int PM_TILE_X = 8;
const int PM_TILE_Y = 16;  // 64 colour pixels = one lane each

shared float s_views[PM_MAX_NEIGHBOURS * PM_VIEW_STRIDE];
shared uint s_view_ints[PM_MAX_NEIGHBOURS * PM_VIEW_INT_STRIDE];
// Window offsets are read by every candidate of every neighbour; staging them
// removes ~49 global loads per candidate.
shared ivec2 s_offsets[PM_MAX_SAMPLES];

// Pixel of one lane: the n-th pixel of the checkerboard colour inside the
// workgroup's 8x16 tile. A tile's first pixel has colour (origin.x + origin.y) &
// 1; within the tile the column parity flips with the row, so the 64
// same-colour pixels are four per row over sixteen rows.
//
// pc.row_offset shifts the tile grid down by whole tiles, so one half-sweep can
// be issued as several row bands: at a large image size one dispatch would
// otherwise run for seconds on a GPU shared with the display. The shift is a
// multiple of PM_TILE_Y, so (origin.x + origin.y) & 1 -- and therefore which
// colour each lane owns -- is unchanged: a band's workgroup covers exactly the
// pixels the full dispatch's workgroup of the same index covers. Combined with
// the red-black fixed-point property (every propagation source is the opposite
// colour, i.e. a pixel this half-sweep does not write), banding is a pure
// scheduling change and the result is bit-identical.
ivec2 lane_pixel(int lane) {
    ivec2 origin = ivec2(int(gl_WorkGroupID.x) * PM_TILE_X,
                         int(gl_WorkGroupID.y) * PM_TILE_Y + int(pc.row_offset));
    int local_parity = (int(pc.colour) ^ ((origin.x + origin.y) & 1));
    int ly = lane / (PM_TILE_X / 2);
    int ordinal = lane % (PM_TILE_X / 2);
    // (lx + ly) & 1 must equal local_parity, so the column parity flips per row.
    int lx_parity = local_parity ^ (ly & 1);
    return ivec2(origin.x + 2 * ordinal + lx_parity, origin.y + ly);
}

// Stages the neighbour view records and the window offsets: a few hundred
// bytes, loaded once per workgroup instead of once per candidate per lane.
void stage_views() {
    int nn = int(pc.n_neighbours);
    int total = nn * PM_VIEW_STRIDE;
    for (int i = int(gl_LocalInvocationID.x); i < total; i += PM_LANES) {
        s_views[i] = views[i];
    }
    total = nn * PM_VIEW_INT_STRIDE;
    for (int i = int(gl_LocalInvocationID.x); i < total; i += PM_LANES) {
        s_view_ints[i] = view_ints[i];
    }
    for (int i = int(gl_LocalInvocationID.x); i < int(pc.n_samples); i += PM_LANES) {
        s_offsets[i] = ivec2(offsets[2 * i], offsets[2 * i + 1]);
    }
    memoryBarrierShared();
    barrier();
}

// Reference texture test: the mean over the full sampled window, as the CPU
// measures it (the precomputed array holds the CPU's edge-clamped values).
bool window_is_textured(int pixel) {
    int n = int(pc.n_samples);
    int window_base = pixel * n;
    float sum = 0.0;
    float sq = 0.0;
    for (int k = 0; k < n; ++k) {
        float v = ref_windows[window_base + k];
        sum += v;
        sq += v * v;
    }
    float inv = 1.0 / float(n);
    float mean = sum * inv;
    float var = max(0.0, sq - sum * mean);
    return sqrt(var * inv) >= pc.min_texture;
}

// Plane depth at window sample k for a candidate plane (rho, n), with the
// CPU's validity rule: a sample is skipped when the plane is edge-on or behind
// the reference camera.
// True when reference window sample k of pixel (x, y) is masked (WP-15.3).
bool ref_sample_masked(int x, int y, int k) {
    if ((pc.mask_flags & 1u) == 0u) {
        return false;
    }
    ivec2 off = s_offsets[k];
    return mask_byte_set_at(0u, (y + off.y) * int(pc.width) + (x + off.x));
}

float candidate_depth(int x, int y, int k, float rho, vec3 n) {
    if (ref_sample_masked(x, y, k)) {
        return 0.0;  // masked reference sample: out of the sample set
    }
    ivec2 off = s_offsets[k];
    int b = ((y + off.y) * int(pc.width) + (x + off.x)) * 3;
    vec3 bearing = vec3(bearings[b + 0], bearings[b + 1], bearings[b + 2]);
    float nb = dot(n, bearing);
    if (nb < -PM_FACING_EPS && rho / nb > 0.0) {
        return rho / nb;
    }
    return 0.0;
}

// ZNCC over the window for one neighbour, mirroring neighbour_cost().
// Per-neighbour constants, loaded once per pixel instead of once per candidate
// (they never change across the ~9 candidates of a half-sweep).
struct ViewData {
    vec3 fcx;
    vec2 b;
    vec4 radial;
    vec4 tangential;  // p1, p2, p3, p4
    float m[9];
    vec3 c;
    int vw;
    int vh;
    int type;
    int image_base;
    int mask_base;  // byte base of this view's mask, -1 = unmasked
    float max_x;
    float max_y;
};

ViewData load_view(int view) {
    int vint = view * PM_VIEW_INT_STRIDE;
    int vpar = view * PM_VIEW_STRIDE;
    ViewData v;
    v.vw = int(s_view_ints[vint + 0]);
    v.vh = int(s_view_ints[vint + 1]);
    v.type = int(s_view_ints[vint + 2]);
    v.image_base = int(s_view_ints[vint + 3]);
    v.mask_base = int(s_view_ints[vint + PM_VIEW_MASK_BASE]);
    v.fcx = vec3(s_views[vpar + 0], s_views[vpar + 1], s_views[vpar + 2]);
    v.b = vec2(s_views[vpar + 3], s_views[vpar + 4]);
    v.radial = vec4(s_views[vpar + 5], s_views[vpar + 6], s_views[vpar + 7], s_views[vpar + 8]);
    v.tangential = vec4(s_views[vpar + 9], s_views[vpar + 10], s_views[vpar + 11],
                        s_views[vpar + 12]);
    for (int i = 0; i < 9; ++i) {
        v.m[i] = s_views[vpar + 13 + i];
    }
    v.c = vec3(s_views[vpar + 22], s_views[vpar + 23], s_views[vpar + 24]);
    v.max_x = float(v.vw - 1);
    v.max_y = float(v.vh - 1);
    return v;
}

float neighbour_cost(int x, int y, int n_base, int min_valid, float dq[PM_MAX_SAMPLES],
                     ViewData v, out int valid_out, out bool voted_out) {
    int n = int(pc.n_samples);
    int window_base = (y * int(pc.width) + x) * n;

    precise float ref_sum = 0.0, ref_sq = 0.0, nb_sum = 0.0, nb_sq = 0.0, cross_sum = 0.0;
    int valid = 0;
    int masked_count = 0;
    // Sums are accumulated about the first valid sample so the variance and
    // covariance below do not cancel catastrophically; contracted multiply-adds
    // (NVIDIA fuses them) otherwise change the result near ties.
    float r0 = 0.0, m0 = 0.0;
    for (int k = 0; k < n; ++k) {
        float depth_q = dq[k];
        if (!(depth_q > 0.0)) {
            continue;  // edge-on or behind the reference camera for every view
        }
        // Even if every remaining sample were valid, a window that has already
        // lost too many cannot reach the quorum: stop early, as the CPU does.
        // Apart from skipping work for views that cannot see the pixel (most of
        // a nadir grid), this shortens the loop the optimiser has to reason
        // about, which matters when it is building the module at -O.
        if (v.mask_base < 0 && valid + (n - k) < min_valid) {
            valid_out = valid;
            voted_out = false;
            return PM_NO_MATCH_COST;
        }
        ivec2 off = s_offsets[k];
        int bi = ((y + off.y) * int(pc.width) + (x + off.x)) * 3;
        vec3 bq = vec3(bearings[bi + 0], bearings[bi + 1], bearings[bi + 2]);
        // X_n = depth_q * (M b_q) + c (the CPU's `depth_q * mb[k] + view.c`).
        vec3 x_n = depth_q * vec3(v.m[0] * bq.x + v.m[1] * bq.y + v.m[2] * bq.z,
                                  v.m[3] * bq.x + v.m[4] * bq.y + v.m[5] * bq.z,
                                  v.m[6] * bq.x + v.m[7] * bq.y + v.m[8] * bq.z) +
                   v.c;
        if (!(x_n.z > PM_CAMERA_Z_EPS)) {
            continue;
        }
        vec2 pixel;
        if (!project_point(v.type, v.vw, v.vh, x_n, v.fcx, v.b, v.radial, v.tangential,
                           pixel)) {
            continue;
        }
        // Convention bridge: project() puts the top-left pixel centre at
        // (0.5, 0.5), sample_image() at (0, 0).
        float sx = pixel.x - 0.5;
        float sy = pixel.y - 0.5;
        if (sx < -0.5 || sy < -0.5 || sx > v.max_x + 0.5 || sy > v.max_y + 0.5) {
            continue;
        }
        if (v.mask_base >= 0) {
            // A masked neighbour sample leaves the sums (WP-15.3); the nearest
            // pixel is the CPU's rule.
            int mx = clamp(int(floor(sx + 0.5)), 0, v.vw - 1);
            int my = clamp(int(floor(sy + 0.5)), 0, v.vh - 1);
            if (mask_byte_set_at(uint(v.mask_base), my * v.vw + mx)) {
                ++masked_count;
                continue;
            }
        }
        float r = ref_windows[window_base + k];
        float m = sample_image(v.image_base, v.vw, v.vh, sx, sy);
        if (valid == 0) {
            r0 = r;
            m0 = m;
        }
        r -= r0;
        m -= m0;
        ref_sum += r;
        ref_sq += r * r;
        nb_sum += m;
        nb_sq += m * m;
        cross_sum += r * m;
        ++valid;
    }
    valid_out = valid;
    int need = min_valid;
    if (v.mask_base >= 0) {
        need = max(3, (3 * (n_base - masked_count) + 3) / 4);
    }
    voted_out = valid >= need;
    if (!voted_out) {
        return PM_NO_MATCH_COST;
    }
    float inv = 1.0 / float(valid);
    float ref_mean = ref_sum * inv;
    float nb_mean = nb_sum * inv;
    precise float ref_var = max(0.0, ref_sq - ref_sum * ref_mean);
    precise float nb_var = max(0.0, nb_sq - nb_sum * nb_mean);
    if (ref_var <= 1e-12 || nb_var <= 1e-12) {
        return PM_NO_MATCH_COST;
    }
    precise float covariance = cross_sum - ref_sum * nb_mean;
    float z = clamp(covariance / sqrt(ref_var * nb_var), -1.0, 1.0);
    return 1.0 - z;
}

// Multi-view cost: mean of the best_k smallest voting costs, with
// k_eff = min(best_k, votes). Only neighbours that see at least 75% of the
// window vote; geometric invisibility is never folded in as a phantom 2.0.
// With pc.cost_margin > 0 (Q2) only the entries within best[0] + margin are
// averaged, so a half-occluded voting neighbour cannot dilute the mean.
float multiview_cost(int x, int y, float rho, vec3 plane_normal) {
    int n_samples = int(pc.n_samples);
    // Live reference samples: all of them unless the reference is masked.
    int n_live = n_samples;
    if ((pc.mask_flags & 1u) != 0u) {
        for (int k = 0; k < n_samples; ++k) {
            if (ref_sample_masked(x, y, k)) {
                --n_live;
            }
        }
    }
    int min_valid = (3 * n_live + 3) / 4;  // ceil(0.75 * live samples)
    // Candidate-level plane depths, computed once and shared by every
    // neighbour (the CPU's prepare_candidate), and the validity bound the
    // quorum is judged against.
    float dq[PM_MAX_SAMPLES];
    int candidate_valid = 0;
    for (int k = 0; k < n_samples; ++k) {
        dq[k] = candidate_depth(x, y, k, rho, plane_normal);
        if (dq[k] > 0.0) {
            ++candidate_valid;
        }
    }
    if (n_live == 0 || candidate_valid < min_valid) {
        return PM_NO_MATCH_COST;
    }
    const int want = int(pc.best_k);
    // Only best[0 .. filled-1] is ever read, and `filled` only grows by writing
    // the slot first, so the array is fully defined where it is live. `want` is
    // clamped to [1, n_neighbours] by the host, so best[want - 1] below is in
    // range on every path.
    float best[PM_MAX_NEIGHBOURS];
    int filled = 0;
    int votes = 0;
    int nn = int(pc.n_neighbours);
    for (int j = 0; j < nn; ++j) {
        int valid = 0;
        bool voted = false;
        float cost = neighbour_cost(x, y, n_live, min_valid, dq, load_view(j), valid, voted);
        if (!voted) {
            continue;
        }
        ++votes;
        if (filled < want) {
            int i = filled;
            while (i > 0 && best[i - 1] > cost) {
                best[i] = best[i - 1];
                --i;
            }
            best[i] = cost;
            ++filled;
        } else if (cost < best[want - 1]) {
            int i = want - 1;
            while (i > 0 && best[i - 1] > cost) {
                best[i] = best[i - 1];
                --i;
            }
            best[i] = cost;
        }
    }
    if (votes == 0) {
        return PM_NO_MATCH_COST;
    }
    int k_eff = min(want, votes);
    // Q2 adaptive min+margin: narrow the average to the entries that agree with
    // the best one. k_eff caps it, so this can only shrink the set. margin 0
    // skips the branch and reproduces the plain mean bit for bit.
    int kept = k_eff;
    if (pc.cost_margin > 0.0) {
        float limit = best[0] + pc.cost_margin;
        kept = 1;
        while (kept < k_eff && best[kept] <= limit) {
            ++kept;
        }
    }
    float total = 0.0;
    for (int t = 0; t < kept; ++t) {
        total += best[t];
    }
    return total / float(kept);
}

// The best hypothesis found for one pixel.
struct Best {
    float depth;
    vec3 normal;
    float cost;
};

// Snap a hypothesis into a valid plane and evaluate it, as
// evaluate_hypothesis(). A candidate equal to the incumbent reproduces its cost
// and can never be strictly cheaper, so it is skipped.
//
// Takes and returns `Best` by value rather than through `inout`: an aggregate
// `inout` parameter is a Function-storage pointer that the caller has to copy
// back after the call, which is undefined behaviour territory and exactly the
// shape the optimiser is least likely to preserve. A value parameter is a plain
// SSA value with nothing to copy back.
Best evaluate_hypothesis(int x, int y, float depth, vec3 n, vec3 b_p, Best best) {
    if (!(depth > pc.depth_min && depth < pc.depth_max)) {
        return best;
    }
    float nb = dot(n, b_p);
    if (nb >= -PM_FACING_EPS) {
        return best;
    }
    if (depth == best.depth && n == best.normal) {
        return best;
    }
    float cost = multiview_cost(x, y, depth * nb, n);
    if (cost < best.cost) {
        best.cost = cost;
        best.depth = depth;
        best.normal = n;
    }
    return best;
}

vec3 pixel_bearing(int pixel) {
    return vec3(bearings[pixel * 3 + 0], bearings[pixel * 3 + 1], bearings[pixel * 3 + 2]);
}

// Propagate pixel q's plane onto pixel p (as propagate()), reading q from the
// state buffers of the previous half-sweep. Returns the updated `Best`, like
// evaluate_hypothesis(): no aggregate `inout` anywhere in the search core.
Best propagate(int x, int y, int q, vec3 b_p, Best best) {
    float qd = state_depth[q];
    if (!(qd > 0.0)) {
        return best;
    }
    vec3 n = vec3(state_normal[q * 3 + 0], state_normal[q * 3 + 1], state_normal[q * 3 + 2]);
    if (dot(n, n) < 1e-12) {
        return best;
    }
    float rho_q = qd * dot(n, pixel_bearing(q));
    float denom = dot(n, b_p);
    if (denom >= -PM_FACING_EPS) {
        return best;
    }
    return evaluate_hypothesis(x, y, rho_q / denom, n, b_p, best);
}
