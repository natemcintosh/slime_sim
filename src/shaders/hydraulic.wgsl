// Hydraulic Physarum polycephalum solver (Tero et al. 2010 + shuttle streaming).
// 8-neighbor 2D lattice with 4-color SOR Kirchhoff pressure solve,
// adaptive tube conductivity ODE, GPU protoplasm volume conservation,
// and peristaltic flow visualization.

const SQRT2: f32 = 1.41421356;
const INV_SQRT2: f32 = 0.70710678;

struct HydraulicParams {
    width: u32,
    height: u32,
    conserve_mass: u32,   // 1 = gently conserve total protoplasm volume on GPU
    _pad0: u32,
    omega: f32,           // SOR relaxation factor (~1.65)
    gamma: f32,           // Tero nonlinearity exponent (0.8..2.2)
    decay: f32,           // Tube atrophy rate alpha
    dt: f32,              // Time step for conductivity update
    flux_gain: f32,       // Scales |Q| into f(|Q|)
    pulse_phase: f32,     // Oscillating shuttle-streaming phase (radians)
    wave_sign: f32,       // Smoothly oscillating shuttle-streaming direction (-1..+1)
    target_mass: f32,     // Target total conductivity volume when conserve_mass == 1
    food_viz_weight: f32, // Station glow visibility
    _pad1: f32,
    _pad2: f32,
    _pad3: f32,
}

@group(0) @binding(0) var<uniform> params: HydraulicParams;
// 1.0 = land, 0.0 = Lake Michigan water barrier
@group(0) @binding(1) var<storage, read> land_mask: array<f32>;
// Station food glow [0, 1] for visualization
@group(0) @binding(2) var<storage, read> station_glow: array<f32>;
// Active source/sink current I_i; values > 1e15 pin the reference node to p = 0.0 (Kirchhoff ground)
@group(0) @binding(3) var<storage, read> source_sink: array<f32>;
// Node hydrostatic pressure p_i (updated in-place via 4-color SOR)
@group(0) @binding(4) var<storage, read_write> pressure: array<f32>;
// Undirected edge conductivities owned by cell (x,y):
// .x = East (x+1,y), .y = South (x,y+1), .z = SE (x+1,y+1), .w = SW (x-1,y+1)
@group(0) @binding(5) var<storage, read_write> cond: array<vec4<f32>>;
// Smoothed flux magnitude per cell for crisp shuttle-streaming rendering
@group(0) @binding(6) var<storage, read_write> cell_flux: array<f32>;
// Index 0: atomic fixed-point sum of conductivity mass (×256); updated each step
@group(0) @binding(7) var<storage, read_write> mass_accum: array<atomic<u32>, 1>;
// Index 0: smoothed GPU volume-conservation multiplier applied in update_conductivity
@group(0) @binding(8) var<storage, read_write> volume_scale: array<f32, 1>;

// Per-pass checkerboard color (0..3) for race-free 8-neighbor SOR
struct ColorPass {
    color: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}
@group(1) @binding(0) var<uniform> color_pass: ColorPass;

fn cell_idx(x: u32, y: u32) -> u32 {
    return y * params.width + x;
}

// Pass 1: 4-color SOR Kirchhoff pressure solver.
// Solves sum_j (D_ij / L_ij) * (p_i - p_j) = I_i on land cells.
@compute @workgroup_size(8, 8)
fn solve_pressure(@builtin(global_invocation_id) id: vec3<u32>) {
    let x = id.x;
    let y = id.y;
    if (x >= params.width || y >= params.height) {
        return;
    }

    // 4-color checkerboard decouples all 8 neighbors so in-place SOR is race-free
    let color = (x & 1u) | ((y & 1u) << 1u);
    if (color != color_pass.color) {
        return;
    }

    let idx = cell_idx(x, y);
    if (land_mask[idx] < 0.5) {
        pressure[idx] = 0.0;
        return;
    }

    let src = source_sink[idx];
    if (src > 1e15) {
        pressure[idx] = 0.0;
        return;
    }

    let c_own = cond[idx];
    var sum_c = 0.0;
    var sum_cp = 0.0;

    // East (x+1, y)
    if (x + 1u < params.width) {
        let n = cell_idx(x + 1u, y);
        let c = c_own.x;
        sum_c += c;
        sum_cp += c * pressure[n];
    }
    // West (x-1, y)
    if (x > 0u) {
        let n = cell_idx(x - 1u, y);
        let c = cond[n].x;
        sum_c += c;
        sum_cp += c * pressure[n];
    }
    // South (x, y+1)
    if (y + 1u < params.height) {
        let n = cell_idx(x, y + 1u);
        let c = c_own.y;
        sum_c += c;
        sum_cp += c * pressure[n];
    }
    // North (x, y-1)
    if (y > 0u) {
        let n = cell_idx(x, y - 1u);
        let c = cond[n].y;
        sum_c += c;
        sum_cp += c * pressure[n];
    }
    // South-East (x+1, y+1)
    if (x + 1u < params.width && y + 1u < params.height) {
        let n = cell_idx(x + 1u, y + 1u);
        let c = c_own.z * INV_SQRT2;
        sum_c += c;
        sum_cp += c * pressure[n];
    }
    // North-West (x-1, y-1)
    if (x > 0u && y > 0u) {
        let n = cell_idx(x - 1u, y - 1u);
        let c = cond[n].z * INV_SQRT2;
        sum_c += c;
        sum_cp += c * pressure[n];
    }
    // South-West (x-1, y+1)
    if (x > 0u && y + 1u < params.height) {
        let n = cell_idx(x - 1u, y + 1u);
        let c = c_own.w * INV_SQRT2;
        sum_c += c;
        sum_cp += c * pressure[n];
    }
    // North-East (x+1, y-1)
    if (x + 1u < params.width && y > 0u) {
        let n = cell_idx(x + 1u, y - 1u);
        let c = cond[n].w * INV_SQRT2;
        sum_c += c;
        sum_cp += c * pressure[n];
    }

    if (sum_c > 1e-6) {
        let p_gs = (src + sum_cp) / sum_c;
        let p_old = pressure[idx];
        pressure[idx] = clamp(p_old + params.omega * (p_gs - p_old), -50.0, 50.0);
    }
}

fn update_edge(d: f32, p_a: f32, p_b: f32, inv_len: f32, valid: bool, v_scale: f32) -> vec2<f32> {
    if (!valid) {
        return vec2<f32>(0.0, 0.0);
    }
    let q = abs(d * inv_len * (p_a - p_b));
    let q_scaled = q * params.flux_gain;
    let q_pow = pow(max(q_scaled, 0.0), params.gamma);
    let feedback = q_pow / (1.0 + q_pow);
    var d_new = d + params.dt * (feedback - params.decay * d);
    if (params.conserve_mass != 0u) {
        d_new *= v_scale;
    }
    d_new = clamp(d_new, 0.001, 4.0);
    return vec2<f32>(d_new, q);
}

// Pass 2: Tero et al. (2010) conductivity update + cell flux & mass tracking.
@compute @workgroup_size(8, 8)
fn update_conductivity(@builtin(global_invocation_id) id: vec3<u32>) {
    let x = id.x;
    let y = id.y;
    if (x >= params.width || y >= params.height) {
        return;
    }

    let idx = cell_idx(x, y);
    if (land_mask[idx] < 0.5) {
        cond[idx] = vec4<f32>(0.0);
        cell_flux[idx] = 0.0;
        return;
    }

    let p = pressure[idx];
    let c = cond[idx];
    let v_scale = volume_scale[0];

    let valid_e = (x + 1u < params.width) && (land_mask[cell_idx(x + 1u, y)] > 0.5);
    let valid_s = (y + 1u < params.height) && (land_mask[cell_idx(x, y + 1u)] > 0.5);
    let valid_se = (x + 1u < params.width) && (y + 1u < params.height)
        && (land_mask[cell_idx(x + 1u, y + 1u)] > 0.5);
    let valid_sw = (x > 0u) && (y + 1u < params.height)
        && (land_mask[cell_idx(x - 1u, y + 1u)] > 0.5);

    let pe = select(p, pressure[cell_idx(min(x + 1u, params.width - 1u), y)], valid_e);
    let ps = select(p, pressure[cell_idx(x, min(y + 1u, params.height - 1u))], valid_s);
    let pse = select(
        p,
        pressure[cell_idx(min(x + 1u, params.width - 1u), min(y + 1u, params.height - 1u))],
        valid_se,
    );
    let psw = select(
        p,
        pressure[cell_idx(max(x, 1u) - 1u, min(y + 1u, params.height - 1u))],
        valid_sw,
    );

    let re = update_edge(c.x, p, pe, 1.0, valid_e, v_scale);
    let rs = update_edge(c.y, p, ps, 1.0, valid_s, v_scale);
    let rse = update_edge(c.z, p, pse, INV_SQRT2, valid_se, v_scale);
    let rsw = update_edge(c.w, p, psw, INV_SQRT2, valid_sw, v_scale);

    let c_new = vec4<f32>(re.x, rs.x, rse.x, rsw.x);
    cond[idx] = c_new;

    // Smooth flux magnitude for glowing shuttle-streaming visualization
    let max_q = max(max(re.y, rs.y), max(rse.y, rsw.y));
    cell_flux[idx] = mix(cell_flux[idx], max_q, 0.25);

    // Track total conductivity volume in fixed-point (×128) for GPU mass conservation
    let local_sum = c_new.x + c_new.y + c_new.z * SQRT2 + c_new.w * SQRT2;
    atomicAdd(&mass_accum[0], u32(local_sum * 128.0));
}

// Pass 2b: 1-thread GPU volume conservation update (no CPU readback needed).
@compute @workgroup_size(1)
fn update_volume_scale() {
    let raw = atomicExchange(&mass_accum[0], 0u);
    let total_mass = f32(raw) / 128.0;
    if (params.conserve_mass != 0u && total_mass > 1.0) {
        let ratio = params.target_mass / total_mass;
        volume_scale[0] = clamp(pow(ratio, 0.12), 0.96, 1.04);
    } else {
        volume_scale[0] = 1.0;
    }
}

// Pass 3: Render tube thickness + pulsing shuttle-streaming cytoplasm to colour texture.
@group(1) @binding(1) var colour_out: texture_storage_2d<rgba8unorm, write>;

@compute @workgroup_size(8, 8)
fn render_colour(@builtin(global_invocation_id) id: vec3<u32>) {
    let x = id.x;
    let y = id.y;
    if (x >= params.width || y >= params.height) {
        return;
    }

    let coord = vec2<i32>(i32(x), i32(y));
    let idx = cell_idx(x, y);

    if (land_mask[idx] < 0.5) {
        textureStore(colour_out, coord, vec4<f32>(0.04, 0.11, 0.22, 1.0));
        return;
    }

    // Gather max conductivity across all 8 incident edges for continuous veins
    let c_own = cond[idx];
    var d_max = max(max(c_own.x, c_own.y), max(c_own.z, c_own.w));
    if (x > 0u) {
        d_max = max(d_max, cond[cell_idx(x - 1u, y)].x);
    }
    if (y > 0u) {
        d_max = max(d_max, cond[cell_idx(x, y - 1u)].y);
    }
    if (x > 0u && y > 0u) {
        d_max = max(d_max, cond[cell_idx(x - 1u, y - 1u)].z);
    }
    if (x + 1u < params.width && y > 0u) {
        d_max = max(d_max, cond[cell_idx(x + 1u, y - 1u)].w);
    }

    // Tone-map vein thickness (pruned ~0.001 -> dark, active highways 0.4..2.0 -> bright)
    let vein = smoothstep(0.03, 1.15, d_max);
    let core = smoothstep(0.35, 1.80, d_max);

    // Traveling peristaltic shuttle-streaming wave along the hydrostatic pressure gradient
    let p = pressure[idx];
    let flux = cell_flux[idx];
    let flux_vis = clamp(flux * params.flux_gain * 0.45, 0.0, 1.0);
    let wave = 0.5 + 0.5 * sin(params.pulse_phase - p * 3.0 * params.wave_sign);
    let pulse = wave * flux_vis * vein;

    // Biological Physarum palette: deep amber veins -> bright golden core + luminous cytoplasmic pulses
    var rgb = vec3<f32>(0.02, 0.02, 0.03);
    rgb += vec3<f32>(0.78, 0.52, 0.08) * vein;
    rgb += vec3<f32>(0.28, 0.36, 0.34) * core;
    rgb += vec3<f32>(0.58, 0.55, 0.32) * pulse;

    // Subtle warm glow at Chicago station food nodes
    let glow = station_glow[idx] * params.food_viz_weight;
    rgb += vec3<f32>(0.90, 0.65, 0.20) * glow * 0.45;

    textureStore(colour_out, coord, vec4<f32>(clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0));
}
