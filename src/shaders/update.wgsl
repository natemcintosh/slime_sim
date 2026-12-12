// Agent update shader: sense, steer, move, deposit

const PI: f32 = 3.14159265;
const TAU: f32 = 2.0 * PI;

struct Agent {
    position: vec2<f32>,
    angle: f32,
    species_index: u32,
    energy: f32,
    _padding: u32,
}

@group(0) @binding(0) var<uniform> params: SimParams;
@group(0) @binding(1) var<storage, read_write> agents: array<Agent>;
@group(0) @binding(2) var trail_read: texture_2d<f32>;
@group(0) @binding(3) var trail_write: texture_storage_2d<rgba16float, write>;
@group(0) @binding(4) var<storage, read> species: array<SpeciesSettings>;
@group(0) @binding(5) var food_map: texture_2d<f32>;
@group(0) @binding(6) var<storage, read_write> food_buffer: array<f32>;
@group(0) @binding(7) var<storage, read_write> population: array<atomic<u32>, 4>;

fn sense(agent: Agent, spec: SpeciesSettings, sensor_angle_offset: f32) -> f32 {
    let sensor_angle = agent.angle + sensor_angle_offset;
    let sensor_dir = vec2<f32>(cos(sensor_angle), sin(sensor_angle));
    let sensor_pos = agent.position + sensor_dir * spec.sensor_offset_dst;
    let sensor_centre_x = i32(sensor_pos.x);
    let sensor_centre_y = i32(sensor_pos.y);

    var sum: f32 = 0.0;
    let sense_weight = vec4<f32>(
        select(spec.enemy_weight, 1.0, agent.species_index == 0u),
        select(spec.enemy_weight, 1.0, agent.species_index == 1u),
        select(spec.enemy_weight, 1.0, agent.species_index == 2u),
        select(spec.enemy_weight, 1.0, agent.species_index == 3u),
    );

    let half = spec.sensor_size / 2;
    for (var offset_x = -half; offset_x <= half; offset_x++) {
        for (var offset_y = -half; offset_y <= half; offset_y++) {
            let sample_x = min(i32(params.width) - 1, max(0, sensor_centre_x + offset_x));
            let sample_y = min(i32(params.height) - 1, max(0, sensor_centre_y + offset_y));
            let sample = textureLoad(trail_read, vec2<i32>(sample_x, sample_y), 0);
            sum += dot(sense_weight, sample);

            // Sense food — always positive, bypasses inter-species repulsion.
            // Negative values in food_map represent impassable water barriers (e.g., Lake Michigan).
            if (params.competing_mode != 0u) {
                let food_idx = u32(sample_y) * params.width + u32(sample_x);
                let food_value = food_buffer[food_idx];
                sum += food_value * params.food_weight;
            } else {
                let food_value = textureLoad(food_map, vec2<i32>(sample_x, sample_y), 0).r;
                if (food_value < 0.0) {
                    sum -= 5.0;
                } else {
                    sum += food_value * params.food_weight;
                }
            }
        }
    }
    return sum;
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let idx = id.x;
    if (idx >= params.num_agents) {
        return;
    }

    var agent = agents[idx];

    // In competing mode, skip dead agents
    if (params.competing_mode != 0u) {
        if (agent.energy <= 0.0) {
            return;
        }
        atomicAdd(&population[agent.species_index], 1u);
    }

    let spec = species[agent.species_index];

    // Random number generation
    let random_seed = hash(u32(agent.position.y * f32(params.width) + agent.position.x) + hash(idx + params.frame));
    let random_steer = scale_to_01(random_seed);

    // Sense
    let weight_forward = sense(agent, spec, 0.0);
    let weight_left = sense(agent, spec, spec.sensor_angle_spacing);
    let weight_right = sense(agent, spec, -spec.sensor_angle_spacing);

    let turn_speed = spec.turn_speed * TAU;

    // Steer
    if (weight_forward > weight_left && weight_forward > weight_right) {
        // Continue straight
    } else if (weight_forward < weight_left && weight_forward < weight_right) {
        // Random turn
        agent.angle += (random_steer - 0.5) * 2.0 * turn_speed * params.delta_time;
    } else if (weight_right > weight_left) {
        // Turn right
        agent.angle -= random_steer * turn_speed * params.delta_time;
    } else if (weight_left > weight_right) {
        // Turn left
        agent.angle += random_steer * turn_speed * params.delta_time;
    }

    // Move
    let direction = vec2<f32>(cos(agent.angle), sin(agent.angle));
    var new_pos = agent.position + direction * spec.move_speed * params.delta_time;

    // Boundary wrapping / bouncing
    let w = f32(params.width);
    let h = f32(params.height);
    if (new_pos.x < 0.0 || new_pos.x >= w || new_pos.y < 0.0 || new_pos.y >= h) {
        // Bounce off walls
        let random2 = hash(random_seed);
        new_pos = clamp(new_pos, vec2<f32>(0.0), vec2<f32>(w - 1.0, h - 1.0));
        agent.angle = scale_to_01(random2) * TAU;
    } else if (params.competing_mode == 0u) {
        // Bounce off impassable water barriers (negative food_map pixels)
        let target_coord = vec2<i32>(i32(new_pos.x), i32(new_pos.y));
        if (textureLoad(food_map, target_coord, 0).r < 0.0) {
            let random2 = hash(random_seed);
            new_pos = agent.position;
            agent.angle = scale_to_01(random2) * TAU;
        }
    }
    agent.position = new_pos;

    // Energy cost for movement (competing mode)
    if (params.competing_mode != 0u) {
        agent.energy -= params.move_energy_cost * params.delta_time;
    }

    // Deposit pheromone (and optionally scrub rival trails on this pixel)
    let coord = vec2<i32>(i32(agent.position.x), i32(agent.position.y));
    let old_trail = textureLoad(trail_read, coord, 0);

    let own_mask = vec4<f32>(
        select(0.0, 1.0, agent.species_index == 0u),
        select(0.0, 1.0, agent.species_index == 1u),
        select(0.0, 1.0, agent.species_index == 2u),
        select(0.0, 1.0, agent.species_index == 3u),
    );
    let enemy_mask = vec4<f32>(1.0) - own_mask;

    let deposit_amount = params.trail_weight * params.delta_time;
    let trail_delta = own_mask * deposit_amount
        - enemy_mask * (deposit_amount * params.trail_overwrite);

    let new_trail = clamp(old_trail + trail_delta, vec4<f32>(0.0), vec4<f32>(1.0));
    textureStore(trail_write, coord, new_trail);

    // Energy cost, toxicity, feeding, death, and reproduction (competing mode)
    if (params.competing_mode != 0u) {
        agent.energy -= params.deposit_energy_cost * params.delta_time;

        // Territorial toxicity: standing in rival pheromone drains energy
        let enemy_trail = dot(old_trail, enemy_mask);
        agent.energy -= enemy_trail * params.trail_toxicity * params.delta_time;

        // Eat food at current position
        let food_idx = u32(agent.position.y) * params.width + u32(agent.position.x);
        let current_food = food_buffer[food_idx];
        let eat_amount = min(current_food, params.food_eat_rate * params.delta_time);
        food_buffer[food_idx] = current_food - eat_amount;
        agent.energy += eat_amount * params.energy_per_food;

        // Death check (optionally drop corpse food to fuel the victor)
        if (agent.energy <= 0.0) {
            agent.energy = 0.0;
            if (params.corpse_food > 0.0) {
                food_buffer[food_idx] = min(food_buffer[food_idx] + params.corpse_food, 1.0);
            }
        }

        // Reproduction
        if (agent.energy > params.reproduction_threshold) {
            let candidate_idx = (idx + 7919u) % params.num_agents;
            var candidate = agents[candidate_idx];
            if (candidate.energy <= 0.0) {
                candidate.position = agent.position;
                candidate.angle = agent.angle + PI;
                candidate.species_index = agent.species_index;
                candidate.energy = agent.energy * 0.5;
                agent.energy = agent.energy * 0.5;
                agents[candidate_idx] = candidate;
            }
        }
    }

    agents[idx] = agent;
}
