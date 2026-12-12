//! GPU-accelerated Hydraulic *Physarum polycephalum* solver (Tero et al. 2010 + shuttle streaming).
//!
//! Solves Kirchhoff's current law on an 8-neighbor 2D lattice masked by Lake Michigan,
//! adapts tube conductivities via `dD/dt = |Q|^gamma / (1 + |Q|^gamma) - alpha * D`,
//! conserves protoplasm volume on the GPU, and drives bidirectional shuttle streaming.

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use crate::chicago::{self, ChicagoScale, MapProjection};
use crate::simulation::hash_u32;
use crate::ui::UiState;

/// Maximum grid dimension along the longer axis (keeps 4-color SOR < 1 ms on GPU).
const MAX_GRID_DIM: u32 = 240;
/// Number of 4-color SOR iterations per hydraulic simulation step.
const SOR_ITERATIONS: u32 = 28;
/// Sentinel value in `source_sink` pinning a reference node to `p = 0.0` (Kirchhoff ground).
const PIN_SENTINEL: f32 = 1e20;
/// Number of non-reference stations pumped concurrently each step (rotates across all stations).
const ACTIVE_BATCH_SIZE: usize = 8;

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct HydraulicParams {
    width: u32,
    height: u32,
    conserve_mass: u32,
    _pad0: u32,
    omega: f32,
    gamma: f32,
    decay: f32,
    dt: f32,
    flux_gain: f32,
    pulse_phase: f32,
    wave_sign: f32,
    target_mass: f32,
    food_viz_weight: f32,
    _pad1: f32,
    _pad2: f32,
    _pad3: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct ColorPass {
    color: u32,
    _pad: [u32; 3],
}

pub struct HydraulicSim {
    pub grid_w: u32,
    pub grid_h: u32,
    scale: ChicagoScale,
    station_cells: Vec<(usize, f32)>,
    source_sink_cpu: Vec<f32>,
    target_mass: f32,
    pulse_phase: f32,
    step_count: u32,

    params_buffer: wgpu::Buffer,
    land_buffer: wgpu::Buffer,
    glow_buffer: wgpu::Buffer,
    source_sink_buffer: wgpu::Buffer,
    pressure_buffer: wgpu::Buffer,
    cond_buffer: wgpu::Buffer,
    flux_buffer: wgpu::Buffer,
    mass_accum_buffer: wgpu::Buffer,
    volume_scale_buffer: wgpu::Buffer,

    pressure_pipeline: wgpu::ComputePipeline,
    cond_pipeline: wgpu::ComputePipeline,
    volume_pipeline: wgpu::ComputePipeline,
    colour_pipeline: wgpu::ComputePipeline,
    blit_pipeline: wgpu::RenderPipeline,

    shared_bg: wgpu::BindGroup,
    color_bgs: [wgpu::BindGroup; 4],
    colour_out_bg: wgpu::BindGroup,
    blit_bg: wgpu::BindGroup,
}

impl HydraulicSim {
    #[allow(clippy::too_many_lines)]
    pub fn new(
        device: &wgpu::Device,
        surface_format: wgpu::TextureFormat,
        window_width: u32,
        window_height: u32,
        scale: ChicagoScale,
    ) -> Self {
        let (grid_w, grid_h) = compute_grid_dims(window_width, window_height);
        let n = (grid_w * grid_h) as usize;
        let map = build_initial_state(grid_w, grid_h, scale);

        let initial_params = HydraulicParams {
            width: grid_w,
            height: grid_h,
            conserve_mass: 1,
            _pad0: 0,
            omega: 1.65,
            gamma: 1.45,
            decay: 0.35,
            dt: 0.016,
            flux_gain: 3.5,
            pulse_phase: 0.0,
            wave_sign: 1.0,
            target_mass: map.target_mass,
            food_viz_weight: 0.55,
            _pad1: 0.0,
            _pad2: 0.0,
            _pad3: 0.0,
        };

        let params_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("hydraulic_params"),
            contents: bytemuck::bytes_of(&initial_params),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let land_buffer = create_storage_buf(device, "hydraulic_land", &map.land_mask);
        let glow_buffer = create_storage_buf(device, "hydraulic_glow", &map.station_glow);
        let source_sink_cpu = vec![0.0_f32; n];
        let source_sink_buffer =
            create_storage_buf(device, "hydraulic_source_sink", &source_sink_cpu);
        let pressure_buffer = create_storage_buf(device, "hydraulic_pressure", &vec![0.0_f32; n]);
        let cond_buffer = create_storage_buf(device, "hydraulic_cond", &map.initial_cond);
        let flux_buffer = create_storage_buf(device, "hydraulic_flux", &vec![0.0_f32; n]);
        let mass_accum_buffer = create_storage_buf(device, "hydraulic_mass_accum", &[0_u32]);
        let volume_scale_buffer = create_storage_buf(device, "hydraulic_vol_scale", &[1.0_f32]);

        // Output colour texture (linearly filtered when blitted to full window)
        let colour_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("hydraulic_colour_tex"),
            size: wgpu::Extent3d {
                width: grid_w,
                height: grid_h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
            view_formats: &[],
        });
        let colour_view = colour_texture.create_view(&wgpu::TextureViewDescriptor::default());

        // --- Bind group layouts ---
        let shared_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("hydraulic_shared_bgl"),
            entries: &[
                uniform_entry(0),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, false),
                storage_entry(5, false),
                storage_entry(6, false),
                storage_entry(7, false),
                storage_entry(8, false),
            ],
        });
        let color_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("hydraulic_color_bgl"),
            entries: &[uniform_entry(0)],
        });
        let colour_out_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("hydraulic_colour_out_bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::StorageTexture {
                    access: wgpu::StorageTextureAccess::WriteOnly,
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    view_dimension: wgpu::TextureViewDimension::D2,
                },
                count: None,
            }],
        });
        let blit_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("hydraulic_blit_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        // --- Compute pipelines ---
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("hydraulic_shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/hydraulic.wgsl").into()),
        });

        let pressure_pipeline = create_pipeline(
            device,
            "hydraulic_pressure",
            &shader,
            "solve_pressure",
            &[&shared_bgl, &color_bgl],
        );
        let cond_pipeline = create_pipeline(
            device,
            "hydraulic_cond",
            &shader,
            "update_conductivity",
            &[&shared_bgl],
        );
        let volume_pipeline = create_pipeline(
            device,
            "hydraulic_volume",
            &shader,
            "update_volume_scale",
            &[&shared_bgl],
        );
        let colour_pipeline = create_pipeline(
            device,
            "hydraulic_colour",
            &shader,
            "render_colour",
            &[&shared_bgl, &colour_out_bgl],
        );

        // --- Blit render pipeline (reuses shaders/blit.wgsl) ---
        let blit_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("hydraulic_blit_shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/blit.wgsl").into()),
        });
        let blit_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("hydraulic_blit_layout"),
            bind_group_layouts: &[&blit_bgl],
            push_constant_ranges: &[],
        });
        let blit_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("hydraulic_blit_pipeline"),
            layout: Some(&blit_layout),
            vertex: wgpu::VertexState {
                module: &blit_shader,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &blit_shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: surface_format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            multiview: None,
            cache: None,
        });

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("hydraulic_sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        // --- Bind groups ---
        let shared_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("hydraulic_shared_bg"),
            layout: &shared_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: land_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: glow_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: source_sink_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: pressure_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: cond_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: flux_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: mass_accum_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: volume_scale_buffer.as_entire_binding(),
                },
            ],
        });

        let pass_color_bgs = std::array::from_fn(|c| {
            #[allow(clippy::cast_possible_truncation)]
            let cp = ColorPass {
                color: c as u32,
                _pad: [0; 3],
            };
            let buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(&format!("hydraulic_color_{c}")),
                contents: bytemuck::bytes_of(&cp),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(&format!("hydraulic_color_bg_{c}")),
                layout: &color_bgl,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: buf.as_entire_binding(),
                }],
            })
        });

        let colour_out_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("hydraulic_colour_out_bg"),
            layout: &colour_out_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&colour_view),
            }],
        });

        let blit_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("hydraulic_blit_bg"),
            layout: &blit_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&colour_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&sampler),
                },
            ],
        });

        Self {
            grid_w,
            grid_h,
            scale,
            station_cells: map.station_cells,
            source_sink_cpu,
            target_mass: map.target_mass,
            pulse_phase: 0.0,
            step_count: 0,
            params_buffer,
            land_buffer,
            glow_buffer,
            source_sink_buffer,
            pressure_buffer,
            cond_buffer,
            flux_buffer,
            mass_accum_buffer,
            volume_scale_buffer,
            pressure_pipeline,
            cond_pipeline,
            volume_pipeline,
            colour_pipeline,
            blit_pipeline,
            shared_bg,
            color_bgs: pass_color_bgs,
            colour_out_bg,
            blit_bg,
        }
    }

    /// Reset conductivities, pressures, and Chicago map data for the given `scale`.
    pub fn reset(&mut self, queue: &wgpu::Queue, scale: ChicagoScale) {
        self.scale = scale;
        self.pulse_phase = 0.0;
        self.step_count = 0;

        let map = build_initial_state(self.grid_w, self.grid_h, scale);
        self.station_cells = map.station_cells;
        self.target_mass = map.target_mass;

        let n = (self.grid_w * self.grid_h) as usize;
        queue.write_buffer(&self.land_buffer, 0, bytemuck::cast_slice(&map.land_mask));
        queue.write_buffer(
            &self.glow_buffer,
            0,
            bytemuck::cast_slice(&map.station_glow),
        );
        queue.write_buffer(
            &self.cond_buffer,
            0,
            bytemuck::cast_slice(&map.initial_cond),
        );
        queue.write_buffer(
            &self.pressure_buffer,
            0,
            bytemuck::cast_slice(&vec![0.0_f32; n]),
        );
        queue.write_buffer(
            &self.flux_buffer,
            0,
            bytemuck::cast_slice(&vec![0.0_f32; n]),
        );
        queue.write_buffer(&self.mass_accum_buffer, 0, bytemuck::bytes_of(&0_u32));
        queue.write_buffer(&self.volume_scale_buffer, 0, bytemuck::bytes_of(&1.0_f32));
    }

    /// Update uniforms + shuttle-streaming source/sink currents, then encode one hydraulic step.
    pub fn step(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        queue: &wgpu::Queue,
        ui: &UiState,
        dt: f32,
    ) {
        if self.scale != ui.chicago_scale {
            self.reset(queue, ui.chicago_scale);
        }

        // Advance bidirectional shuttle-streaming oscillation
        self.pulse_phase += dt * ui.hydraulic_pulse_hz * std::f32::consts::TAU;
        if self.pulse_phase > std::f32::consts::TAU * 1000.0 {
            self.pulse_phase -= std::f32::consts::TAU * 1000.0;
        }
        let wave_sign = self.pulse_phase.cos();
        self.step_count = self.step_count.wrapping_add(1);

        fill_source_sink(
            &mut self.source_sink_cpu,
            &self.station_cells,
            self.step_count,
            wave_sign,
        );
        queue.write_buffer(
            &self.source_sink_buffer,
            0,
            bytemuck::cast_slice(&self.source_sink_cpu),
        );

        let params = HydraulicParams {
            width: self.grid_w,
            height: self.grid_h,
            conserve_mass: u32::from(ui.hydraulic_conserve_mass),
            _pad0: 0,
            omega: 1.65,
            gamma: ui.hydraulic_gamma,
            decay: ui.hydraulic_decay,
            dt: (dt * 1.4).min(0.08),
            flux_gain: ui.hydraulic_flux_gain,
            pulse_phase: self.pulse_phase,
            wave_sign: if wave_sign >= 0.0 { 1.0 } else { -1.0 },
            target_mass: self.target_mass,
            food_viz_weight: if ui.show_food {
                ui.food_viz_weight
            } else {
                0.0
            },
            _pad1: 0.0,
            _pad2: 0.0,
            _pad3: 0.0,
        };
        queue.write_buffer(&self.params_buffer, 0, bytemuck::bytes_of(&params));

        let wg_x = self.grid_w.div_ceil(8);
        let wg_y = self.grid_h.div_ceil(8);

        // 1. Kirchhoff pressure solve: 4-color SOR iterations
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("hydraulic_pressure_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pressure_pipeline);
            pass.set_bind_group(0, &self.shared_bg, &[]);
            for _ in 0..SOR_ITERATIONS {
                for color_bg in &self.color_bgs {
                    pass.set_bind_group(1, color_bg, &[]);
                    pass.dispatch_workgroups(wg_x, wg_y, 1);
                }
            }
        }

        // 2. Conductivity adaptation (Tero ODE) + volume conservation update
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("hydraulic_cond_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.cond_pipeline);
            pass.set_bind_group(0, &self.shared_bg, &[]);
            pass.dispatch_workgroups(wg_x, wg_y, 1);

            pass.set_pipeline(&self.volume_pipeline);
            pass.set_bind_group(0, &self.shared_bg, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
    }

    /// Render the hydraulic vein network & pulsing flow to the swapchain viewport.
    pub fn render(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        target_view: &wgpu::TextureView,
        viewport: Option<(f32, f32, f32, f32)>,
    ) {
        let wg_x = self.grid_w.div_ceil(8);
        let wg_y = self.grid_h.div_ceil(8);

        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("hydraulic_colour_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.colour_pipeline);
            pass.set_bind_group(0, &self.shared_bg, &[]);
            pass.set_bind_group(1, &self.colour_out_bg, &[]);
            pass.dispatch_workgroups(wg_x, wg_y, 1);
        }

        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("hydraulic_blit_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            pass.set_pipeline(&self.blit_pipeline);
            pass.set_bind_group(0, &self.blit_bg, &[]);
            if let Some((x, y, w, h)) = viewport {
                pass.set_viewport(x, y, w, h, 0.0, 1.0);
            }
            pass.draw(0..3, 0..1);
        }
    }
}

struct InitialMapState {
    land_mask: Vec<f32>,
    station_glow: Vec<f32>,
    initial_cond: Vec<[f32; 4]>,
    station_cells: Vec<(usize, f32)>,
    target_mass: f32,
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
fn compute_grid_dims(window_width: u32, window_height: u32) -> (u32, u32) {
    let w = window_width.max(1) as f32;
    let h = window_height.max(1) as f32;
    if w >= h {
        let gw = MAX_GRID_DIM;
        let gh = ((MAX_GRID_DIM as f32) * (h / w))
            .round()
            .clamp(32.0, MAX_GRID_DIM as f32) as u32;
        (gw, gh)
    } else {
        let gh = MAX_GRID_DIM;
        let gw = ((MAX_GRID_DIM as f32) * (w / h))
            .round()
            .clamp(32.0, MAX_GRID_DIM as f32) as u32;
        (gw, gh)
    }
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
fn build_initial_state(grid_w: u32, grid_h: u32, scale: ChicagoScale) -> InitialMapState {
    let n = (grid_w * grid_h) as usize;
    let proj = MapProjection::new(grid_w, grid_h, scale);

    // 1. Land mask (0.0 in Lake Michigan, 1.0 on land)
    let mut land_mask = vec![1.0_f32; n];
    for y in 0..grid_h {
        let py = y as f32 + 0.5;
        let row = (y * grid_w) as usize;
        for x in 0..grid_w {
            let px = x as f32 + 0.5;
            let (lat, lon) = proj.unproject(px, py);
            if chicago::is_lake_michigan(lat, lon) {
                land_mask[row + x as usize] = 0.0;
            }
        }
    }

    // 2. Active station cells (index 0 is always The Loop) + soft visual station glow
    let mut station_cells = Vec::new();
    let mut station_glow = vec![0.0_f32; n];
    let glow_radius = 4.5_f32;
    let inv_2sigma2 = 1.0 / (2.0 * (glow_radius * 0.5) * (glow_radius * 0.5));

    for station in chicago::active_stations(scale) {
        let (sx, sy) = proj.project(station.lat, station.lon);
        let gx = sx.floor().clamp(0.0, (grid_w - 1) as f32) as u32;
        let gy = sy.floor().clamp(0.0, (grid_h - 1) as f32) as u32;
        let idx = (gy * grid_w + gx) as usize;
        if land_mask[idx] > 0.5 {
            station_cells.push((idx, station.weight));
        }

        let r = glow_radius.ceil() as i32;
        for dy in -r..=r {
            for dx in -r..=r {
                let nx = gx.cast_signed() + dx;
                let ny = gy.cast_signed() + dy;
                if nx >= 0 && nx < grid_w.cast_signed() && ny >= 0 && ny < grid_h.cast_signed() {
                    let gidx = (ny.cast_unsigned() * grid_w + nx.cast_unsigned()) as usize;
                    if land_mask[gidx] > 0.5 {
                        let d2 = (dx * dx + dy * dy) as f32;
                        let val = station.weight * (-(d2 * inv_2sigma2)).exp();
                        station_glow[gidx] = station_glow[gidx].max(val);
                    }
                }
            }
        }
    }

    // 3. Initial uniform foraging sheet conductivity on land-to-land edges + subtle noise
    let mut initial_cond = vec![[0.0_f32; 4]; n];
    let mut initial_mass = 0.0_f32;
    let sqrt2 = std::f32::consts::SQRT_2;

    for y in 0..grid_h {
        for x in 0..grid_w {
            let idx = (y * grid_w + x) as usize;
            if land_mask[idx] < 0.5 {
                continue;
            }
            let edge_init = |salt: u32| -> f32 {
                let h = hash_u32((idx as u32).wrapping_mul(31).wrapping_add(salt));
                0.45 + 0.15 * (h as f32 / u32::MAX as f32)
            };
            let mut c = [0.0_f32; 4];
            if x + 1 < grid_w && land_mask[(y * grid_w + x + 1) as usize] > 0.5 {
                c[0] = edge_init(1);
            }
            if y + 1 < grid_h && land_mask[((y + 1) * grid_w + x) as usize] > 0.5 {
                c[1] = edge_init(2);
            }
            if x + 1 < grid_w
                && y + 1 < grid_h
                && land_mask[((y + 1) * grid_w + x + 1) as usize] > 0.5
            {
                c[2] = edge_init(3);
            }
            if x > 0 && y + 1 < grid_h && land_mask[((y + 1) * grid_w + x - 1) as usize] > 0.5 {
                c[3] = edge_init(4);
            }
            initial_cond[idx] = c;
            initial_mass += c[0] + c[1] + (c[2] + c[3]) * sqrt2;
        }
    }

    // Conserve ~22% of initial sheet volume so unused branches must shrink to feed major rail trunks
    let target_mass = (initial_mass * 0.22).max(1.0);

    InitialMapState {
        land_mask,
        station_glow,
        initial_cond,
        station_cells,
        target_mass,
    }
}

/// Populates `source_sink` for one step of bidirectional shuttle streaming.
///
/// Pins one reference station to `p = 0.0` (Kirchhoff ground: 75% The Loop, 25% a rotating
/// suburban/L station so cross-town links also reinforce) and injects signed current at a
/// rotating batch of other stations. By Kirchhoff's law, the pinned hub absorbs the exact
/// negative sum of all injected currents (exact mass conservation).
fn fill_source_sink(
    source_sink: &mut [f32],
    station_cells: &[(usize, f32)],
    step_count: u32,
    wave_sign: f32,
) {
    source_sink.fill(0.0);
    if station_cells.len() < 2 {
        return;
    }

    // Smooth shuttle-streaming polarity: surges outward (+1), gently pauses, surges back (-1)
    let flow_dir = (wave_sign * 3.0).tanh();
    // Keep a small floor during zero-crossing so conductivity doesn't stutter
    let signed_amp = if flow_dir.abs() < 0.25 {
        if flow_dir >= 0.0 { 0.25 } else { -0.25 }
    } else {
        flow_dir
    };

    // 3 out of 4 steps pin The Loop (index 0); 1 out of 4 pins a rotating outer station
    let ref_station_i = if step_count.is_multiple_of(4) {
        (hash_u32(step_count.wrapping_mul(7919)) as usize) % station_cells.len()
    } else {
        0
    };
    let (ref_cell, _) = station_cells[ref_station_i];
    source_sink[ref_cell] = PIN_SENTINEL;

    // Pump a rotating batch of stations so all CTA L & Metra hubs stay energized
    let batch = ACTIVE_BATCH_SIZE.min(station_cells.len() - 1);
    let stride = (step_count as usize).wrapping_mul(5);
    for k in 0..batch {
        let si = (stride + k * 3 + 1) % station_cells.len();
        if si == ref_station_i {
            continue;
        }
        let (cell, weight) = station_cells[si];
        source_sink[cell] = signed_amp * weight * 2.2;
    }
}

fn create_storage_buf<T: Pod>(device: &wgpu::Device, label: &str, data: &[T]) -> wgpu::Buffer {
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: bytemuck::cast_slice(data),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
    })
}

fn uniform_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn create_pipeline(
    device: &wgpu::Device,
    label: &str,
    shader: &wgpu::ShaderModule,
    entry_point: &str,
    layouts: &[&wgpu::BindGroupLayout],
) -> wgpu::ComputePipeline {
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(&format!("{label}_layout")),
        bind_group_layouts: layouts,
        push_constant_ranges: &[],
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(&layout),
        module: shader,
        entry_point: Some(entry_point),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uniform_structs_are_16_byte_aligned() {
        assert_eq!(std::mem::size_of::<HydraulicParams>() % 16, 0);
        assert_eq!(std::mem::size_of::<ColorPass>() % 16, 0);
    }

    #[test]
    fn grid_dims_preserve_aspect_and_cap_size() {
        let (w, h) = compute_grid_dims(1280, 720);
        assert_eq!(w, MAX_GRID_DIM);
        assert_eq!(h, 135);

        let (w2, h2) = compute_grid_dims(600, 1200);
        assert_eq!(h2, MAX_GRID_DIM);
        assert_eq!(w2, 120);
    }

    #[test]
    fn initial_state_masks_lake_michigan_edges_to_zero() {
        let map = build_initial_state(160, 100, ChicagoScale::Chicagoland);
        let water_cells = map.land_mask.iter().filter(|&&v| v < 0.5).count();
        assert!(water_cells > 50);
        for (i, &land) in map.land_mask.iter().enumerate() {
            if land < 0.5 {
                assert_eq!(map.initial_cond[i], [0.0; 4]);
            }
        }
        assert!(map.station_cells.len() >= 20);
        assert!(map.target_mass > 10.0);
    }

    #[test]
    fn source_sink_pins_one_hub_and_reverses_with_shuttle_wave() {
        let stations = vec![(10, 1.0), (20, 0.8), (30, 0.7), (40, 0.6)];
        let mut out_pos = vec![0.0; 64];
        let mut out_neg = vec![0.0; 64];

        fill_source_sink(&mut out_pos, &stations, 1, 1.0);
        fill_source_sink(&mut out_neg, &stations, 1, -1.0);

        // Exactly one pinned reference hub (The Loop at index 10)
        assert!(out_pos[10] > 1e15);
        assert!(out_neg[10] > 1e15);
        assert_eq!(out_pos.iter().filter(|&&v| v > 1e15).count(), 1);

        // Active station currents reverse sign between outward and inward shuttle half-cycles
        let sum_pos: f32 = out_pos.iter().filter(|&&v| v < 1e15).sum();
        let sum_neg: f32 = out_neg.iter().filter(|&&v| v < 1e15).sum();
        assert!(
            sum_pos > 0.5,
            "expected positive outward current, got {sum_pos}"
        );
        assert!(
            (sum_pos + sum_neg).abs() < 1e-4,
            "inward current should mirror outward: {sum_pos} vs {sum_neg}"
        );
    }

    #[test]
    #[ignore = "Requires compatible local GPU/driver stack"]
    fn gpu_smoke_hydraulic_steps_and_renders() {
        let instance = wgpu::Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        }))
        .expect("No GPU adapter available");
        let (device, queue) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default()))
                .expect("Failed to create GPU device");

        let mut ui = UiState::default();
        ui.apply_chicago_defaults();

        let mut hyd = HydraulicSim::new(
            &device,
            wgpu::TextureFormat::Bgra8UnormSrgb,
            320,
            180,
            ChicagoScale::Chicagoland,
        );

        let target = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("test_target"),
            size: wgpu::Extent3d {
                width: 320,
                height: 180,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Bgra8UnormSrgb,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let target_view = target.create_view(&wgpu::TextureViewDescriptor::default());

        for _ in 0..5 {
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("hydraulic_smoke_encoder"),
            });
            hyd.step(&mut encoder, &queue, &ui, 1.0 / 60.0);
            hyd.render(&mut encoder, &target_view, None);
            queue.submit(std::iter::once(encoder.finish()));
        }
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
    }
}
