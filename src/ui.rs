use std::collections::VecDeque;

use egui::Context;

use crate::config_io;

/// Categorical palettes — distinct colors, best for telling species apart.
const PALETTES_CATEGORICAL: &[(&str, [[f32; 3]; 4])] = &[
    (
        "Tableau 10",
        [
            [0.306, 0.475, 0.655], // #4e79a7 steel blue
            [0.949, 0.557, 0.169], // #f28e2b tangerine
            [0.882, 0.341, 0.349], // #e15759 brick red
            [0.463, 0.718, 0.698], // #76b7b2 teal
        ],
    ),
    (
        "Okabe-Ito",
        [
            [0.902, 0.624, 0.000], // #e69f00 orange
            [0.337, 0.706, 0.914], // #56b4e9 sky blue
            [0.000, 0.620, 0.451], // #009e73 bluish green
            [0.800, 0.475, 0.655], // #cc79a7 reddish purple
        ],
    ),
    (
        "Dark 2",
        [
            [0.106, 0.620, 0.467], // #1b9e77 teal
            [0.851, 0.373, 0.008], // #d95f02 orange
            [0.459, 0.439, 0.702], // #7570b3 lilac
            [0.906, 0.161, 0.541], // #e7298a magenta pink
        ],
    ),
    (
        "Tropical",
        [
            [0.937, 0.278, 0.435], // #ef476f crimson
            [1.000, 0.820, 0.400], // #ffd166 yellow
            [0.024, 0.839, 0.627], // #06d6a0 emerald
            [0.067, 0.541, 0.698], // #118ab2 blue
        ],
    ),
    (
        "Nord",
        [
            [0.369, 0.506, 0.675], // #5e81ac steel blue
            [0.533, 0.753, 0.816], // #88c0d0 frost
            [0.639, 0.745, 0.549], // #a3be8c sage
            [0.922, 0.796, 0.545], // #ebcb8b golden
        ],
    ),
    (
        "Retro",
        [
            [0.102, 0.325, 0.361], // #1a535c dark teal
            [0.306, 0.804, 0.769], // #4ecdc4 turquoise
            [1.000, 0.420, 0.420], // #ff6b6b coral
            [1.000, 0.902, 0.427], // #ffe66d yellow
        ],
    ),
    (
        "Cotton Candy",
        [
            [0.945, 0.357, 0.710], // #f15bb5 hot pink
            [0.996, 0.894, 0.251], // #fee440 yellow
            [0.000, 0.733, 0.976], // #00bbf9 sky blue
            [0.000, 0.961, 0.831], // #00f5d4 mint
        ],
    ),
];

/// Sequential palettes — colors sampled from perceptually-uniform gradients.
const PALETTES_SEQUENTIAL: &[(&str, [[f32; 3]; 4])] = &[
    (
        "Fire",
        [
            [0.600, 0.000, 0.000], // deep red
            [1.000, 0.100, 0.000], // bright red
            [1.000, 0.500, 0.000], // orange
            [1.000, 1.000, 0.000], // yellow
        ],
    ),
    (
        "Flamingo",
        [
            [1.000, 0.800, 0.824], // #ffccd2 blush
            [1.000, 0.522, 0.631], // #ff85a1 pink
            [1.000, 0.302, 0.427], // #ff4d6d coral red
            [0.788, 0.094, 0.290], // #c9184a deep red
        ],
    ),
    (
        "Ocean",
        [
            [0.012, 0.016, 0.369], // #03045e deep navy
            [0.000, 0.467, 0.714], // #0077b6 ocean blue
            [0.000, 0.706, 0.847], // #00b4d8 sky blue
            [0.565, 0.878, 0.937], // #90e0ef light cyan
        ],
    ),
    (
        "Forest",
        [
            [0.106, 0.263, 0.196], // #1b4332 deep forest
            [0.251, 0.569, 0.424], // #40916c forest green
            [0.455, 0.776, 0.616], // #74c69d sage
            [0.847, 0.953, 0.863], // #d8f3dc mint white
        ],
    ),
    (
        "Desert",
        [
            [0.149, 0.275, 0.325],  // #264653 dark teal
            [0.165, 0.616, 0.561],  // #2a9d8f teal
            [0.914, 0.769, 0.416],  // #e9c46a sandy yellow
            [0.906, 0.435, 0.3176], // #e76f51 burnt orange
        ],
    ),
    (
        "Sunset",
        [
            [0.141, 0.000, 0.275], // #240046 deep violet
            [0.482, 0.184, 0.745], // #7b2fbe purple
            [1.000, 0.420, 0.000], // #ff6b00 orange
            [1.000, 0.839, 0.039], // #ffd60a golden yellow
        ],
    ),
    (
        "Boreal",
        [
            [0.455, 0.000, 0.722], // #7400b8 violet
            [0.325, 0.565, 0.851], // #5390d9 cornflower blue
            [0.298, 0.788, 0.941], // #4cc9f0 sky blue
            [0.024, 0.839, 0.627], // #06d6a0 emerald green
        ],
    ),
];

/// Sim seconds between population graph samples.
const POPULATION_SAMPLE_INTERVAL: f32 = 0.25;
/// Samples kept for the population graph (5 minutes).
const POPULATION_HISTORY_LEN: usize = 1200;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SpawnMode {
    CentreCircle,
    RandomFill,
    InwardCircle,
    /// Each species starts in its own disc, spaced around the centre.
    Territories,
}

pub struct SpeciesUi {
    pub move_speed: f32,
    pub turn_speed: f32,
    pub sensor_angle_deg: f32,
    pub sensor_offset: f32,
    pub sensor_size: i32,
    pub enemy_weight: f32,
    pub colour: [f32; 3],
}

#[allow(clippy::struct_excessive_bools)]
pub struct UiState {
    pub num_species: u32,
    pub species: [SpeciesUi; 4],
    pub trail_weight: f32,
    pub decay_rate: f32,
    pub diffuse_rate: f32,
    pub steps_per_frame: u32,
    pub spawn_mode: SpawnMode,
    pub reset_requested: bool,
    pub num_agents: u32,
    pub paused: bool,
    pub fps: f32,
    pub panel_open: bool,
    pub panel_width_points: f32,
    pub save_dialog_open: bool,
    pub save_title: String,
    pub save_notes: String,
    pub save_status: Option<String>,
    pub load_dialog_open: bool,
    pub available_configs: Vec<config_io::ConfigEntry>,
    pub selected_config_index: Option<usize>,
    pub load_status: Option<String>,
    // Food / population density
    pub food_weight: f32,
    pub food_num_clumps: u32,
    pub food_clump_radius: f32,
    pub food_viz_weight: f32,
    pub show_food: bool,
    pub food_regen_requested: bool,
    pub food_seed: u32,
    // Competing mode
    pub competing_mode: bool,
    pub initial_energy: f32,
    pub move_energy_cost: f32,
    pub deposit_energy_cost: f32,
    pub energy_per_food: f32,
    pub food_eat_rate: f32,
    pub food_regen_rate: f32,
    pub food_clump_lifetime: f32,
    pub reproduction_threshold: f32,
    pub trail_toxicity: f32,
    pub trail_overwrite: f32,
    pub corpse_food: f32,
    pub population_counts: [u32; 4],
    /// Past `population_counts`, oldest first, for the population graph.
    pub population_history: VecDeque<[u32; 4]>,
    pub population_sample_timer: f32,
}

impl Default for UiState {
    fn default() -> Self {
        Self {
            num_species: 1,
            species: [
                SpeciesUi {
                    move_speed: 100.0,
                    turn_speed: 2.0,
                    sensor_angle_deg: 30.0,
                    sensor_offset: 35.0,
                    sensor_size: 1,
                    enemy_weight: -1.0,
                    colour: [1.0, 1.0, 1.0],
                },
                SpeciesUi {
                    move_speed: 100.0,
                    turn_speed: 2.0,
                    sensor_angle_deg: 30.0,
                    sensor_offset: 35.0,
                    sensor_size: 1,
                    enemy_weight: -1.0,
                    colour: [0.306, 0.475, 0.655],
                },
                SpeciesUi {
                    move_speed: 100.0,
                    turn_speed: 2.0,
                    sensor_angle_deg: 30.0,
                    sensor_offset: 35.0,
                    sensor_size: 1,
                    enemy_weight: -1.0,
                    colour: [0.949, 0.557, 0.169],
                },
                SpeciesUi {
                    move_speed: 100.0,
                    turn_speed: 2.0,
                    sensor_angle_deg: 30.0,
                    sensor_offset: 35.0,
                    sensor_size: 1,
                    enemy_weight: -1.0,
                    colour: [0.882, 0.341, 0.349],
                },
            ],
            trail_weight: 5.0,
            decay_rate: 0.3,
            diffuse_rate: 3.0,
            steps_per_frame: 1,
            spawn_mode: SpawnMode::CentreCircle,
            reset_requested: false,
            num_agents: 250_000,
            paused: false,
            fps: 0.0,
            panel_open: true,
            panel_width_points: 0.0,
            save_dialog_open: false,
            save_title: String::new(),
            save_notes: String::new(),
            save_status: None,
            load_dialog_open: false,
            available_configs: Vec::new(),
            selected_config_index: None,
            load_status: None,
            food_weight: 0.0,
            food_num_clumps: 5,
            food_clump_radius: 30.0,
            food_viz_weight: 0.3,
            show_food: true,
            food_regen_requested: false,
            food_seed: 42,
            competing_mode: false,
            initial_energy: 1.0,
            move_energy_cost: 0.03,
            deposit_energy_cost: 0.02,
            energy_per_food: 2.0,
            food_eat_rate: 0.5,
            food_regen_rate: 0.35,
            food_clump_lifetime: 30.0,
            reproduction_threshold: 2.0,
            trail_toxicity: 0.4,
            trail_overwrite: 0.5,
            corpse_food: 0.1,
            population_counts: [0; 4],
            population_history: VecDeque::new(),
            population_sample_timer: 0.0,
        }
    }
}

impl UiState {
    /// Adds `population_counts` to the graph history once per sample interval of sim time.
    pub fn record_population(&mut self, dt: f32) {
        self.population_sample_timer += dt;
        if self.population_sample_timer < POPULATION_SAMPLE_INTERVAL {
            return;
        }
        self.population_sample_timer = 0.0;
        if self.population_history.len() == POPULATION_HISTORY_LEN {
            self.population_history.pop_front();
        }
        self.population_history.push_back(self.population_counts);
    }

    /// Sets what competing mode needs for species to actually compete. Values that
    /// already work are kept.
    pub(crate) fn apply_competing_defaults(&mut self) {
        self.num_species = self.num_species.max(2);
        if self.food_weight <= 0.0 {
            self.food_weight = 0.5;
        }
        self.spawn_mode = SpawnMode::Territories;
    }
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn to_color32(colour: [f32; 3]) -> egui::Color32 {
    egui::Color32::from_rgb(
        (colour[0] * 255.0) as u8,
        (colour[1] * 255.0) as u8,
        (colour[2] * 255.0) as u8,
    )
}

/// Line graph of each species' population over the recorded history.
#[allow(clippy::cast_precision_loss)]
fn population_plot(ui: &mut egui::Ui, state: &UiState) {
    let len = state.population_history.len();
    egui_plot::Plot::new("population_plot")
        .height(120.0)
        .allow_drag(false)
        .allow_zoom(false)
        .allow_scroll(false)
        .include_y(0.0)
        .x_axis_label("seconds ago")
        .show(ui, |plot_ui| {
            for s in 0..state.num_species as usize {
                let points: egui_plot::PlotPoints = state
                    .population_history
                    .iter()
                    .enumerate()
                    .map(|(i, counts)| {
                        let seconds =
                            (i as f64 - len as f64) * f64::from(POPULATION_SAMPLE_INTERVAL);
                        [seconds, f64::from(counts[s])]
                    })
                    .collect();
                plot_ui.line(
                    egui_plot::Line::new(format!("Species {}", s + 1), points)
                        .color(to_color32(state.species[s].colour)),
                );
            }
        });
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn palette_row(
    ui: &mut egui::Ui,
    name: &str,
    colors: &[[f32; 3]; 4],
    species: &mut [SpeciesUi; 4],
) {
    ui.horizontal(|ui| {
        let mut apply = ui.small_button(name).clicked();
        for &color in colors {
            let (rect, response) =
                ui.allocate_exact_size(egui::vec2(14.0, 14.0), egui::Sense::click());
            if ui.is_rect_visible(rect) {
                ui.painter().rect_filled(
                    rect,
                    2.0,
                    egui::Color32::from_rgb(
                        (color[0] * 255.0) as u8,
                        (color[1] * 255.0) as u8,
                        (color[2] * 255.0) as u8,
                    ),
                );
            }
            apply |= response.clicked();
        }
        if apply {
            for (i, &color) in colors.iter().enumerate() {
                species[i].colour = color;
            }
        }
    });
}

#[allow(clippy::too_many_lines)]
pub fn draw_ui(ctx: &Context, state: &mut UiState) {
    // Floating toggle button (top-left corner, always visible)
    egui::Area::new(egui::Id::new("panel_toggle"))
        .fixed_pos(egui::pos2(4.0, 4.0))
        .order(egui::Order::Foreground)
        .show(ctx, |ui| {
            if ui
                .button(if state.panel_open { "⏴" } else { "⏵" })
                .clicked()
            {
                state.panel_open = !state.panel_open;
            }
        });

    // Tab key toggles panel, unless a text field has focus. Not `wants_keyboard_input()`:
    // that is true for any focused widget, and Tab itself focuses the toggle button.
    let typing = ctx
        .memory(egui::Memory::focused)
        .is_some_and(|id| egui::TextEdit::load_state(ctx, id).is_some());
    if !typing && ctx.input(|i| i.key_pressed(egui::Key::Tab)) {
        state.panel_open = !state.panel_open;
    }

    // Animated collapsible panel
    egui::SidePanel::left("controls")
        .resizable(true)
        .show_animated(ctx, state.panel_open, |ui| {
            egui::ScrollArea::vertical().show(ui, |ui| {
                ui.heading("Slime Simulation");
                ui.separator();

                ui.label(format!("FPS: {:.0}", state.fps));
                if ui
                    .button(if state.paused { "Resume" } else { "Pause" })
                    .clicked()
                {
                    state.paused = !state.paused;
                }
                ui.separator();

                ui.label("Global Settings");
                ui.add(egui::Slider::new(&mut state.trail_weight, 0.1..=20.0).text("Trail Weight"));
                ui.add(egui::Slider::new(&mut state.decay_rate, 0.01..=2.0).text("Decay Rate"));
                ui.add(egui::Slider::new(&mut state.diffuse_rate, 0.1..=10.0).text("Diffuse Rate"));
                ui.add(egui::Slider::new(&mut state.steps_per_frame, 1..=10).text("Steps / Frame"));
                ui.separator();

                ui.add(egui::Slider::new(&mut state.num_species, 1..=4).text("Species Count"));

                egui::CollapsingHeader::new("Palette Presets")
                    .default_open(false)
                    .show(ui, |ui| {
                        ui.label("Categorical");
                        for &(name, colors) in PALETTES_CATEGORICAL {
                            palette_row(ui, name, &colors, &mut state.species);
                        }
                        ui.add_space(4.0);
                        ui.label("Sequential");
                        for &(name, colors) in PALETTES_SEQUENTIAL {
                            palette_row(ui, name, &colors, &mut state.species);
                        }
                    });

                for i in 0..state.num_species as usize {
                    ui.separator();
                    let count = if state.competing_mode {
                        state.population_counts[i]
                    } else {
                        state.num_agents / state.num_species
                    };
                    ui.label(format!("Species {} ({count} agents)", i + 1));
                    let s = &mut state.species[i];
                    ui.add(egui::Slider::new(&mut s.move_speed, 10.0..=300.0).text("Move Speed"));
                    ui.add(egui::Slider::new(&mut s.turn_speed, 0.1..=10.0).text("Turn Speed"));
                    ui.add(
                        egui::Slider::new(&mut s.sensor_angle_deg, 5.0..=90.0).text("Sensor Angle"),
                    );
                    ui.add(
                        egui::Slider::new(&mut s.sensor_offset, 5.0..=100.0)
                            .text("Sensor Distance"),
                    );
                    ui.add(egui::Slider::new(&mut s.sensor_size, 1..=5).text("Sensor Size"));
                    ui.add(egui::Slider::new(&mut s.enemy_weight, -5.0..=2.0).text("Enemy Sense"));
                    ui.color_edit_button_rgb(&mut s.colour);
                }

                ui.separator();
                ui.label("Spawn Mode");
                ui.radio_value(
                    &mut state.spawn_mode,
                    SpawnMode::CentreCircle,
                    "Centre Circle",
                );
                ui.radio_value(&mut state.spawn_mode, SpawnMode::RandomFill, "Random Fill");
                ui.radio_value(
                    &mut state.spawn_mode,
                    SpawnMode::InwardCircle,
                    "Inward Circle",
                );
                ui.radio_value(&mut state.spawn_mode, SpawnMode::Territories, "Territories");

                ui.separator();
                ui.add(
                    egui::Slider::new(&mut state.num_agents, 1000..=500_000)
                        .text("Agents")
                        .logarithmic(true),
                );

                ui.separator();
                egui::CollapsingHeader::new("Food / Population Density")
                    .default_open(false)
                    .show(ui, |ui| {
                        ui.add(
                            egui::Slider::new(&mut state.food_weight, 0.0..=1.0)
                                .text("Food Weight"),
                        );
                        ui.add(
                            egui::Slider::new(&mut state.food_num_clumps, 1..=20)
                                .text("Num Clumps"),
                        );
                        ui.add(
                            egui::Slider::new(&mut state.food_clump_radius, 5.0..=100.0)
                                .text("Clump Radius"),
                        );
                        if !state.competing_mode && ui.button("Regenerate Food").clicked() {
                            state.food_seed = state.food_seed.wrapping_add(1);
                            state.food_regen_requested = true;
                        }
                        ui.checkbox(&mut state.show_food, "Show Food Map");
                        if state.show_food {
                            ui.add(
                                egui::Slider::new(&mut state.food_viz_weight, 0.0..=1.0)
                                    .text("Food Visibility"),
                            );
                        }
                    });

                ui.separator();
                egui::CollapsingHeader::new("Competing Mode")
                    .default_open(false)
                    .show(ui, |ui| {
                        let prev_mode = state.competing_mode;
                        ui.checkbox(&mut state.competing_mode, "Enable Competing Mode");
                        if state.competing_mode != prev_mode {
                            if state.competing_mode {
                                state.apply_competing_defaults();
                            }
                            state.reset_requested = true;
                        }

                        if state.competing_mode {
                            ui.add(
                                egui::Slider::new(&mut state.initial_energy, 0.1..=10.0)
                                    .text("Initial Energy"),
                            );
                            ui.add(
                                egui::Slider::new(&mut state.move_energy_cost, 0.0001..=1.0)
                                    .text("Move Energy Cost")
                                    .logarithmic(true),
                            );
                            ui.add(
                                egui::Slider::new(&mut state.deposit_energy_cost, 0.0..=1.0)
                                    .text("Deposit Energy Cost")
                                    .logarithmic(true),
                            );
                            ui.add(
                                egui::Slider::new(&mut state.energy_per_food, 0.01..=5.0)
                                    .text("Energy per Food"),
                            );
                            ui.add(
                                egui::Slider::new(&mut state.food_eat_rate, 0.001..=1.0)
                                    .text("Food Eat Rate")
                                    .logarithmic(true),
                            );
                            ui.add(
                                egui::Slider::new(&mut state.food_regen_rate, 0.001..=0.5)
                                    .text("Food Regen Rate")
                                    .logarithmic(true),
                            );
                            ui.add(
                                egui::Slider::new(&mut state.food_clump_lifetime, 5.0..=120.0)
                                    .text("Clump Lifetime (s)"),
                            );
                            ui.add(
                                egui::Slider::new(&mut state.reproduction_threshold, 0.5..=10.0)
                                    .text("Reproduction Threshold"),
                            );
                            ui.add(
                                egui::Slider::new(&mut state.trail_toxicity, 0.0..=5.0)
                                    .text("Trail Toxicity"),
                            );
                            ui.add(
                                egui::Slider::new(&mut state.trail_overwrite, 0.0..=3.0)
                                    .text("Trail Overwrite"),
                            );
                            ui.add(
                                egui::Slider::new(&mut state.corpse_food, 0.0..=1.0)
                                    .text("Corpse Food"),
                            );

                            ui.separator();
                            ui.label("Population");
                            for (i, count) in state
                                .population_counts
                                .iter()
                                .enumerate()
                                .take(state.num_species as usize)
                            {
                                ui.colored_label(
                                    to_color32(state.species[i].colour),
                                    format!("  Species {}: {count}", i + 1),
                                );
                            }
                            population_plot(ui, state);
                        }
                    });

                ui.separator();
                if ui.button("Reset Simulation").clicked() {
                    state.reset_requested = true;
                }

                if ui.button("Save Configuration").clicked() {
                    state.save_dialog_open = true;
                }

                if ui.button("Load Configuration").clicked() {
                    state.available_configs = config_io::list_config_files();
                    state.selected_config_index = None;
                    state.load_dialog_open = true;
                }

                for status in [&state.save_status, &state.load_status]
                    .into_iter()
                    .flatten()
                {
                    let colour = if status.starts_with("Error:") {
                        egui::Color32::RED
                    } else {
                        egui::Color32::GREEN
                    };
                    ui.colored_label(colour, status);
                }
            });
        });

    if state.save_dialog_open {
        let mut save_dialog_open = state.save_dialog_open;
        let mut should_close = false;

        egui::Window::new("Save Configuration")
            .open(&mut save_dialog_open)
            .resizable(true)
            .show(ctx, |ui| {
                ui.label("Title");
                ui.text_edit_singleline(&mut state.save_title);

                ui.separator();
                ui.label("Notes");
                ui.add(
                    egui::TextEdit::multiline(&mut state.save_notes)
                        .desired_rows(6)
                        .desired_width(380.0),
                );

                ui.separator();
                if ui.button("Save").clicked() {
                    let title = state.save_title.clone();
                    let notes = state.save_notes.clone();
                    match config_io::save_ui_state_to_xml(state, &title, &notes) {
                        Ok(path) => {
                            state.save_status =
                                Some(format!("Saved configuration: {}", path.display()));
                            should_close = true;
                        }
                        Err(err) => {
                            state.save_status = Some(format!("Error: {err}"));
                        }
                    }
                }

                if ui.button("Cancel").clicked() {
                    should_close = true;
                }
            });

        if should_close {
            save_dialog_open = false;
        }
        state.save_dialog_open = save_dialog_open;
    }

    if state.load_dialog_open {
        let mut load_dialog_open = state.load_dialog_open;
        let mut should_close = false;

        egui::Window::new("Load Configuration")
            .open(&mut load_dialog_open)
            .resizable(true)
            .show(ctx, |ui| {
                if state.available_configs.is_empty() {
                    ui.label("No saved configurations found.");
                } else {
                    egui::ScrollArea::vertical()
                        .max_height(300.0)
                        .show(ui, |ui| {
                            for (i, entry) in state.available_configs.iter().enumerate() {
                                let selected = state.selected_config_index == Some(i);
                                if ui.selectable_label(selected, &entry.display_name).clicked() {
                                    state.selected_config_index = Some(i);
                                }
                            }
                        });
                }

                ui.separator();
                let can_load = state.selected_config_index.is_some();
                if ui
                    .add_enabled(can_load, egui::Button::new("Load"))
                    .clicked()
                {
                    // Safe: button is disabled when selected_config_index is None
                    let idx = state.selected_config_index.unwrap();
                    let path = state.available_configs[idx].path.clone();
                    let name = state.available_configs[idx].display_name.clone();
                    match config_io::load_ui_state_from_xml(&path) {
                        Ok(loaded) => {
                            let panel_open = state.panel_open;
                            let panel_width_points = state.panel_width_points;
                            let fps = state.fps;
                            let paused = state.paused;

                            *state = loaded;

                            state.panel_open = panel_open;
                            state.panel_width_points = panel_width_points;
                            state.fps = fps;
                            state.paused = paused;
                            state.reset_requested = true;
                            state.load_status = Some(format!("Loaded: {name}"));
                            should_close = true;
                        }
                        Err(err) => {
                            state.load_status = Some(format!("Error: {err}"));
                        }
                    }
                }

                if ui.button("Cancel").clicked() {
                    should_close = true;
                }
            });

        if should_close {
            load_dialog_open = false;
        }
        state.load_dialog_open = load_dialog_open;
    }

    // Report panel width for viewport calculation
    state.panel_width_points = ctx.available_rect().left();
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tab() -> egui::Event {
        egui::Event::Key {
            key: egui::Key::Tab,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: egui::Modifiers::NONE,
        }
    }

    /// Runs one frame of `draw_ui`, then a text field drawn after it (as the save dialog is).
    fn run_frame(ctx: &Context, state: &mut UiState, text: &mut String, events: Vec<egui::Event>) {
        let input = egui::RawInput {
            events,
            ..Default::default()
        };
        let _ = ctx.run(input, |ctx| {
            draw_ui(ctx, state);
            egui::Area::new(egui::Id::new("test_area")).show(ctx, |ui| {
                ui.add(egui::TextEdit::singleline(text).id(egui::Id::new("test_field")));
            });
        });
    }

    #[test]
    fn tab_toggles_panel_on_every_press() {
        let ctx = Context::default();
        let mut state = UiState::default();
        let mut text = String::new();
        run_frame(&ctx, &mut state, &mut text, vec![]);
        assert!(state.panel_open);

        for expected in [false, true, false] {
            run_frame(&ctx, &mut state, &mut text, vec![tab()]);
            assert_eq!(state.panel_open, expected);
        }
    }

    #[test]
    fn competing_defaults_fix_settings_that_prevent_competition() {
        let mut state = UiState::default();
        state.apply_competing_defaults();
        assert_eq!(state.num_species, 2);
        assert!(state.food_weight > 0.0);
        assert_eq!(state.spawn_mode, SpawnMode::Territories);
    }

    #[test]
    fn competing_defaults_keep_valid_species_count_and_food_weight() {
        let mut state = UiState {
            num_species: 4,
            food_weight: 0.2,
            ..UiState::default()
        };
        state.apply_competing_defaults();
        assert_eq!(state.num_species, 4);
        assert!((state.food_weight - 0.2).abs() < f32::EPSILON);
    }

    #[test]
    fn record_population_samples_once_per_interval() {
        let mut state = UiState {
            population_counts: [5, 6, 0, 0],
            ..UiState::default()
        };
        state.record_population(POPULATION_SAMPLE_INTERVAL * 0.6);
        assert!(state.population_history.is_empty());
        state.record_population(POPULATION_SAMPLE_INTERVAL * 0.6);
        assert_eq!(state.population_history, [[5, 6, 0, 0]]);
    }

    #[test]
    fn record_population_drops_oldest_sample_when_full() {
        let mut state = UiState::default();
        for i in 0..=POPULATION_HISTORY_LEN {
            state.population_counts[0] = u32::try_from(i).unwrap();
            state.record_population(POPULATION_SAMPLE_INTERVAL);
        }
        assert_eq!(state.population_history.len(), POPULATION_HISTORY_LEN);
        assert_eq!(state.population_history[0][0], 1);
    }

    #[test]
    fn tab_does_not_toggle_panel_while_typing() {
        let ctx = Context::default();
        let mut state = UiState::default();
        let mut text = String::new();
        run_frame(&ctx, &mut state, &mut text, vec![]);
        ctx.memory_mut(|m| m.request_focus(egui::Id::new("test_field")));
        run_frame(&ctx, &mut state, &mut text, vec![]);
        assert!(state.panel_open);

        run_frame(&ctx, &mut state, &mut text, vec![tab()]);
        assert!(state.panel_open);
    }
}
