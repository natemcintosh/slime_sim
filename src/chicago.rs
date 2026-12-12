//! Chicago geography, Lake Michigan shoreline mask, CTA L & Metra station nodes,
//! and reference rail polylines for the Chicago Rail Network simulation mode.

/// Geographic scale preset for the Chicago Rail mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum ChicagoScale {
    /// Full Chicagoland metro area: Loop + CTA L hubs + outer Metra corridors.
    #[default]
    Chicagoland,
    /// Zoomed-in view of Chicago & near suburbs focused on the CTA L network.
    CityZoom,
}

/// A named transit hub / station node used as a food attractor (and optional label).
#[derive(Clone, Copy, Debug)]
pub struct Station {
    pub name: &'static str,
    pub lat: f32,
    pub lon: f32,
    /// Relative attractor strength (1.0 = Loop hub, 0.45..0.85 = major/outer stations).
    pub weight: f32,
    /// Whether this station is part of the CTA L (shown in `CityZoom` and `Chicagoland`).
    pub is_cta: bool,
    /// Whether this station is a key hub shown in `Chicagoland` metro view.
    pub in_metro: bool,
    /// Show text label when labels are enabled (keeps the map uncluttered).
    pub show_label: bool,
}

/// A real rail line polyline for the optional reference overlay.
#[derive(Clone, Copy, Debug)]
pub struct RailLine {
    pub rgb: [u8; 3],
    pub points: &'static [(f32, f32)],
}

/// Aspect-preserving geographic projection into simulation pixel space `[0, width) × [0, height)`.
#[derive(Clone, Copy, Debug)]
pub struct MapProjection {
    pub width: f32,
    pub height: f32,
    pub lon_center: f32,
    pub lat_center: f32,
    /// Pixels per degree of latitude (longitude is scaled by `COS_CHICAGO_LAT`).
    pub scale_y: f32,
}

/// cos(41.88°) — corrects horizontal longitude stretching at Chicago's latitude.
const COS_CHICAGO_LAT: f32 = 0.744_545;

/// Downtown Chicago Loop coordinates (roughly State & Madison / Loop hub).
pub const LOOP_LAT: f32 = 41.8820;
pub const LOOP_LON: f32 = -87.6278;

impl MapProjection {
    /// Build a centered, aspect-preserving projection covering the bounding box for `scale`.
    #[allow(clippy::cast_precision_loss)]
    pub fn new(width: u32, height: u32, scale: ChicagoScale) -> Self {
        let (lat_min, lat_max, lon_min, lon_max) = match scale {
            ChicagoScale::Chicagoland => (41.42_f32, 42.39_f32, -88.50_f32, -87.28_f32),
            ChicagoScale::CityZoom => (41.70_f32, 42.09_f32, -87.95_f32, -87.48_f32),
        };
        let w = width.max(1) as f32;
        let h = height.max(1) as f32;
        let lat_span = lat_max - lat_min;
        let lon_span_equiv = (lon_max - lon_min) * COS_CHICAGO_LAT;
        // Leave a small margin so outer termini aren't pinned to the exact border.
        let scale_y = (h / lat_span).min(w / lon_span_equiv) * 0.96;

        Self {
            width: w,
            height: h,
            lon_center: f32::midpoint(lon_min, lon_max),
            lat_center: f32::midpoint(lat_min, lat_max),
            scale_y,
        }
    }

    /// Project `(lat, lon)` to `(x, y)` in pixel coordinates (y=0 at top / north).
    pub fn project(&self, lat: f32, lon: f32) -> (f32, f32) {
        let x = self.width * 0.5 + (lon - self.lon_center) * COS_CHICAGO_LAT * self.scale_y;
        let y = self.height * 0.5 - (lat - self.lat_center) * self.scale_y;
        (x, y)
    }

    /// Inverse-project pixel `(x, y)` back to `(lat, lon)`.
    pub fn unproject(&self, x: f32, y: f32) -> (f32, f32) {
        let lon = self.lon_center + (x - self.width * 0.5) / (COS_CHICAGO_LAT * self.scale_y);
        let lat = self.lat_center - (y - self.height * 0.5) / self.scale_y;
        (lat, lon)
    }
}

/// Lake Michigan west & south shoreline polyline from Kenosha/Waukegan down through
/// Chicago to Burns Harbor, Indiana, ordered north-to-south-to-east.
///
/// The water region lies to the east of the west shore and north of the Indiana south shore.
pub const LAKE_SHORELINE: &[(f32, f32)] = &[
    (42.55, -87.81),   // Kenosha
    (42.45, -87.80),   // Zion
    (42.36, -87.82),   // Waukegan
    (42.25, -87.82),   // Lake Forest
    (42.18, -87.78),   // Highland Park
    (42.11, -87.73),   // Winnetka
    (42.075, -87.678), // Wilmette Harbor
    (42.05, -87.67),   // Evanston
    (42.00, -87.66),   // Rogers Park
    (41.96, -87.64),   // Montrose / Uptown
    (41.92, -87.63),   // Lincoln Park
    (41.89, -87.61),   // Navy Pier / Streeterville
    (41.87, -87.615),  // Grant Park / Museum Campus
    (41.82, -87.60),   // Bronzeville
    (41.79, -87.58),   // Hyde Park / Promontory Point
    (41.75, -87.54),   // South Shore
    (41.71, -87.52),   // Calumet Park / State Line
    (41.68, -87.48),   // Whiting
    (41.65, -87.43),   // Indiana Harbor / East Chicago
    (41.62, -87.34),   // Gary / Marquette Park
    (41.63, -87.18),   // Burns Harbor / Portage
    (41.72, -86.90),   // Michigan City
];

/// Returns `true` if `(lat, lon)` lies in Lake Michigan.
///
/// Uses a simple point-in-polygon ray cast against the closed Lake Michigan water polygon
/// formed by `LAKE_SHORELINE` plus far-east/far-north bounding vertices.
pub fn is_lake_michigan(lat: f32, lon: f32) -> bool {
    // Quick bounding reject for points well inland
    if lon < -87.85 || lat < 41.60 {
        return false;
    }

    // Close the shoreline into a polygon covering the lake to the north and east.
    let n = LAKE_SHORELINE.len();
    let total = n + 2;
    let vertex = |idx: usize| -> (f32, f32) {
        match idx.cmp(&n) {
            std::cmp::Ordering::Less => LAKE_SHORELINE[idx],
            std::cmp::Ordering::Equal => (43.0, -85.0), // far northeast in lake
            std::cmp::Ordering::Greater => (43.0, -87.81), // north of Kenosha
        }
    };

    // Standard horizontal ray-casting (x = lon, y = lat)
    let mut inside = false;
    let mut j = total - 1;
    for i in 0..total {
        let (yi, xi) = vertex(i);
        let (yj, xj) = vertex(j);
        let intersects =
            ((yi > lat) != (yj > lat)) && (lon < (xj - xi) * (lat - yi) / (yj - yi) + xi);
        if intersects {
            inside = !inside;
        }
        j = i;
    }
    inside
}

/// All stations (Loop hub + CTA L + Metra corridors).
pub const STATIONS: &[Station] = &[
    // --- Central Hub ---
    Station {
        name: "The Loop",
        lat: 41.8820,
        lon: -87.6278,
        weight: 1.00,
        is_cta: true,
        in_metro: true,
        show_label: true,
    },
    // --- CTA L Nodes ---
    // Red Line
    Station {
        name: "Howard",
        lat: 42.0190,
        lon: -87.6728,
        weight: 0.72,
        is_cta: true,
        in_metro: true,
        show_label: true,
    },
    Station {
        name: "Loyola",
        lat: 42.0010,
        lon: -87.6610,
        weight: 0.55,
        is_cta: true,
        in_metro: false,
        show_label: false,
    },
    Station {
        name: "Belmont",
        lat: 41.9397,
        lon: -87.6534,
        weight: 0.65,
        is_cta: true,
        in_metro: false,
        show_label: true,
    },
    Station {
        name: "Fullerton",
        lat: 41.9250,
        lon: -87.6528,
        weight: 0.62,
        is_cta: true,
        in_metro: false,
        show_label: false,
    },
    Station {
        name: "47th (Red)",
        lat: 41.8092,
        lon: -87.6309,
        weight: 0.55,
        is_cta: true,
        in_metro: false,
        show_label: false,
    },
    Station {
        name: "79th",
        lat: 41.7504,
        lon: -87.6251,
        weight: 0.58,
        is_cta: true,
        in_metro: false,
        show_label: false,
    },
    Station {
        name: "95th/Dan Ryan",
        lat: 41.7224,
        lon: -87.6243,
        weight: 0.74,
        is_cta: true,
        in_metro: true,
        show_label: true,
    },
    // Blue Line
    Station {
        name: "O'Hare",
        lat: 41.9776,
        lon: -87.9042,
        weight: 0.85,
        is_cta: true,
        in_metro: true,
        show_label: true,
    },
    Station {
        name: "Rosemont",
        lat: 41.9835,
        lon: -87.8593,
        weight: 0.55,
        is_cta: true,
        in_metro: false,
        show_label: false,
    },
    Station {
        name: "Jefferson Park",
        lat: 41.9706,
        lon: -87.7608,
        weight: 0.65,
        is_cta: true,
        in_metro: false,
        show_label: true,
    },
    Station {
        name: "Logan Square",
        lat: 41.9297,
        lon: -87.7085,
        weight: 0.62,
        is_cta: true,
        in_metro: false,
        show_label: true,
    },
    Station {
        name: "Forest Park",
        lat: 41.8742,
        lon: -87.8173,
        weight: 0.70,
        is_cta: true,
        in_metro: true,
        show_label: true,
    },
    Station {
        name: "Cicero (Blue)",
        lat: 41.8715,
        lon: -87.7451,
        weight: 0.52,
        is_cta: true,
        in_metro: false,
        show_label: false,
    },
    // Brown Line
    Station {
        name: "Kimball",
        lat: 41.9679,
        lon: -87.7130,
        weight: 0.66,
        is_cta: true,
        in_metro: false,
        show_label: true,
    },
    Station {
        name: "Damen (Brown)",
        lat: 41.9662,
        lon: -87.6786,
        weight: 0.55,
        is_cta: true,
        in_metro: false,
        show_label: false,
    },
    // Green Line
    Station {
        name: "Harlem/Lake",
        lat: 41.8868,
        lon: -87.8031,
        weight: 0.66,
        is_cta: true,
        in_metro: false,
        show_label: true,
    },
    Station {
        name: "Ashland/63rd",
        lat: 41.7788,
        lon: -87.6637,
        weight: 0.64,
        is_cta: true,
        in_metro: false,
        show_label: true,
    },
    Station {
        name: "Cottage Grove",
        lat: 41.7803,
        lon: -87.6058,
        weight: 0.64,
        is_cta: true,
        in_metro: false,
        show_label: true,
    },
    // Orange Line
    Station {
        name: "Midway",
        lat: 41.7866,
        lon: -87.7378,
        weight: 0.78,
        is_cta: true,
        in_metro: true,
        show_label: true,
    },
    Station {
        name: "35th/Archer",
        lat: 41.8293,
        lon: -87.6806,
        weight: 0.54,
        is_cta: true,
        in_metro: false,
        show_label: false,
    },
    // Pink Line
    Station {
        name: "54th/Cermak",
        lat: 41.8517,
        lon: -87.7566,
        weight: 0.64,
        is_cta: true,
        in_metro: false,
        show_label: true,
    },
    // Purple & Yellow Lines
    Station {
        name: "Linden",
        lat: 42.0731,
        lon: -87.6907,
        weight: 0.64,
        is_cta: true,
        in_metro: false,
        show_label: true,
    },
    Station {
        name: "Evanston",
        lat: 42.0477,
        lon: -87.6816,
        weight: 0.72,
        is_cta: true,
        in_metro: true,
        show_label: true,
    },
    Station {
        name: "Dempster-Skokie",
        lat: 42.0389,
        lon: -87.7519,
        weight: 0.62,
        is_cta: true,
        in_metro: false,
        show_label: true,
    },
    // --- Metra Commuter Corridors ---
    // UP-N (North Shore)
    Station {
        name: "Winnetka",
        lat: 42.1066,
        lon: -87.7359,
        weight: 0.62,
        is_cta: false,
        in_metro: true,
        show_label: false,
    },
    Station {
        name: "Highland Park",
        lat: 42.1817,
        lon: -87.7998,
        weight: 0.66,
        is_cta: false,
        in_metro: true,
        show_label: false,
    },
    Station {
        name: "Lake Forest",
        lat: 42.2500,
        lon: -87.8409,
        weight: 0.64,
        is_cta: false,
        in_metro: true,
        show_label: false,
    },
    Station {
        name: "Waukegan",
        lat: 42.3592,
        lon: -87.8267,
        weight: 0.78,
        is_cta: false,
        in_metro: true,
        show_label: true,
    },
    // MD-N (Milwaukee District North)
    Station {
        name: "Glenview",
        lat: 42.0758,
        lon: -87.8056,
        weight: 0.62,
        is_cta: false,
        in_metro: true,
        show_label: false,
    },
    Station {
        name: "Deerfield",
        lat: 42.1672,
        lon: -87.8445,
        weight: 0.62,
        is_cta: false,
        in_metro: true,
        show_label: false,
    },
    Station {
        name: "Libertyville",
        lat: 42.2878,
        lon: -87.9547,
        weight: 0.72,
        is_cta: false,
        in_metro: true,
        show_label: true,
    },
    // UP-NW (Union Pacific Northwest)
    Station {
        name: "Des Plaines",
        lat: 42.0422,
        lon: -87.8842,
        weight: 0.66,
        is_cta: false,
        in_metro: true,
        show_label: false,
    },
    Station {
        name: "Arlington Hts",
        lat: 42.0844,
        lon: -87.9806,
        weight: 0.70,
        is_cta: false,
        in_metro: true,
        show_label: true,
    },
    Station {
        name: "Palatine",
        lat: 42.1133,
        lon: -88.0456,
        weight: 0.66,
        is_cta: false,
        in_metro: true,
        show_label: false,
    },
    Station {
        name: "Barrington",
        lat: 42.1539,
        lon: -88.1362,
        weight: 0.68,
        is_cta: false,
        in_metro: true,
        show_label: false,
    },
    Station {
        name: "Crystal Lake",
        lat: 42.2411,
        lon: -88.3162,
        weight: 0.78,
        is_cta: false,
        in_metro: true,
        show_label: true,
    },
    // MD-W (Milwaukee District West)
    Station {
        name: "Bensenville",
        lat: 41.9550,
        lon: -87.9403,
        weight: 0.60,
        is_cta: false,
        in_metro: true,
        show_label: false,
    },
    Station {
        name: "Schaumburg",
        lat: 41.9892,
        lon: -88.1189,
        weight: 0.68,
        is_cta: false,
        in_metro: true,
        show_label: true,
    },
    Station {
        name: "Elgin",
        lat: 42.0345,
        lon: -88.2826,
        weight: 0.78,
        is_cta: false,
        in_metro: true,
        show_label: true,
    },
    // UP-W (Union Pacific West)
    Station {
        name: "Elmhurst",
        lat: 41.8994,
        lon: -87.9403,
        weight: 0.66,
        is_cta: false,
        in_metro: true,
        show_label: false,
    },
    Station {
        name: "Wheaton",
        lat: 41.8647,
        lon: -88.1112,
        weight: 0.70,
        is_cta: false,
        in_metro: true,
        show_label: true,
    },
    Station {
        name: "Geneva",
        lat: 41.8819,
        lon: -88.3103,
        weight: 0.76,
        is_cta: false,
        in_metro: true,
        show_label: true,
    },
    // BNSF
    Station {
        name: "La Grange",
        lat: 41.8150,
        lon: -87.8712,
        weight: 0.64,
        is_cta: false,
        in_metro: true,
        show_label: false,
    },
    Station {
        name: "Downers Grove",
        lat: 41.7950,
        lon: -88.0112,
        weight: 0.68,
        is_cta: false,
        in_metro: true,
        show_label: false,
    },
    Station {
        name: "Naperville",
        lat: 41.7753,
        lon: -88.1448,
        weight: 0.76,
        is_cta: false,
        in_metro: true,
        show_label: true,
    },
    Station {
        name: "Aurora",
        lat: 41.7606,
        lon: -88.3156,
        weight: 0.80,
        is_cta: false,
        in_metro: true,
        show_label: true,
    },
    // Heritage Corridor / Rock Island / SWS
    Station {
        name: "Lemont",
        lat: 41.6742,
        lon: -87.9984,
        weight: 0.62,
        is_cta: false,
        in_metro: true,
        show_label: false,
    },
    Station {
        name: "Orland Park",
        lat: 41.6256,
        lon: -87.8539,
        weight: 0.68,
        is_cta: false,
        in_metro: true,
        show_label: true,
    },
    Station {
        name: "Tinley Park",
        lat: 41.5731,
        lon: -87.7845,
        weight: 0.66,
        is_cta: false,
        in_metro: true,
        show_label: false,
    },
    Station {
        name: "Joliet",
        lat: 41.5250,
        lon: -88.0817,
        weight: 0.80,
        is_cta: false,
        in_metro: true,
        show_label: true,
    },
    // Metra Electric
    Station {
        name: "Hyde Park",
        lat: 41.7914,
        lon: -87.5906,
        weight: 0.64,
        is_cta: true,
        in_metro: true,
        show_label: true,
    },
    Station {
        name: "Blue Island",
        lat: 41.6569,
        lon: -87.6800,
        weight: 0.62,
        is_cta: false,
        in_metro: true,
        show_label: false,
    },
    Station {
        name: "Homewood",
        lat: 41.5625,
        lon: -87.6675,
        weight: 0.68,
        is_cta: false,
        in_metro: true,
        show_label: true,
    },
    Station {
        name: "University Park",
        lat: 41.4525,
        lon: -87.6892,
        weight: 0.74,
        is_cta: false,
        in_metro: true,
        show_label: true,
    },
    // South Shore Line (Northwest Indiana)
    Station {
        name: "Hammond",
        lat: 41.6914,
        lon: -87.5089,
        weight: 0.64,
        is_cta: false,
        in_metro: true,
        show_label: false,
    },
    Station {
        name: "Gary",
        lat: 41.6050,
        lon: -87.3364,
        weight: 0.74,
        is_cta: false,
        in_metro: true,
        show_label: true,
    },
];

/// Real CTA L reference lines in their official transit colors.
pub const CTA_LINES: &[RailLine] = &[
    // Red
    RailLine {
        rgb: [198, 12, 48],
        points: &[
            (42.0190, -87.6728), // Howard
            (42.0010, -87.6610), // Loyola
            (41.9655, -87.6585), // Wilson
            (41.9397, -87.6534), // Belmont
            (41.9250, -87.6528), // Fullerton
            (41.8820, -87.6278), // Loop
            (41.8532, -87.6317), // Cermak-Chinatown
            (41.8092, -87.6309), // 47th
            (41.7504, -87.6251), // 79th
            (41.7224, -87.6243), // 95th/Dan Ryan
        ],
    },
    // Blue
    RailLine {
        rgb: [0, 161, 222],
        points: &[
            (41.9776, -87.9042), // O'Hare
            (41.9835, -87.8593), // Rosemont
            (41.9706, -87.7608), // Jefferson Park
            (41.9297, -87.7085), // Logan Square
            (41.9033, -87.6665), // Division
            (41.8820, -87.6295), // Loop
            (41.8755, -87.6860), // Medical District
            (41.8715, -87.7451), // Cicero
            (41.8742, -87.8173), // Forest Park
        ],
    },
    // Brown
    RailLine {
        rgb: [145, 92, 54],
        points: &[
            (41.9679, -87.7130), // Kimball
            (41.9662, -87.6786), // Damen
            (41.9438, -87.6636), // Paulina
            (41.9397, -87.6534), // Belmont
            (41.9250, -87.6528), // Fullerton
            (41.8960, -87.6359), // Chicago/Franklin
            (41.8820, -87.6310), // Loop
        ],
    },
    // Green
    RailLine {
        rgb: [0, 155, 58],
        points: &[
            (41.8868, -87.8031), // Harlem/Lake
            (41.8865, -87.7450), // Cicero/Lake
            (41.8853, -87.6670), // Ashland
            (41.8850, -87.6265), // Loop
            (41.8316, -87.6258), // 35th-Bronzeville
            (41.7805, -87.6250), // Garfield / 63rd junction
            (41.7803, -87.6058), // Cottage Grove
        ],
    },
    // Green (Ashland branch)
    RailLine {
        rgb: [0, 155, 58],
        points: &[
            (41.7805, -87.6250), // 63rd junction
            (41.7788, -87.6637), // Ashland/63rd
        ],
    },
    // Orange
    RailLine {
        rgb: [249, 70, 28],
        points: &[
            (41.8820, -87.6265), // Loop
            (41.8530, -87.6460), // Halsted
            (41.8293, -87.6806), // 35th/Archer
            (41.8045, -87.7235), // Pulaski
            (41.7866, -87.7378), // Midway
        ],
    },
    // Pink
    RailLine {
        rgb: [226, 126, 166],
        points: &[
            (41.8850, -87.6320), // Loop
            (41.8853, -87.6670), // Ashland
            (41.8579, -87.6691), // 18th
            (41.8535, -87.7130), // Kedzie
            (41.8517, -87.7566), // 54th/Cermak
        ],
    },
    // Purple
    RailLine {
        rgb: [130, 75, 200],
        points: &[
            (42.0731, -87.6907), // Linden
            (42.0477, -87.6816), // Davis (Evanston)
            (42.0190, -87.6728), // Howard
        ],
    },
    // Yellow
    RailLine {
        rgb: [249, 227, 0],
        points: &[
            (42.0190, -87.6728), // Howard
            (42.0262, -87.7475), // Oakton-Skokie
            (42.0389, -87.7519), // Dempster-Skokie
        ],
    },
];

/// Real Metra (and South Shore) commuter rail reference lines.
pub const METRA_LINES: &[RailLine] = &[
    // UP-N
    RailLine {
        rgb: [80, 180, 120],
        points: &[
            (41.8832, -87.6395), // Ogilvie
            (41.9660, -87.6745), // Ravenswood
            (42.0477, -87.6816), // Evanston
            (42.1066, -87.7359), // Winnetka
            (42.1817, -87.7998), // Highland Park
            (42.2500, -87.8409), // Lake Forest
            (42.3592, -87.8267), // Waukegan
        ],
    },
    // MD-N
    RailLine {
        rgb: [230, 145, 56],
        points: &[
            (41.8787, -87.6403), // Union Station
            (41.9690, -87.7350), // Mayfair
            (42.0758, -87.8056), // Glenview
            (42.1672, -87.8445), // Deerfield
            (42.2878, -87.9547), // Libertyville
        ],
    },
    // UP-NW
    RailLine {
        rgb: [240, 200, 70],
        points: &[
            (41.8832, -87.6395), // Ogilvie
            (41.9706, -87.7608), // Jefferson Park
            (42.0422, -87.8842), // Des Plaines
            (42.0844, -87.9806), // Arlington Heights
            (42.1133, -88.0456), // Palatine
            (42.1539, -88.1362), // Barrington
            (42.2411, -88.3162), // Crystal Lake
        ],
    },
    // MD-W
    RailLine {
        rgb: [230, 170, 90],
        points: &[
            (41.8787, -87.6403), // Union Station
            (41.9225, -87.7680), // Galewood
            (41.9550, -87.9403), // Bensenville
            (41.9892, -88.1189), // Schaumburg
            (42.0345, -88.2826), // Elgin
        ],
    },
    // UP-W
    RailLine {
        rgb: [220, 130, 140],
        points: &[
            (41.8832, -87.6395), // Ogilvie
            (41.8870, -87.7950), // Oak Park
            (41.8994, -87.9403), // Elmhurst
            (41.8647, -88.1112), // Wheaton
            (41.8819, -88.3103), // Geneva
        ],
    },
    // BNSF
    RailLine {
        rgb: [120, 200, 110],
        points: &[
            (41.8787, -87.6403), // Union Station
            (41.8380, -87.7550), // Cicero
            (41.8150, -87.8712), // La Grange
            (41.7950, -88.0112), // Downers Grove
            (41.7753, -88.1448), // Naperville
            (41.7606, -88.3156), // Aurora
        ],
    },
    // HC
    RailLine {
        rgb: [160, 120, 170],
        points: &[
            (41.8787, -87.6403), // Union Station
            (41.7650, -87.8000), // Summit
            (41.6742, -87.9984), // Lemont
            (41.5250, -88.0817), // Joliet
        ],
    },
    // SWS
    RailLine {
        rgb: [90, 170, 210],
        points: &[
            (41.8787, -87.6403), // Union Station
            (41.7200, -87.7450), // Oak Lawn
            (41.6256, -87.8539), // Orland Park
        ],
    },
    // RI
    RailLine {
        rgb: [220, 90, 90],
        points: &[
            (41.8756, -87.6320), // LaSalle St
            (41.7500, -87.6450), // Gresham
            (41.6569, -87.6800), // Blue Island
            (41.5731, -87.7845), // Tinley Park
            (41.5250, -88.0817), // Joliet
        ],
    },
    // ME
    RailLine {
        rgb: [240, 130, 60],
        points: &[
            (41.8842, -87.6242), // Millennium Station
            (41.7914, -87.5906), // Hyde Park (57th)
            (41.7220, -87.6050), // Kensington
            (41.5625, -87.6675), // Homewood
            (41.4525, -87.6892), // University Park
        ],
    },
    // SSL
    RailLine {
        rgb: [200, 160, 100],
        points: &[
            (41.7220, -87.6050), // Kensington
            (41.6914, -87.5089), // Hammond
            (41.6050, -87.3364), // Gary
        ],
    },
];

/// Active stations for the given `ChicagoScale`.
pub fn active_stations(scale: ChicagoScale) -> impl Iterator<Item = &'static Station> {
    STATIONS.iter().filter(move |s| match scale {
        ChicagoScale::Chicagoland => s.in_metro,
        ChicagoScale::CityZoom => s.is_cta,
    })
}

/// Pixel coordinates of the Loop hub for spawning agents.
pub fn loop_pixel(width: u32, height: u32, scale: ChicagoScale) -> (f32, f32) {
    let proj = MapProjection::new(width, height, scale);
    proj.project(LOOP_LAT, LOOP_LON)
}

/// Generate the combined Chicago food + Lake Michigan barrier map (`R32Float`, row-major).
///
/// - Pixels in Lake Michigan are set to `-1.0` (impassable barrier + water visualization).
/// - Land pixels contain Gaussian food attractors centered on the active CTA L / Metra
///   stations, normalized to `[0.0, 1.0]`.
#[allow(clippy::cast_precision_loss)]
pub fn generate_chicago_map(
    width: u32,
    height: u32,
    scale: ChicagoScale,
    station_radius: f32,
) -> Vec<f32> {
    let n = (width * height) as usize;
    let proj = MapProjection::new(width, height, scale);

    // Pre-project active stations into pixel space
    let nodes: Vec<(f32, f32, f32)> = active_stations(scale)
        .map(|s| {
            let (sx, sy) = proj.project(s.lat, s.lon);
            (sx, sy, s.weight)
        })
        .collect();

    // Scale station radius proportionally to canvas size so it looks consistent on any window
    let min_dim = (width.min(height) as f32).max(1.0);
    let radius_px = (station_radius * (min_dim / 720.0)).max(3.0);
    let sigma = radius_px * 0.5;
    let inv_2sigma2 = 1.0 / (2.0 * sigma * sigma);
    let cutoff_sq = (radius_px * 3.0) * (radius_px * 3.0);

    let mut pixels = vec![0.0_f32; n];
    let mut max_food = 0.0_f32;

    for y in 0..height {
        let py = y as f32 + 0.5;
        let row = (y * width) as usize;
        for x in 0..width {
            let px = x as f32 + 0.5;
            let (lat, lon) = proj.unproject(px, py);
            if is_lake_michigan(lat, lon) {
                pixels[row + x as usize] = -1.0;
                continue;
            }

            let mut val = 0.0_f32;
            for &(sx, sy, weight) in &nodes {
                let dx = px - sx;
                let dy = py - sy;
                let d2 = dx * dx + dy * dy;
                if d2 < cutoff_sq {
                    val += weight * (-(d2 * inv_2sigma2)).exp();
                }
            }
            pixels[row + x as usize] = val;
            if val > max_food {
                max_food = val;
            }
        }
    }

    if max_food > 0.0 {
        let inv = 1.0 / max_food;
        for p in &mut pixels {
            if *p > 0.0 {
                *p *= inv;
            }
        }
    }

    pixels
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lake_michigan_classification() {
        // Downtown Chicago Loop is on land
        assert!(!is_lake_michigan(LOOP_LAT, LOOP_LON));
        // O'Hare and Naperville are well inland
        assert!(!is_lake_michigan(41.9776, -87.9042));
        assert!(!is_lake_michigan(41.7753, -88.1448));
        // Gary, IN (south of the lake shore) is on land
        assert!(!is_lake_michigan(41.59, -87.34));
        // Open water east of Chicago and east of Evanston is Lake Michigan
        assert!(is_lake_michigan(41.90, -87.45));
        assert!(is_lake_michigan(42.10, -87.50));
        assert!(is_lake_michigan(41.75, -87.35));
    }

    #[test]
    fn chicago_map_has_water_and_normalized_food() {
        for scale in [ChicagoScale::Chicagoland, ChicagoScale::CityZoom] {
            let map = generate_chicago_map(200, 150, scale, 18.0);
            assert_eq!(map.len(), 200 * 150);

            let water_count = map.iter().filter(|&&v| v < 0.0).count();
            let max_food = map.iter().copied().fold(0.0_f32, f32::max);

            assert!(
                water_count > 100,
                "expected Lake Michigan water pixels for {scale:?}"
            );
            assert!(
                (max_food - 1.0).abs() < 1e-5,
                "expected max food ~1.0 for {scale:?}, got {max_food}"
            );
        }
    }

    #[test]
    fn all_active_stations_are_on_land_and_in_bounds() {
        for scale in [ChicagoScale::Chicagoland, ChicagoScale::CityZoom] {
            let proj = MapProjection::new(1000, 720, scale);
            for s in active_stations(scale) {
                assert!(
                    !is_lake_michigan(s.lat, s.lon),
                    "station {} should be on land",
                    s.name
                );
                let (x, y) = proj.project(s.lat, s.lon);
                assert!(
                    x > 0.0 && x < 1000.0 && y > 0.0 && y < 720.0,
                    "station {} out of bounds for {scale:?}: ({x}, {y})",
                    s.name
                );
            }
        }
    }

    #[test]
    fn projection_roundtrip() {
        let proj = MapProjection::new(1280, 720, ChicagoScale::Chicagoland);
        let (x, y) = proj.project(LOOP_LAT, LOOP_LON);
        let (lat, lon) = proj.unproject(x, y);
        assert!((lat - LOOP_LAT).abs() < 1e-4);
        assert!((lon - LOOP_LON).abs() < 1e-4);
    }
}
