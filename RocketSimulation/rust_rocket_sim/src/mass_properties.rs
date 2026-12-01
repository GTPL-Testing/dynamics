use nalgebra::{Matrix3, UnitQuaternion, Vector3};
use std::borrow::Cow;
use std::fmt;

/// Geometry in the component's own axes, centered at its center of mass.
#[derive(Debug, Clone, Copy)]
pub enum Shape {
    Cuboid { size_m: Vector3<f64> },
    Sphere { radius_m: f64 },
    Cylinder { radius_m: f64, height_m: f64 },
    PointMass,
    Custom { inertia_kg_m2: Matrix3<f64> },
}

#[derive(Debug, Clone)]
pub struct Component {
    name: Cow<'static, str>,
    mass_kg: f64,
    shape: Shape,
    position_m: Vector3<f64>,
    orientation: UnitQuaternion<f64>,
    local_inertia_kg_m2: Matrix3<f64>,
}

#[derive(Debug, Clone, Copy)]
pub struct MassProperties {
    pub mass_kg: f64,
    pub center_of_mass_m: Vector3<f64>,
    /// Inertia about the combined center of mass, expressed in primary-frame axes.
    pub inertia_kg_m2: Matrix3<f64>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum MassPropertiesError {
    InvalidComponent { name: String, reason: &'static str },
    InvalidAssembly(&'static str),
}

impl fmt::Display for MassPropertiesError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidComponent { name, reason } => write!(f, "component {name:?}: {reason}"),
            Self::InvalidAssembly(reason) => f.write_str(reason),
        }
    }
}

impl std::error::Error for MassPropertiesError {}

impl Component {
    pub fn new(
        name: impl Into<Cow<'static, str>>,
        mass_kg: f64,
        shape: Shape,
        position_m: impl Into<Vector3<f64>>,
    ) -> Result<Self, MassPropertiesError> {
        let name = name.into();
        let position_m = position_m.into();
        let invalid = |reason| MassPropertiesError::InvalidComponent {
            name: name.to_string(),
            reason,
        };
        if !mass_kg.is_finite() || mass_kg < 0.0 {
            return Err(invalid("mass must be finite and nonnegative"));
        }
        if !position_m.iter().all(|value| value.is_finite()) {
            return Err(invalid("position must be finite"));
        }

        let positive = |value: f64| value.is_finite() && value > 0.0;
        let local_inertia_kg_m2 = match shape {
            Shape::Cuboid { size_m } if size_m.iter().copied().all(positive) => {
                let squared = size_m.map(|length| length.powi(2));
                Matrix3::from_diagonal(&Vector3::new(
                    squared.y + squared.z,
                    squared.x + squared.z,
                    squared.x + squared.y,
                )) * (mass_kg / 12.0)
            }
            Shape::Sphere { radius_m } if positive(radius_m) => {
                Matrix3::identity() * (0.4 * mass_kg * radius_m.powi(2))
            }
            Shape::Cylinder { radius_m, height_m } if positive(radius_m) && positive(height_m) => {
                let radial = radius_m.powi(2);
                let transverse = mass_kg * (3.0 * radial + height_m.powi(2)) / 12.0;
                Matrix3::from_diagonal(&Vector3::new(
                    transverse,
                    transverse,
                    0.5 * mass_kg * radial,
                ))
            }
            Shape::PointMass => Matrix3::zeros(),
            Shape::Custom { inertia_kg_m2 } => {
                let scale = inertia_kg_m2.amax();
                if !inertia_kg_m2.iter().all(|value| value.is_finite())
                    || (mass_kg == 0.0 && scale != 0.0)
                {
                    return Err(invalid(
                        "custom tensor must be finite and zero for zero mass",
                    ));
                }
                if scale != 0.0 {
                    let normalized = inertia_kg_m2 / scale;
                    let tolerance = 1e-12;
                    if (normalized - normalized.transpose()).amax() > tolerance {
                        return Err(invalid("custom tensor must be symmetric"));
                    }
                    let moments = normalized.symmetric_eigen().eigenvalues;
                    if moments.min() < -tolerance || 2.0 * moments.max() > moments.sum() + tolerance
                    {
                        return Err(invalid("custom tensor has nonphysical principal moments"));
                    }
                }
                inertia_kg_m2 * 0.5 + inertia_kg_m2.transpose() * 0.5
            }
            _ => return Err(invalid("shape dimensions must be finite and positive")),
        };
        if !local_inertia_kg_m2.iter().all(|value| value.is_finite()) {
            return Err(invalid("shape produced non-finite inertia"));
        }
        Ok(Self {
            name,
            mass_kg,
            shape,
            position_m,
            orientation: UnitQuaternion::identity(),
            local_inertia_kg_m2,
        })
    }

    pub fn cuboid(
        name: impl Into<Cow<'static, str>>,
        mass_kg: f64,
        size_m: impl Into<Vector3<f64>>,
        position_m: impl Into<Vector3<f64>>,
    ) -> Result<Self, MassPropertiesError> {
        Self::new(
            name,
            mass_kg,
            Shape::Cuboid {
                size_m: size_m.into(),
            },
            position_m,
        )
    }

    pub fn with_pose(
        mut self,
        position_m: Vector3<f64>,
        orientation: UnitQuaternion<f64>,
    ) -> Result<Self, MassPropertiesError> {
        if !position_m.iter().all(|value| value.is_finite())
            || (orientation.quaternion().norm_squared() - 1.0).abs() > 1e-12
            || !orientation.coords.iter().all(|value| value.is_finite())
        {
            return Err(MassPropertiesError::InvalidComponent {
                name: self.name.into_owned(),
                reason: "pose must have a finite position and a unit quaternion",
            });
        }
        self.position_m = position_m;
        self.orientation = orientation;
        Ok(self)
    }

    pub fn mass_kg(&self) -> f64 {
        self.mass_kg
    }

    pub fn shape(&self) -> Shape {
        self.shape
    }
}

#[derive(Debug, Clone)]
pub struct Assembly {
    primary: Component,
    attachments: Vec<Component>,
}

impl Assembly {
    pub fn new(primary: Component) -> Result<Self, MassPropertiesError> {
        if primary.position_m != Vector3::zeros() || primary.orientation.angle() != 0.0 {
            return Err(MassPropertiesError::InvalidComponent {
                name: primary.name.into_owned(),
                reason: "the primary component must have its center and axes at the assembly origin",
            });
        }
        Ok(Self {
            primary,
            attachments: Vec::new(),
        })
    }

    pub fn add_component(&mut self, component: Component) -> Result<(), MassPropertiesError> {
        if !(self.mass_kg() + component.mass_kg).is_finite() {
            return Err(MassPropertiesError::InvalidAssembly(
                "total mass must be finite",
            ));
        }
        self.attachments.push(component);
        Ok(())
    }

    pub fn mass_kg(&self) -> f64 {
        self.primary.mass_kg + self.attachments.iter().map(Component::mass_kg).sum::<f64>()
    }

    pub fn mass_properties(&self) -> Result<MassProperties, MassPropertiesError> {
        self.mass_properties_with(&[])
    }

    /// Include components whose poses or masses come from the current simulation tick.
    pub(crate) fn mass_properties_with(
        &self,
        additional: &[Component],
    ) -> Result<MassProperties, MassPropertiesError> {
        let components = std::iter::once(&self.primary)
            .chain(&self.attachments)
            .chain(additional);
        let (mass_kg, first_moment) = components
            .clone()
            .fold((0.0, Vector3::zeros()), |(mass, moment), part| {
                (mass + part.mass_kg, moment + part.mass_kg * part.position_m)
            });
        if mass_kg <= 0.0 || !mass_kg.is_finite() {
            return Err(MassPropertiesError::InvalidAssembly(
                "total mass must be finite and positive",
            ));
        }

        let center_of_mass_m = first_moment / mass_kg;
        let mut inertia_kg_m2 = Matrix3::zeros();
        for part in components.filter(|part| part.mass_kg > 0.0) {
            let rotation = part.orientation.to_rotation_matrix();
            let rotation = rotation.matrix();
            let offset = part.position_m - center_of_mass_m;
            let rotated = rotation * part.local_inertia_kg_m2 * rotation.transpose();
            let shift = offset.norm_squared() * Matrix3::identity() - offset * offset.transpose();
            inertia_kg_m2 += rotated + part.mass_kg * shift;
        }
        if !center_of_mass_m
            .iter()
            .chain(inertia_kg_m2.iter())
            .all(|value| value.is_finite())
        {
            return Err(MassPropertiesError::InvalidAssembly(
                "combined mass properties must be finite",
            ));
        }
        Ok(MassProperties {
            mass_kg,
            center_of_mass_m,
            inertia_kg_m2,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(actual: Matrix3<f64>, expected: Matrix3<f64>) {
        assert!(
            (actual - expected).amax() < 1e-10,
            "expected {expected:?}, got {actual:?}"
        );
    }

    #[test]
    fn primitive_inertias_match_analytical_values() {
        let cuboid = Component::cuboid("box", 12.0, [2.0, 3.0, 4.0], [0.0; 3]).unwrap();
        let sphere =
            Component::new("sphere", 5.0, Shape::Sphere { radius_m: 2.0 }, [0.0; 3]).unwrap();
        let cylinder = Component::new(
            "cylinder",
            12.0,
            Shape::Cylinder {
                radius_m: 2.0,
                height_m: 3.0,
            },
            [0.0; 3],
        )
        .unwrap();
        for (part, diagonal) in [
            (cuboid, [25.0, 20.0, 13.0]),
            (sphere, [8.0, 8.0, 8.0]),
            (cylinder, [21.0, 21.0, 24.0]),
        ] {
            let result = Assembly::new(part).unwrap().mass_properties().unwrap();
            assert_close(
                result.inertia_kg_m2,
                Matrix3::from_diagonal(&diagonal.into()),
            );
        }
    }

    #[test]
    fn adding_battery_updates_all_properties() {
        let structure = Component::cuboid("structure", 10.0, [1.0, 5.0, 1.0], [0.0; 3]).unwrap();
        let mut vehicle = Assembly::new(structure).unwrap();
        vehicle
            .add_component(
                Component::cuboid("battery", 1.0, [1.0, 2.0, 1.0], [1.0, 0.0, 0.0]).unwrap(),
            )
            .unwrap();
        let properties = vehicle.mass_properties().unwrap();
        assert_eq!(properties.mass_kg, 11.0);
        assert_eq!(
            properties.center_of_mass_m,
            Vector3::new(1.0 / 11.0, 0.0, 0.0)
        );
        assert_close(
            properties.inertia_kg_m2,
            Matrix3::from_diagonal(&Vector3::new(
                265.0 / 12.0,
                22.0 / 12.0 + 10.0 / 11.0,
                265.0 / 12.0 + 10.0 / 11.0,
            )),
        );
    }

    #[test]
    fn rotates_local_tensor_into_primary_axes() {
        let origin = Component::new("origin", 0.0, Shape::PointMass, [0.0; 3]).unwrap();
        let mut assembly = Assembly::new(origin).unwrap();
        let rotation =
            UnitQuaternion::from_axis_angle(&Vector3::z_axis(), std::f64::consts::FRAC_PI_4);
        let cuboid = Component::cuboid("box", 12.0, [2.0, 3.0, 4.0], [0.0; 3]).unwrap();
        assembly
            .add_component(cuboid.with_pose(Vector3::zeros(), rotation).unwrap())
            .unwrap();
        assert_close(
            assembly.mass_properties().unwrap().inertia_kg_m2,
            Matrix3::new(22.5, 2.5, 0.0, 2.5, 22.5, 0.0, 0.0, 0.0, 13.0),
        );
    }

    #[test]
    fn off_axis_point_mass_and_translation_invariance() {
        let mut assembly =
            Assembly::new(Component::new("origin", 0.0, Shape::PointMass, [0.0; 3]).unwrap())
                .unwrap();
        let part_a = Component::new("a", 2.0, Shape::PointMass, [1.0, 0.0, 2.0]).unwrap();
        let part_b = Component::new("b", 2.0, Shape::PointMass, [0.0; 3]).unwrap();
        assembly.add_component(part_a).unwrap();
        assembly.add_component(part_b).unwrap();
        let properties = assembly.mass_properties().unwrap();
        assert_close(
            properties.inertia_kg_m2,
            Matrix3::new(4.0, 0.0, -2.0, 0.0, 5.0, 0.0, -2.0, 0.0, 1.0),
        );

        let shift = Vector3::new(6.0, -3.0, 7.0);
        let mut shifted = assembly.clone();
        for part in &mut shifted.attachments {
            part.position_m += shift;
        }
        let shifted_properties = shifted.mass_properties().unwrap();
        assert_eq!(
            shifted_properties.center_of_mass_m,
            properties.center_of_mass_m + shift
        );
        assert_close(shifted_properties.inertia_kg_m2, properties.inertia_kg_m2);
    }

    #[test]
    fn validates_components_and_primary_frame() {
        for mass in [-1.0, f64::NAN, f64::INFINITY] {
            assert!(Component::new("bad mass", mass, Shape::PointMass, [0.0; 3]).is_err());
        }
        assert!(Component::cuboid("bad dimensions", 1.0, [0.0, 1.0, 1.0], [0.0; 3]).is_err());
        let nonsymmetric = Matrix3::new(1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0);
        let impossible = Matrix3::from_diagonal(&Vector3::new(1.0, 1.0, 3.0));
        for inertia_kg_m2 in [nonsymmetric, impossible, -Matrix3::identity()] {
            let custom = Shape::Custom { inertia_kg_m2 };
            assert!(Component::new("bad inertia", 1.0, custom, [0.0; 3]).is_err());
        }
        let offset =
            Component::new("offset origin", 1.0, Shape::PointMass, [1.0, 0.0, 0.0]).unwrap();
        assert!(Assembly::new(offset).is_err());
        let empty = Component::new("empty", 0.0, Shape::PointMass, [0.0; 3]).unwrap();
        assert!(Assembly::new(empty).unwrap().mass_properties().is_err());
    }
}
