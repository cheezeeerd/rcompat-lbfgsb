use crate::bounds::Bounds;
use crate::error::{OptimError, checked_finite};

#[derive(Debug, Clone)]
pub(crate) struct Scaling {
    fnscale: f64,
    parscale: Vec<f64>,
    user_bounds: Option<Bounds>,
}

impl Scaling {
    pub(crate) fn new(fnscale: f64, parscale: Vec<f64>) -> Self {
        Self {
            fnscale,
            parscale,
            user_bounds: None,
        }
    }

    pub(crate) fn with_user_bounds(mut self, bounds: Bounds) -> Self {
        self.user_bounds = Some(bounds);
        self
    }

    pub(crate) fn user_to_internal_par(&self, par: &[f64]) -> Result<Vec<f64>, OptimError> {
        par.iter()
            .zip(self.parscale.iter())
            .enumerate()
            .map(|(index, (&value, &scale))| {
                checked_finite(value / scale, "parameter scaling", Some(index))
            })
            .collect()
    }

    pub(crate) fn internal_to_user_par(&self, x: &[f64]) -> Result<Vec<f64>, OptimError> {
        let mut target = Vec::with_capacity(x.len());
        self.internal_to_user_par_into(x, &mut target)?;
        Ok(target)
    }

    pub(crate) fn internal_to_user_par_into(
        &self,
        x: &[f64],
        target: &mut Vec<f64>,
    ) -> Result<(), OptimError> {
        if x.len() != self.parscale.len() {
            return Err(OptimError::DimensionMismatch {
                name: "internal parameters",
                expected: self.parscale.len(),
                actual: x.len(),
            });
        }
        target.clear();
        target.reserve(x.len());
        for (index, (&value, &scale)) in x.iter().zip(&self.parscale).enumerate() {
            let mut user = checked_finite(value * scale, "parameter unscaling", Some(index))?;
            if let Some(bounds) = &self.user_bounds {
                // An exact scaled endpoint can round outside the original box.
                // Leave other trial points alone to preserve R's line search.
                let endpoint = user.clamp(bounds.lower[index], bounds.upper[index]);
                if user != endpoint && value == endpoint / scale {
                    user = endpoint;
                }
            }
            target.push(user);
        }
        Ok(())
    }

    /// A bounded difference can round outside the box when adding the step
    /// or converting back to user units. Leave line search points unchanged.
    pub(crate) fn probe_coordinate(&self, index: usize, value: f64) -> Result<f64, OptimError> {
        let user = checked_finite(
            value * self.parscale[index],
            "parameter unscaling",
            Some(index),
        )?;
        Ok(match &self.user_bounds {
            Some(bounds) => user.clamp(bounds.lower[index], bounds.upper[index]),
            None => user,
        })
    }

    pub(crate) fn user_value_to_internal(&self, value: f64) -> Result<f64, OptimError> {
        checked_finite(value / self.fnscale, "objective scaling", None)
    }

    pub(crate) fn internal_value_to_user(&self, value: f64) -> Result<f64, OptimError> {
        checked_finite(value * self.fnscale, "objective unscaling", None)
    }

    #[cfg(test)]
    pub(crate) fn user_gradient_to_internal(
        &self,
        gradient: &[f64],
    ) -> Result<Vec<f64>, OptimError> {
        self.user_gradient_to_internal_owned(gradient.to_vec())
    }

    pub(crate) fn user_gradient_to_internal_owned(
        &self,
        mut gradient: Vec<f64>,
    ) -> Result<Vec<f64>, OptimError> {
        if gradient.len() != self.parscale.len() {
            return Err(OptimError::InvalidGradient {
                index: None,
                value: None,
                reason: format!(
                    "expected length {}, got {}",
                    self.parscale.len(),
                    gradient.len()
                ),
            });
        }
        for (index, (value, &scale)) in gradient.iter_mut().zip(&self.parscale).enumerate() {
            if !value.is_finite() {
                return Err(OptimError::InvalidGradient {
                    index: Some(index),
                    value: Some(*value),
                    reason: "gradient entries must be finite".to_owned(),
                });
            }
            *value = checked_finite(
                scale_gradient(*value, scale, self.fnscale),
                "gradient scaling",
                Some(index),
            )?;
        }
        Ok(gradient)
    }

    pub(crate) fn scale_bounds(&self, bounds: &Bounds) -> Result<Bounds, OptimError> {
        let scale_side = |values: &[f64]| -> Result<Vec<f64>, OptimError> {
            values
                .iter()
                .zip(&self.parscale)
                .enumerate()
                .map(|(index, (&value, &scale))| {
                    let scaled = value / scale;
                    if value.is_finite() {
                        checked_finite(scaled, "bound scaling", Some(index))
                    } else {
                        Ok(scaled)
                    }
                })
                .collect()
        };
        let scaled = Bounds {
            lower: scale_side(&bounds.lower)?,
            upper: scale_side(&bounds.upper)?,
        };
        for index in 0..bounds.len() {
            if bounds.lower[index] < bounds.upper[index]
                && scaled.lower[index] == scaled.upper[index]
            {
                return Err(OptimError::InvalidBounds {
                    index: Some(index),
                    lower: Some(bounds.lower[index]),
                    upper: Some(bounds.upper[index]),
                    reason: "distinct bounds collapse under parameter scaling".to_owned(),
                });
            }
        }
        Ok(scaled)
    }
}

fn scale_gradient(value: f64, scale: f64, fnscale: f64) -> f64 {
    let product = value * scale;
    if fnscale.abs() == 1.0 || product.is_normal() || value == 0.0 {
        product / fnscale
    } else {
        extreme_gradient(value, scale, fnscale)
    }
}

/// The product overflowed or fell below the normal range. Dividing
/// first can also overflow or round a tiny gradient to zero. Keep the exact
/// ratio of the three finite, nonzero inputs until the final rounding.
#[cold]
fn extreme_gradient(value: f64, scale: f64, fnscale: f64) -> f64 {
    // Return a 53-bit integer and e such that |x| = integer * 2^(e - 52).
    fn parts(x: f64) -> (u128, i32) {
        let bits = x.abs().to_bits();
        let exponent = (bits >> 52) as i32;
        let fraction = bits & ((1 << 52) - 1);
        if exponent == 0 {
            let shift = 52 - fraction.ilog2();
            (u128::from(fraction) << shift, -1022 - shift as i32)
        } else {
            (u128::from(fraction | (1 << 52)), exponent - 1023)
        }
    }

    let (a, ae) = parts(value);
    let (b, be) = parts(scale);
    let (mut divisor, de) = parts(fnscale);
    let mut exponent = ae + be - de;
    let mut numerator = a * b;
    // Normalize the quotient to [2^52, 2^53) with at most one shift.
    if numerator < divisor << 52 {
        numerator <<= 1;
        exponent -= 1;
    } else if numerator >= divisor << 53 {
        divisor <<= 1;
        exponent += 1;
    }

    let sign = (value.to_bits() ^ fnscale.to_bits()) & (1 << 63);
    if exponent > 1023 {
        return f64::from_bits(sign | f64::INFINITY.to_bits());
    }
    if exponent < -1075 {
        return f64::from_bits(sign);
    }
    // Subnormal results have fewer significant bits. Even at the half-way
    // point below the smallest subnormal, both integers fit in 107 bits.
    if exponent < -1022 {
        divisor <<= -1022 - exponent;
        exponent = -1022;
    }
    let q = numerator / divisor;
    let twice_rem = 2 * (numerator % divisor);
    let round_up = twice_rem > divisor || (twice_rem == divisor && q % 2 == 1);
    // Including the implicit bit carries into the exponent on rounding.
    let magnitude = (((exponent + 1022) as u64) << 52) + q as u64 + u64::from(round_up);
    f64::from_bits(sign | magnitude)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn converts_parameters_both_ways() {
        let scaling = Scaling::new(1.0, vec![2.0, 4.0]);
        let internal = scaling.user_to_internal_par(&[8.0, -8.0]).unwrap();
        assert_eq!(internal, vec![4.0, -2.0]);
        assert_eq!(
            scaling.internal_to_user_par(&internal).unwrap(),
            vec![8.0, -8.0]
        );
    }

    #[test]
    fn scales_value_by_fnscale() {
        let scaling = Scaling::new(-2.0, vec![1.0]);
        assert_eq!(scaling.user_value_to_internal(6.0).unwrap(), -3.0);
        assert_eq!(scaling.internal_value_to_user(-3.0).unwrap(), 6.0);
    }

    #[test]
    fn scales_gradient_for_internal_coordinates() {
        let scaling = Scaling::new(2.0, vec![4.0]);
        let gradient = scaling.user_gradient_to_internal(&[3.0]).unwrap();
        assert_eq!(gradient, vec![6.0]);
    }

    #[test]
    fn scales_bounds() {
        let scaling = Scaling::new(1.0, vec![2.0]);
        let bounds = Bounds::new(vec![-4.0], vec![8.0]).unwrap();
        let scaled = scaling.scale_bounds(&bounds).unwrap();
        assert_eq!(scaled.lower, vec![-2.0]);
        assert_eq!(scaled.upper, vec![4.0]);
    }
}

#[cfg(test)]
mod numerical_tests {
    use super::*;

    #[test]
    fn extreme_gradient_rounds_once_at_the_range_limits() {
        let unit = f64::from_bits(1);
        assert_eq!(scale_gradient(f64::MAX, 1.5, -1.5), -f64::MAX);
        assert_eq!(scale_gradient(f64::MAX, 3.0, 2.0), f64::INFINITY);
        assert_eq!(scale_gradient(unit, 0.125, 0.25).to_bits(), 0);
        assert_eq!(scale_gradient(3.0 * unit, 0.125, 0.25), 2.0 * unit);
        let normal = f64::MIN_POSITIVE;
        assert_eq!(scale_gradient(2.0 * normal - unit, 0.25, 0.5), normal);
    }

    #[test]
    fn final_coordinate_and_value_conversions_reject_overflow() {
        let scaling = Scaling::new(2.0, vec![2.0]);
        assert!(matches!(
            scaling.internal_to_user_par(&[f64::MAX]),
            Err(OptimError::NumericalFailure {
                operation: "parameter unscaling",
                index: Some(0),
                ..
            })
        ));
        assert!(matches!(
            scaling.internal_value_to_user(f64::MAX),
            Err(OptimError::NumericalFailure {
                operation: "objective unscaling",
                index: None,
                ..
            })
        ));
    }

    #[test]
    fn scaling_rejects_distinct_bounds_that_round_to_the_same_coordinate() {
        let scaling = Scaling::new(1.0, vec![f64::MAX]);
        let bounds = Bounds::new(vec![f64::from_bits(1)], vec![f64::from_bits(2)]).unwrap();
        assert!(matches!(
            scaling.scale_bounds(&bounds),
            Err(OptimError::InvalidBounds { .. })
        ));
    }
}
