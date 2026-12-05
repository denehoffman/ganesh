//! Automatic differentiation of a two-parameter objective.
//!
//! You can run the point fit with `cargo run --example autodiff`. Adding `--features certified`
//! also evaluates the objective and its partial derivatives over a box using maryada.
//! [`num-dual` 0.16](https://crates.io/crates/num-dual/0.16.0) and ganesh both use nalgebra 0.35,
//! so the adapter can pass nalgebra vectors directly and wrap the returned derivatives.
//!
//! The model is f(x, y) = (x - 1)² + 4(y - x²)². The square operation is supplied by the
//! evaluation type so maryada can use interval squaring even when an interval crosses zero.

use ganesh::{
    algorithms::gradient::TrustRegion,
    traits::{Algorithm, CostFunction, Gradient, GradientHessian, ValueGradientHessian},
    Matrix, NalgebraProvider, Vector,
};
use nalgebra::DVector;
use num_dual::{gradient, hessian, DualNum};
use std::{
    convert::Infallible,
    ops::{Add, Mul, Sub},
};

fn model<T>([x, y]: [T; 2], square: impl Fn(T) -> T) -> T
where
    T: Clone + Add<Output = T> + Sub<Output = T> + Sub<f64, Output = T> + Mul<f64, Output = T>,
{
    square(x.clone() - 1.0) + square(y - square(x)) * 4.0
}

fn point_model<T: DualNum<Primitive = f64>>(x: &DVector<T>) -> T {
    model([x[0].clone(), x[1].clone()], |value| value.powi(2))
}

struct AutoDiff;

impl CostFunction for AutoDiff {
    fn evaluate(&self, x: &Vector, _: &()) -> Result<f64, Infallible> {
        Ok(point_model(x.as_storage()))
    }
}

impl Gradient for AutoDiff {
    fn gradient(&self, x: &Vector, args: &()) -> Result<Vector, Infallible> {
        self.evaluate_with_gradient(x, args)
            .map(|(_, gradient)| gradient)
    }

    fn hessian(&self, x: &Vector, args: &()) -> Result<Matrix, Infallible> {
        self.evaluate_with_gradient_and_hessian(x, args)
            .map(|(_, _, hessian)| hessian)
    }

    fn evaluate_with_gradient(&self, x: &Vector, _: &()) -> Result<(f64, Vector), Infallible> {
        let (value, gradient) = gradient(|dual| point_model(&dual), x.as_storage());
        Ok((value, Vector::from_storage(gradient)))
    }

    fn gradient_with_hessian(
        &self,
        x: &Vector,
        args: &(),
    ) -> Result<GradientHessian<f64, NalgebraProvider>, Infallible> {
        self.evaluate_with_gradient_and_hessian(x, args)
            .map(|(_, gradient, hessian)| (gradient, hessian))
    }

    fn evaluate_with_gradient_and_hessian(
        &self,
        x: &Vector,
        _: &(),
    ) -> Result<ValueGradientHessian<f64, NalgebraProvider>, Infallible> {
        let (value, gradient, hessian) = hessian(|dual| point_model(&dual), x.as_storage());
        Ok((
            value,
            Vector::from_storage(gradient),
            Matrix::from_storage(hessian),
        ))
    }
}

#[cfg(feature = "certified")]
fn interval_partials(domain: [maryada::Interval; 2]) -> [Option<maryada::Interval>; 2] {
    use maryada::IntervalDual;

    std::array::from_fn(|axis| {
        let seeded = std::array::from_fn(|index| {
            if index == axis {
                IntervalDual::variable(domain[index])
            } else {
                IntervalDual::constant(domain[index])
            }
        });
        model(seeded, IntervalDual::sqr).derivative
    })
}

#[cfg(feature = "certified")]
fn certified_example() -> Result<(), Box<dyn std::error::Error>> {
    use ganesh::{
        algorithms::global::{CertifiedConfig, CertifiedMinimizer},
        core::{Callbacks, MaxSteps},
        traits::StopReason,
    };
    use maryada::{EnclosureOps, Interval, IntervalOps};

    let domain = [(-2.0, 2.0); 2];
    let bounds = domain.map(|(lower, upper)| Interval::new(lower, upper));
    let [dx, dy] =
        interval_partials(bounds).map(|partial| partial.expect("polynomial partial derivative"));
    println!(
        "Over {} × {}, df/dx ∈ {dx} and df/dy ∈ {dy}",
        bounds[0], bounds[1]
    );

    let objective =
        |x: &[Interval], _: &()| Ok::<_, Infallible>(model([x[0], x[1]], Interval::sqr));
    let fit = CertifiedMinimizer::default().process(
        &objective,
        &(),
        (),
        CertifiedConfig::new(&domain, 1e-8)?,
        Callbacks::empty().with_terminator(MaxSteps(256)),
    )?;
    assert_eq!(fit.message.stop_reason(), Some(StopReason::Converged));
    let minimum = fit.progress.minimum.expect("certified minimum enclosure");
    assert!(minimum.contains(0.0) && minimum.wid() <= 1e-8);
    println!("Certified minimum enclosure {minimum}");
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let probe = [0.5, -0.25].into();
    let (value, gradient, hessian) = AutoDiff.evaluate_with_gradient_and_hessian(&probe, &())?;
    println!(
        "At (0.5, -0.25), f = {value} and the gradient is {:?}",
        gradient.to_vec()
    );
    println!("Hessian{}", hessian.as_storage());

    let fit = TrustRegion::default().process_default(&AutoDiff, &(), [-1.2, 1.0])?;
    assert!(fit.fx < 1e-10);
    println!(
        "Trust-region minimum {:.4e} at {:?}",
        fit.fx,
        fit.x.to_vec()
    );

    #[cfg(feature = "certified")]
    certified_example()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ganesh::traits::Objective;

    #[test]
    fn point_derivatives_match_the_closed_form_and_finite_differences() {
        let probe = [0.5, -0.25].into();
        let (value, gradient, hessian) = AutoDiff
            .evaluate_with_gradient_and_hessian(&probe, &())
            .unwrap();
        assert_eq!(value, 1.25);
        assert_eq!(gradient, [3.0, -4.0].into());
        assert_eq!(hessian, Matrix::from_vec(2, 2, vec![18.0, -8.0, -8.0, 8.0]));
        assert_eq!(
            AutoDiff.evaluate_with_gradient(&probe, &()).unwrap(),
            (value, gradient.clone())
        );

        let numeric = Objective::new(|x: &Vector, _: &()| point_model(x.as_storage()));
        let (fd_gradient, fd_hessian) = numeric.gradient_with_hessian(&probe, &()).unwrap();
        for row in 0..2 {
            assert!((gradient.get(row) - fd_gradient.get(row)).abs() < 1e-7);
            for column in 0..2 {
                assert!((hessian.get(row, column) - fd_hessian.get(row, column)).abs() < 2e-4);
            }
        }
    }

    #[cfg(feature = "certified")]
    #[test]
    fn interval_partials_enclose_point_derivatives() {
        use maryada::{EnclosureOps, Interval, IntervalOps};

        let partials = interval_partials([Interval::new(0.25, 0.75), Interval::new(-0.5, 0.25)]);
        let intervals = partials.map(|partial| partial.expect("polynomial partial derivative"));
        for x in [0.25, 0.5, 0.75] {
            for y in [-0.5, -0.125, 0.25] {
                let point = AutoDiff.gradient(&[x, y].into(), &()).unwrap();
                for (index, interval) in intervals.iter().enumerate() {
                    assert!(interval.contains(point.get(index)));
                }
            }
        }
    }
}
