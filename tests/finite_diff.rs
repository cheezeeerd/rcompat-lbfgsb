#![allow(missing_docs)]

use rcompat_lbfgsb::{Bounds, OptimControl, optim_lbfgsb};

#[test]
fn no_gradient_path_uses_finite_difference_counts() {
    let result = optim_lbfgsb(
        vec![0.0],
        Bounds::new(vec![-10.0], vec![10.0]).unwrap(),
        |p| (p[0] - 2.0).powi(2),
        OptimControl::default_for_dimension(1),
    )
    .unwrap();

    assert!(result.is_success(), "{}", result.message);
    assert!(result.gradient_count() > 0);
    assert_eq!(result.function_count(), result.gradient_count());
}

#[test]
fn ndeps_controls_scaled_finite_difference_path() {
    let mut control = OptimControl::default_for_dimension(1);
    control.ndeps = vec![1e-4];

    let result = optim_lbfgsb(
        vec![6.0],
        Bounds::new(vec![-10.0], vec![10.0]).unwrap(),
        |p| (p[0] + 1.0).powi(2),
        control,
    )
    .unwrap();

    assert!(result.is_success(), "{}", result.message);
    assert!((result.par[0] + 1.0).abs() < 1e-4);
}

#[test]
fn probes_stay_inside_bounds_when_the_step_crosses_zero() {
    // -0.0008 + (0.0001 - -0.0008) rounds above the upper bound.
    for (start, lower, upper) in [(-0.0008, -1.0, 0.0001), (0.0008, -0.0001, 1.0)] {
        let mut probes = Vec::new();
        let result = optim_lbfgsb(
            vec![start],
            Bounds::new(vec![lower], vec![upper]).unwrap(),
            |p| {
                probes.push(p[0]);
                if (lower..=upper).contains(&p[0]) {
                    0.0
                } else {
                    f64::NAN
                }
            },
            OptimControl::default_for_dimension(1),
        )
        .unwrap();

        assert!(result.is_success(), "{}", result.message);
        assert_eq!(
            probes,
            [
                start,
                (start + 0.001).min(upper),
                (start - 0.001).max(lower)
            ]
        );
    }
}

#[test]
fn probe_that_unscales_to_the_exact_boundary_is_preserved() {
    // 25000.0 * 1e-5 is exactly 0.25, even though 0.25 / 1e-5 rounds down.
    let mut control = OptimControl::default_for_dimension(1);
    control.parscale[0] = 1e-5;
    control.ndeps[0] = 4e4;
    let mut probes = Vec::new();
    optim_lbfgsb(
        vec![-0.1],
        Bounds::new(vec![-1.0], vec![0.25]).unwrap(),
        |p| {
            probes.push(p[0]);
            0.0
        },
        control,
    )
    .unwrap();

    assert_eq!(probes[1], 0.25);
}

#[test]
fn distinct_scaled_probes_can_be_the_same_user_parameter() {
    for sign in [1.0, -1.0] {
        let start = sign * 16.0_f64;
        let end = sign * (16.0 + 16e-12);
        let bounds = Bounds::new(vec![start.min(end)], vec![start.max(end)]).unwrap();
        let mut control = OptimControl::default_for_dimension(1);
        control.parscale[0] = 1e-12;
        let mut calls = Vec::new();
        let objective = |p: &[f64]| sign * (end - p[0]) / 1e-12;

        // 16e12 + 0.001 differs from 16e12, but both unscale to 16.
        let error = optim_lbfgsb(
            vec![start],
            bounds.clone(),
            |p| {
                calls.push(p[0]);
                objective(p)
            },
            control.clone(),
        )
        .unwrap_err();
        assert!(matches!(error, rcompat_lbfgsb::OptimError::InvalidControl {
            field: "ndeps", ref reason
        } if reason.contains("cannot perturb coordinate 0")));
        assert_eq!(calls, [start]);

        control.ndeps[0] = 1.0;
        let wide = optim_lbfgsb(vec![start], bounds, objective, control).unwrap();
        assert!(wide.is_success());
        assert_eq!(wide.par, [end]);
    }
}

#[test]
fn restores_each_user_coordinate_before_probing_the_next() {
    let mut control = OptimControl::default_for_dimension(3);
    control.parscale = vec![2.0, 0.5, 4.0];
    control.ndeps = vec![0.125; 3];
    let bounds = Bounds::new(vec![0.0, 0.0, -4.0], vec![8.0, 2.0, 0.0]).unwrap();
    let mut calls = Vec::new();
    optim_lbfgsb(
        vec![4.0, 1.0, -4.0],
        bounds,
        |p| {
            calls.push(p.to_vec());
            0.0
        },
        control,
    )
    .unwrap();
    assert_eq!(
        calls,
        [
            [4.0, 1.0, -4.0],
            [4.25, 1.0, -4.0],
            [3.75, 1.0, -4.0],
            [4.0, 1.0625, -4.0],
            [4.0, 0.9375, -4.0],
            [4.0, 1.0, -3.5],
            [4.0, 1.0, -4.0],
        ]
    );
}
