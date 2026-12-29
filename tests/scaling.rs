#![allow(missing_docs)]

use rcompat_lbfgsb::{Bounds, OptimControl, optim_lbfgsb, optim_lbfgsb_with_gradient};

#[test]
fn negative_fnscale_maximizes_user_objective() {
    let mut control = OptimControl::default_for_dimension(1);
    control.fnscale = -1.0;

    let result = optim_lbfgsb(
        vec![0.0],
        Bounds::new(vec![-10.0], vec![10.0]).unwrap(),
        |p| -(p[0] - 3.0).powi(2),
        control,
    )
    .unwrap();

    assert!(result.is_success(), "{}", result.message);
    assert!((result.par[0] - 3.0).abs() < 1e-5);
    assert!(result.value.abs() < 1e-10);
}

#[test]
fn parscale_keeps_result_in_user_scale() {
    let mut control = OptimControl::default_for_dimension(1);
    control.parscale = vec![2.0];

    let result = optim_lbfgsb_with_gradient(
        vec![0.0],
        Bounds::new(vec![-10.0], vec![10.0]).unwrap(),
        |p| (p[0] - 4.0).powi(2),
        |p| vec![2.0 * (p[0] - 4.0)],
        control,
    )
    .unwrap();

    assert!(result.is_success(), "{}", result.message);
    assert!((result.par[0] - 4.0).abs() < 1e-8);
    assert!(result.value.abs() < 1e-12);
}

#[test]
fn invalid_fnscale_is_reported() {
    let mut control = OptimControl::default_for_dimension(1);
    control.fnscale = 0.0;

    let error =
        optim_lbfgsb(vec![0.0], Bounds::unbounded(1), |p| p[0] * p[0], control).unwrap_err();

    assert!(error.to_string().contains("fnscale"));
}

#[test]
fn unscaling_a_fixed_parameter_keeps_both_callbacks_and_the_result_in_bounds() {
    // (7 / 0.3) * 0.3 rounds to the next float above 7.
    let mut control = OptimControl::default_for_dimension(1);
    control.parscale[0] = 0.3;
    let mut objective_x = Vec::new();
    let mut gradient_x = Vec::new();
    let result = optim_lbfgsb_with_gradient(
        vec![8.0],
        Bounds::new(vec![7.0], vec![7.0]).unwrap(),
        |x| {
            objective_x.push(x[0]);
            -x[0]
        },
        |x| {
            gradient_x.push(x[0]);
            vec![-1.0]
        },
        control,
    )
    .unwrap();

    assert_eq!(objective_x, [7.0]);
    assert_eq!(gradient_x, [7.0]);
    assert_eq!(result.par, [7.0]);
    assert_eq!(result.value, -7.0);
}

#[test]
fn numerical_gradient_probes_stay_inside_the_original_bounds() {
    let mut control = OptimControl::default_for_dimension(1);
    control.parscale[0] = 0.3;
    control.ndeps[0] = 100.0;
    let bounds = Bounds::new(vec![-7.0], vec![7.0]).unwrap();
    let mut probes = Vec::new();
    let result = optim_lbfgsb(
        vec![0.0],
        bounds,
        |x| {
            probes.push(x[0]);
            -(49.0 - x[0] * x[0]).sqrt()
        },
        control,
    )
    .unwrap();

    assert_eq!(probes, [0.0, 7.0, -7.0]);
    assert!(result.is_success());
    assert_eq!(result.value, -7.0);
}

#[test]
fn large_gradient_can_be_finite_after_both_scales() {
    for (fnscale, optimum) in [(1e308, 0.0), (-1e308, 1.0)] {
        let mut control = OptimControl::default_for_dimension(1);
        control.parscale[0] = 10.0;
        control.fnscale = fnscale;
        let result = optim_lbfgsb_with_gradient(
            vec![0.5],
            Bounds::new(vec![0.0], vec![1.0]).unwrap(),
            |p| 1e308 * p[0],
            |_| vec![1e308],
            control,
        )
        .unwrap();
        assert!(result.is_success());
        assert_eq!(result.par, [optimum]);
    }
}

#[test]
fn tiny_product_does_not_imply_a_stationary_point() {
    // f(t) = 7/16 + t^2/2 in internal units. At t = 1/2 the intermediate
    // product is half the smallest subnormal, but the scaled slope is 1/2.
    let scale = 2.0_f64.powi(-535);
    let unit = f64::from_bits(1);
    let mut control = OptimControl::default_for_dimension(1);
    control.parscale[0] = scale;
    control.fnscale = unit;
    let result = optim_lbfgsb_with_gradient(
        vec![scale / 2.0],
        Bounds::new(vec![0.0], vec![scale]).unwrap(),
        |p| unit * (7.0 / 16.0 + 0.5 * (p[0] / scale).powi(2)),
        |p| vec![(unit / scale) * (p[0] / scale)],
        control,
    )
    .unwrap();
    assert!(result.is_success());
    assert_eq!(result.par, [0.0]);
    assert_eq!(result.value, 0.0);
}
