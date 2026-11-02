//! ★ THE SELF-CHECK'S REFUSED CONTROL (the move to Bevy 0.20, UP3 item 11; ruling B175; the migration design §4.6): the
//! client's GPU self-check creates the recipe's module and pipelines inside a validation error scope, so a module the
//! device refuses is a verdict — REFUSED, the CPU path of the same source — never a crash. This control hands the check
//! the REAL module (it must pass) and two CUT ones (they must be refused, and the process must run on): one cut at half
//! on a word boundary with the magic word kept, one with an instruction word corrupted — `make_spirv` panics before any
//! scope on a length that is not a multiple of four or a missing magic word, which would read as a red scope for a
//! reason that is not the scope.
//!
//! GPU-REQUIRED AND LOCAL, like `gpu_no_drift`: it is not in `just gate`; run it with
//! `cargo test --release -p vd-bins --features render --test gpu_self_check_refused -- --nocapture`.

#![cfg(feature = "render")]

use vd_client_render::gpu_check::{RECIPE_SPV_BYTES, run_with};
use vd_client_render::wgpu;
use vd_terrain::home::home_planet;

/// A minimal executor for the two async calls of device creation: poll with a no-op waker.
fn block_on<F: std::future::Future>(future: F) -> F::Output {
    let mut future = std::pin::pin!(future);
    let waker = std::task::Waker::noop();
    let mut cx = std::task::Context::from_waker(waker);
    loop {
        if let std::task::Poll::Ready(v) = future.as_mut().poll(&mut cx) {
            return v;
        }
        std::thread::yield_now();
    }
}

/// The card this machine offers, with 64-bit integers.
fn device() -> (wgpu::Device, wgpu::Queue) {
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::default());
    let adapter = block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        ..Default::default()
    }))
    .expect("this control requires a working GPU adapter");
    let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("gpu_self_check_refused"),
        required_features: wgpu::Features::SHADER_INT64,
        required_limits: adapter.limits(),
        ..Default::default()
    }))
    .expect("a device with 64-bit integers");
    (device, queue)
}

#[test]
fn the_real_module_passes_and_a_cut_module_is_refused_not_a_crash() {
    let (device, queue) = device();
    let body = home_planet();
    let real = run_with(&device, &queue, &body, RECIPE_SPV_BYTES);
    assert_eq!(
        (real.refused, real.trusted()),
        (false, true),
        "the real module: {real:?}"
    );
    let half = &RECIPE_SPV_BYTES[..(RECIPE_SPV_BYTES.len() / 2) & !3];
    let mut corrupted = RECIPE_SPV_BYTES.to_vec();
    let mid = (corrupted.len() / 3) & !3;
    corrupted[mid..mid + 4].copy_from_slice(&0xFFFF_0001u32.to_le_bytes());
    for (name, bytes) in [
        ("cut at half", half),
        ("one word corrupted", &corrupted[..]),
    ] {
        let check = run_with(&device, &queue, &body, bytes);
        eprintln!("gpu_self_check_refused: {name}: {check:?}");
        assert_eq!(
            (check.refused, check.trusted()),
            (true, false),
            "{name}: {check:?}"
        );
    }
}
