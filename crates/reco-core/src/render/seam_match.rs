//! Seam color matching.
//!
//! The two cameras rarely agree on brightness and saturation where
//! their pictures meet: auto-exposure differs, and both lenses darken
//! toward their edges (vignetting), which is exactly where the overlap
//! is. This module measures the difference along the seam and evens it
//! out near the seam only, so each camera keeps its own look away from
//! it.
//!
//! How it works:
//! 1. [`Seam::match_samples`](crate::projection::seam::Seam::match_samples)
//!    picks points spread across the seam on every seam row, as pixels
//!    of both cameras.
//! 2. A small render pass ([`SeamMatchGpu`]) samples both camera
//!    textures at those points through the stitch shader's own
//!    `sample_yuv` (every input format and flip), into a
//!    `MATCH_SAMPLES x 2*SEAM_ROWS` float texture that is read back
//!    without stalling the frame (except the very first measurement).
//! 3. [`SeamMatchEstimator`] turns that into a luma and chroma ratio per
//!    row (median over the row's samples, so a player crossing the seam
//!    or parallax does not skew it), fills and smooths rows, and eases
//!    toward new measurements over time.
//! 4. The stitch shader scales each camera's luma and chroma halfway
//!    toward the other, fully at the seam and fading to nothing at
//!    [`SeamMatchConfig::reach_degrees`] from it.

use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};

use crate::gpu::GpuContext;
use crate::projection::seam::SEAM_ROWS;

/// Sample points per seam row, per camera.
pub(crate) const MATCH_SAMPLES: usize = 16;
/// How far either side of the seam the samples spread (radians).
pub(crate) const MATCH_SPREAD: f32 = 0.105; // 6 degrees
/// Frames between measurements once an estimate exists.
const MEASURE_INTERVAL: u32 = 10;
/// Weight of a new measurement against the running estimate.
const EASE: f32 = 0.25;
/// Largest correction either way (log ratio): a factor of 2.
const MAX_LOG_RATIO: f32 = std::f32::consts::LN_2;
/// Darker than this (luma) the ratio is mostly noise.
const MIN_LUMA: f32 = 0.03;
/// Less colorful than this (chroma magnitude) the ratio is mostly noise.
const MIN_CHROMA: f32 = 0.01;
/// Rows each side averaged when smoothing along the seam.
const SMOOTH_ROWS: usize = 2;

/// Seam color matching settings.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct SeamMatchConfig {
    /// How far from the seam, in degrees of yaw, the correction reaches
    /// before it has faded out. Must be positive and finite.
    pub reach_degrees: f32,
}

impl SeamMatchConfig {
    /// Validate the settings.
    ///
    /// # Errors
    /// Returns a description when `reach_degrees` is not a positive,
    /// finite number.
    pub fn validate(&self) -> Result<(), String> {
        if !(self.reach_degrees.is_finite() && self.reach_degrees > 0.0) {
            return Err(format!(
                "seam match reach must be a positive number of degrees, got {}",
                self.reach_degrees
            ));
        }
        Ok(())
    }
}

/// Per-row `(luma, chroma)` gains for each camera.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct SeamGains {
    /// Left camera gains per seam row.
    pub left: [[f32; 2]; SEAM_ROWS],
    /// Right camera gains per seam row.
    pub right: [[f32; 2]; SEAM_ROWS],
}

/// Turns sampled colors into per-row gains and eases them over time.
#[derive(Debug, Clone, Default)]
pub(crate) struct SeamMatchEstimator {
    /// Running `ln(left / right)` for `(luma, chroma)` per row.
    log_ratio: Option<Vec<[f32; 2]>>,
}

impl SeamMatchEstimator {
    /// Whether any measurement has been taken in yet.
    pub fn has_estimate(&self) -> bool {
        self.log_ratio.is_some()
    }

    /// Forget the estimate (the seam moved: new sample points).
    pub fn reset(&mut self) {
        self.log_ratio = None;
    }

    /// Take in one measurement: `texels` are RGBA (`a` = 1 where the
    /// sample is valid), `MATCH_SAMPLES` per row, the left camera's
    /// `SEAM_ROWS` rows then the right camera's. Returns false (and
    /// keeps the old estimate) when no row had usable samples.
    pub fn update(&mut self, texels: &[[f32; 4]]) -> bool {
        let Some(measured) = measure_rows(texels) else {
            return false;
        };
        match &mut self.log_ratio {
            None => self.log_ratio = Some(measured),
            Some(old) => {
                for (o, m) in old.iter_mut().zip(&measured) {
                    o[0] += EASE * (m[0] - o[0]);
                    o[1] += EASE * (m[1] - o[1]);
                }
            }
        }
        true
    }

    /// Gains that move both cameras halfway toward each other.
    pub fn gains(&self) -> Option<SeamGains> {
        let ratio = self.log_ratio.as_ref()?;
        let mut g = SeamGains {
            left: [[1.0; 2]; SEAM_ROWS],
            right: [[1.0; 2]; SEAM_ROWS],
        };
        for (row, r) in ratio.iter().enumerate() {
            for (c, v) in r.iter().enumerate() {
                let half = 0.5 * v.clamp(-MAX_LOG_RATIO, MAX_LOG_RATIO);
                g.left[row][c] = (-half).exp();
                g.right[row][c] = half.exp();
            }
        }
        Some(g)
    }
}

/// BT.709 luma and chroma magnitude of an sRGB-domain color.
fn luma_chroma(c: &[f32; 4]) -> (f32, f32) {
    let y = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
    let u = -0.1146 * c[0] - 0.3854 * c[1] + 0.5 * c[2];
    let v = 0.5 * c[0] - 0.4542 * c[1] - 0.0458 * c[2];
    (y, (u * u + v * v).sqrt())
}

fn median(v: &mut [f32]) -> f32 {
    v.sort_by(f32::total_cmp);
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        0.5 * (v[n / 2 - 1] + v[n / 2])
    }
}

/// `ln(left / right)` for `(luma, chroma)` per row, rows without data
/// filled from their neighbors and the whole smoothed along the seam.
/// `None` when no row had enough valid samples.
fn measure_rows(texels: &[[f32; 4]]) -> Option<Vec<[f32; 2]>> {
    if texels.len() != 2 * SEAM_ROWS * MATCH_SAMPLES {
        return None;
    }
    let (left, right) = texels.split_at(SEAM_ROWS * MATCH_SAMPLES);
    let mut rows: Vec<Option<[f32; 2]>> = vec![None; SEAM_ROWS];
    let (mut ly, mut lc) = (Vec::new(), Vec::new());
    for (row, slot) in rows.iter_mut().enumerate() {
        ly.clear();
        lc.clear();
        let span = row * MATCH_SAMPLES..(row + 1) * MATCH_SAMPLES;
        for (l, r) in left[span.clone()].iter().zip(&right[span]) {
            if l[3] < 0.5 || r[3] < 0.5 {
                continue;
            }
            let ((yl, cl), (yr, cr)) = (luma_chroma(l), luma_chroma(r));
            if yl > MIN_LUMA && yr > MIN_LUMA {
                ly.push((yl / yr).ln());
            }
            if cl > MIN_CHROMA && cr > MIN_CHROMA {
                lc.push((cl / cr).ln());
            }
        }
        // Half the row must be usable, so a few odd samples cannot
        // decide it.
        if ly.len() * 2 >= MATCH_SAMPLES {
            let chroma = if lc.len() * 2 >= MATCH_SAMPLES {
                median(&mut lc)
            } else {
                0.0
            };
            *slot = Some([median(&mut ly), chroma]);
        }
    }
    if rows.iter().all(Option::is_none) {
        return None;
    }

    // Fill gaps from the nearest measured rows (linear between, held
    // past the ends).
    let known: Vec<usize> = (0..SEAM_ROWS).filter(|&i| rows[i].is_some()).collect();
    let filled: Vec<[f32; 2]> = (0..SEAM_ROWS)
        .map(|i| {
            if let Some(v) = rows[i] {
                return v;
            }
            let after = known.iter().copied().find(|&k| k > i);
            let before = known.iter().copied().rev().find(|&k| k < i);
            match (before, after) {
                (Some(b), Some(a)) => {
                    let (vb, va) = (rows[b].unwrap_or_default(), rows[a].unwrap_or_default());
                    let t = (i - b) as f32 / (a - b) as f32;
                    [vb[0] + (va[0] - vb[0]) * t, vb[1] + (va[1] - vb[1]) * t]
                }
                (Some(k), None) | (None, Some(k)) => rows[k].unwrap_or_default(),
                (None, None) => [0.0; 2],
            }
        })
        .collect();

    // Box-smooth along the seam.
    Some(
        (0..SEAM_ROWS)
            .map(|i| {
                let lo = i.saturating_sub(SMOOTH_ROWS);
                let hi = (i + SMOOTH_ROWS).min(SEAM_ROWS - 1);
                let n = (hi - lo + 1) as f32;
                let sum = filled[lo..=hi]
                    .iter()
                    .fold([0.0; 2], |a, v| [a[0] + v[0], a[1] + v[1]]);
                [sum[0] / n, sum[1] / n]
            })
            .collect(),
    )
}

/// Readback states.
const IDLE: u8 = 0;
const PENDING: u8 = 1;
const READY: u8 = 2;
const FAILED: u8 = 3;

/// Bytes per texel of the measurement target (`Rgba32Float`).
const TEXEL_BYTES: u32 = 16;
/// Measurement target size: one texel per sample.
const TARGET_WIDTH: u32 = MATCH_SAMPLES as u32;
const TARGET_HEIGHT: u32 = 2 * SEAM_ROWS as u32;
const ROW_BYTES: u32 = TARGET_WIDTH * TEXEL_BYTES;
// Texture-to-buffer copies need 256-byte row alignment.
const _: () = assert!(ROW_BYTES.is_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT));

/// GPU side: the measurement pass and its readback.
pub(crate) struct SeamMatchGpu {
    pipeline: wgpu::RenderPipeline,
    samples_buffer: wgpu::Buffer,
    samples_bind_group: wgpu::BindGroup,
    target: wgpu::Texture,
    target_view: wgpu::TextureView,
    readback: wgpu::Buffer,
    state: Arc<AtomicU8>,
    /// Frames since the last measurement was started.
    frames_since: u32,
    /// The seam the sample points were made for.
    samples_key: Option<Vec<u64>>,
    /// The running estimate.
    pub estimator: SeamMatchEstimator,
}

impl SeamMatchGpu {
    /// Build the measurement pass on the stitch shader `shader`, with the
    /// stitch pipeline's texture and uniform layouts.
    pub fn new(
        device: &wgpu::Device,
        shader: &wgpu::ShaderModule,
        texture_layout: &wgpu::BindGroupLayout,
        uniform_layout: &wgpu::BindGroupLayout,
    ) -> Self {
        let samples_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("seam_match_samples_layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("seam_match_pipeline_layout"),
            bind_group_layouts: &[texture_layout, uniform_layout, &samples_layout],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("seam_match_pipeline"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: shader,
                entry_point: Some("vs_measure"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: shader,
                entry_point: Some("fs_measure"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba32Float,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        let samples_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("seam_match_samples"),
            size: (2 * SEAM_ROWS * MATCH_SAMPLES * 8) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let samples_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("seam_match_samples_bind_group"),
            layout: &samples_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: samples_buffer.as_entire_binding(),
            }],
        });
        let target = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("seam_match_target"),
            size: wgpu::Extent3d {
                width: TARGET_WIDTH,
                height: TARGET_HEIGHT,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let target_view = target.create_view(&wgpu::TextureViewDescriptor::default());
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("seam_match_readback"),
            size: (ROW_BYTES * TARGET_HEIGHT) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            pipeline,
            samples_buffer,
            samples_bind_group,
            target,
            target_view,
            readback,
            state: Arc::new(AtomicU8::new(IDLE)),
            frames_since: 0,
            samples_key: None,
            estimator: SeamMatchEstimator::default(),
        }
    }

    /// Use new sample points (from `Seam::match_samples`) when the seam
    /// they were made for (`key`) changed; the old estimate is dropped.
    /// Returns true when the points need computing (call
    /// [`Self::set_samples`]).
    pub fn needs_samples(&self, key: &[u64]) -> bool {
        self.samples_key.as_deref() != Some(key)
    }

    /// Upload sample points made for the seam `key`.
    pub fn set_samples(&mut self, gpu: &GpuContext, key: Vec<u64>, samples: &[[f32; 2]]) {
        gpu.queue
            .write_buffer(&self.samples_buffer, 0, bytemuck::cast_slice(samples));
        self.samples_key = Some(key);
        self.estimator.reset();
        self.frames_since = MEASURE_INTERVAL;
    }

    /// Drop the estimate so the next frame is measured afresh (and waits
    /// for it) instead of easing from the old one, e.g. after a seek.
    pub fn restart(&mut self) {
        self.estimator.reset();
        self.frames_since = MEASURE_INTERVAL;
    }

    /// Take in a finished readback, if any. Never blocks.
    fn collect(&mut self) {
        match self.state.load(Ordering::Acquire) {
            READY => {
                let texels: Vec<[f32; 4]> = {
                    let data = self.readback.slice(..).get_mapped_range();
                    bytemuck::cast_slice::<u8, [f32; 4]>(&data).to_vec()
                };
                self.readback.unmap();
                self.estimator.update(&texels);
                self.state.store(IDLE, Ordering::Release);
            }
            FAILED => {
                log::warn!("Seam color match: readback failed");
                self.state.store(IDLE, Ordering::Release);
            }
            _ => {}
        }
    }

    /// Per frame: take in finished measurements and start a new one when
    /// due. `left`/`right` are the stitch pass's bind groups (textures,
    /// uniforms) for each camera. The first measurement waits for the
    /// GPU so the first frame is already matched.
    pub fn tick(
        &mut self,
        gpu: &GpuContext,
        left: (&wgpu::BindGroup, &wgpu::BindGroup),
        right: (&wgpu::BindGroup, &wgpu::BindGroup),
    ) {
        let _ = gpu.device.poll(wgpu::PollType::Poll);
        self.collect();
        self.frames_since = self.frames_since.saturating_add(1);
        let due = !self.estimator.has_estimate() || self.frames_since >= MEASURE_INTERVAL;
        if !due || self.state.load(Ordering::Acquire) != IDLE {
            return;
        }
        self.frames_since = 0;

        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("seam_match_measure"),
            });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("seam_match_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.target_view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(2, &self.samples_bind_group, &[]);
            let rows = SEAM_ROWS as f32;
            for (i, (textures, uniforms)) in [left, right].into_iter().enumerate() {
                pass.set_viewport(0.0, i as f32 * rows, TARGET_WIDTH as f32, rows, 0.0, 1.0);
                pass.set_bind_group(0, textures, &[]);
                pass.set_bind_group(1, uniforms, &[]);
                pass.draw(0..3, 0..1);
            }
        }
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &self.target,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &self.readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(ROW_BYTES),
                    rows_per_image: Some(TARGET_HEIGHT),
                },
            },
            wgpu::Extent3d {
                width: TARGET_WIDTH,
                height: TARGET_HEIGHT,
                depth_or_array_layers: 1,
            },
        );
        gpu.queue.submit(Some(encoder.finish()));

        self.state.store(PENDING, Ordering::Release);
        let state = Arc::clone(&self.state);
        self.readback
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |r| {
                state.store(if r.is_ok() { READY } else { FAILED }, Ordering::Release);
            });

        if !self.estimator.has_estimate() {
            let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());
            self.collect();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Texels where every left sample is `left` and every right one
    /// `right`, valid on all rows.
    fn uniform_texels(left: [f32; 3], right: [f32; 3]) -> Vec<[f32; 4]> {
        let n = SEAM_ROWS * MATCH_SAMPLES;
        let mut t = vec![[left[0], left[1], left[2], 1.0]; n];
        t.extend(vec![[right[0], right[1], right[2], 1.0]; n]);
        t
    }

    #[test]
    fn brighter_left_darkens_left_and_brightens_right() {
        let mut e = SeamMatchEstimator::default();
        assert!(e.update(&uniform_texels([0.6, 0.6, 0.8], [0.4, 0.4, 0.6])));
        let g = e.gains().unwrap();
        for row in 0..SEAM_ROWS {
            assert!(g.left[row][0] < 1.0 && g.right[row][0] > 1.0);
            // Halfway: both end at the same luma.
            let (yl, _) = luma_chroma(&[0.6, 0.6, 0.8, 1.0]);
            let (yr, _) = luma_chroma(&[0.4, 0.4, 0.6, 1.0]);
            assert!((yl * g.left[row][0] - yr * g.right[row][0]).abs() < 1e-4);
        }
    }

    #[test]
    fn matching_cameras_need_no_change() {
        let mut e = SeamMatchEstimator::default();
        assert!(e.update(&uniform_texels([0.5, 0.6, 0.7], [0.5, 0.6, 0.7])));
        let g = e.gains().unwrap();
        for row in 0..SEAM_ROWS {
            for c in 0..2 {
                assert!((g.left[row][c] - 1.0).abs() < 1e-5);
                assert!((g.right[row][c] - 1.0).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn outliers_do_not_move_a_row() {
        // A few samples on a player who is only in one camera's picture.
        let mut t = uniform_texels([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]);
        let right0 = SEAM_ROWS * MATCH_SAMPLES;
        for k in 0..3 {
            t[right0 + 10 * MATCH_SAMPLES + k] = [0.05, 0.05, 0.9, 1.0];
        }
        let mut e = SeamMatchEstimator::default();
        assert!(e.update(&t));
        let g = e.gains().unwrap();
        assert!((g.left[10][0] - 1.0).abs() < 1e-5);
    }

    #[test]
    fn rows_without_samples_take_their_neighbors() {
        let mut t = uniform_texels([0.6, 0.6, 0.6], [0.3, 0.3, 0.3]);
        // Rows 0-9 have no overlap.
        for row in 0..10 {
            for k in 0..MATCH_SAMPLES {
                t[row * MATCH_SAMPLES + k][3] = 0.0;
            }
        }
        let mut e = SeamMatchEstimator::default();
        assert!(e.update(&t));
        let g = e.gains().unwrap();
        assert!((g.right[0][0] - g.right[20][0]).abs() < 1e-5);
        assert!(g.right[0][0] > 1.0);
    }

    #[test]
    fn nothing_valid_keeps_the_old_estimate() {
        let mut e = SeamMatchEstimator::default();
        let mut t = uniform_texels([0.5; 3], [0.5; 3]);
        for texel in &mut t {
            texel[3] = 0.0;
        }
        assert!(!e.update(&t));
        assert!(!e.has_estimate());
    }

    #[test]
    fn corrections_are_capped() {
        let mut e = SeamMatchEstimator::default();
        assert!(e.update(&uniform_texels([0.9; 3], [0.05; 3])));
        let g = e.gains().unwrap();
        assert!(g.right[0][0] <= std::f32::consts::SQRT_2 + 1e-5);
    }

    #[test]
    fn new_measurements_ease_in() {
        let mut e = SeamMatchEstimator::default();
        assert!(e.update(&uniform_texels([0.5; 3], [0.5; 3])));
        assert!(e.update(&uniform_texels([0.8; 3], [0.4; 3])));
        let g = e.gains().unwrap();
        // Part of the way toward a factor-of-2 difference, not all.
        let full = std::f32::consts::SQRT_2;
        assert!(g.right[0][0] > 1.0 && g.right[0][0] < full);
    }

    #[test]
    fn reach_must_be_positive() {
        assert!(
            SeamMatchConfig {
                reach_degrees: 20.0
            }
            .validate()
            .is_ok()
        );
        assert!(SeamMatchConfig { reach_degrees: 0.0 }.validate().is_err());
        assert!(
            SeamMatchConfig {
                reach_degrees: f32::NAN
            }
            .validate()
            .is_err()
        );
    }
}
