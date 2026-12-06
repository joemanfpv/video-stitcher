//! Timed image overlays on the output frame (scoreboards, captions, logos).
//!
//! An [`OverlayTrack`] is a list of images, each shown from a source time
//! until the next entry. A session with a track
//! ([`crate::session::StitchSession::set_overlay_track`]) picks the entry
//! for each frame's source time and alpha-blends it onto the stitched
//! frame on the GPU, after stitching and before the NV12 conversion, so
//! it costs one small textured quad per frame. The image is uploaded only
//! when the entry changes.
//!
//! The consumer draws the images (text, layout, fonts are not reco-core's
//! business); reco-core only places and blends them.

use std::sync::Arc;

use wgpu::util::DeviceExt;

use crate::gpu::GpuContext;

/// An RGBA image placed on the output frame.
#[derive(Debug, Clone, PartialEq)]
pub struct OverlayImage {
    x: i32,
    y: i32,
    width: u32,
    height: u32,
    rgba: Vec<u8>,
}

impl OverlayImage {
    /// An image whose top-left corner sits at `(x, y)` output pixels.
    /// `rgba` is `width * height` pixels, 8-bit sRGB with straight
    /// (not premultiplied) alpha, rows top to bottom. Parts outside the
    /// frame are clipped.
    pub fn new(x: i32, y: i32, width: u32, height: u32, rgba: Vec<u8>) -> Result<Self, String> {
        if width == 0 || height == 0 {
            return Err(format!("overlay image is empty ({width}x{height})"));
        }
        if width > 8192 || height > 8192 {
            return Err(format!("overlay image too large ({width}x{height})"));
        }
        let want = width as usize * height as usize * 4;
        if rgba.len() != want {
            return Err(format!(
                "overlay image has {} bytes, {width}x{height} RGBA needs {want}",
                rgba.len()
            ));
        }
        Ok(Self {
            x,
            y,
            width,
            height,
            rgba,
        })
    }

    /// Left edge, output pixels.
    pub fn x(&self) -> i32 {
        self.x
    }

    /// Top edge, output pixels.
    pub fn y(&self) -> i32 {
        self.y
    }

    /// Width in pixels.
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Height in pixels.
    pub fn height(&self) -> u32 {
        self.height
    }

    /// The pixels (sRGB, straight alpha).
    pub fn rgba(&self) -> &[u8] {
        &self.rgba
    }
}

/// Images over time: each entry shows from its source time (seconds, the
/// source's timeline) until the next one; `None` shows nothing. Before
/// the first entry nothing is shown.
#[derive(Debug, Clone, Default)]
pub struct OverlayTrack {
    entries: Vec<(f64, Option<Arc<OverlayImage>>)>,
}

impl OverlayTrack {
    /// A track from `(from_secs, image)` entries in time order.
    pub fn new(entries: Vec<(f64, Option<Arc<OverlayImage>>)>) -> Result<Self, String> {
        if let Some((t, _)) = entries.iter().find(|(t, _)| !t.is_finite()) {
            return Err(format!("overlay entry time {t} is not finite"));
        }
        if entries.windows(2).any(|w| w[1].0 < w[0].0) {
            return Err("overlay entries are not in time order".into());
        }
        Ok(Self { entries })
    }

    /// Number of entries.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// True when the track has no entries.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Index of the entry showing at `secs`.
    pub fn index_at(&self, secs: f64) -> Option<usize> {
        let n = self.entries.partition_point(|(t, _)| *t <= secs);
        n.checked_sub(1)
    }

    /// The image showing at `secs`.
    pub fn at(&self, secs: f64) -> Option<&Arc<OverlayImage>> {
        self.index_at(secs).and_then(|i| self.entries[i].1.as_ref())
    }

    fn entry(&self, i: usize) -> Option<&Arc<OverlayImage>> {
        self.entries.get(i).and_then(|(_, img)| img.as_ref())
    }
}

/// Uniforms: the image rectangle and the frame size, pixels.
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct OverlayUniforms {
    rect: [f32; 4],
    frame: [f32; 4],
}

const SHADER: &str = r#"
struct U { rect: vec4<f32>, frame: vec4<f32> };
@group(0) @binding(0) var img: texture_2d<f32>;
@group(0) @binding(1) var<uniform> u: U;

@vertex
fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let c = vec2<f32>(f32(i & 1u), f32((i >> 1u) & 1u));
    let p = u.rect.xy + c * u.rect.zw;
    let ndc = vec2<f32>(p.x / u.frame.x * 2.0 - 1.0, 1.0 - p.y / u.frame.y * 2.0);
    return vec4<f32>(ndc, 0.0, 1.0);
}

@fragment
fn fs(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let size = vec2<i32>(textureDimensions(img));
    let p = clamp(vec2<i32>(floor(pos.xy - u.rect.xy)), vec2<i32>(0), size - vec2<i32>(1));
    let c = textureLoad(img, p, 0);
    return vec4<f32>(c.rgb * c.a, c.a);
}
"#;

/// The GPU side: draws the current entry onto the render target.
pub(crate) struct OverlayPass {
    pipeline: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    uniforms: wgpu::Buffer,
    texture_format: wgpu::TextureFormat,
    /// Entry index uploaded, and its bind group.
    current: Option<(usize, wgpu::BindGroup)>,
}

impl OverlayPass {
    /// A pass drawing onto targets of `target_format`.
    pub(crate) fn new(gpu: &GpuContext, target_format: wgpu::TextureFormat) -> Self {
        let device = &gpu.device;
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("overlay_shader"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("overlay_layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("overlay_pipeline_layout"),
            bind_group_layouts: &[&layout],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("overlay_pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::COLOR,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleStrip,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        let uniforms = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("overlay_uniforms"),
            contents: bytemuck::bytes_of(&OverlayUniforms {
                rect: [0.0; 4],
                frame: [1.0; 4],
            }),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        // An sRGB target encodes on write, so the image must decode on
        // read to come out unchanged.
        let texture_format = if target_format.is_srgb() {
            wgpu::TextureFormat::Rgba8UnormSrgb
        } else {
            wgpu::TextureFormat::Rgba8Unorm
        };
        Self {
            pipeline,
            layout,
            uniforms,
            texture_format,
            current: None,
        }
    }

    /// Commands drawing the entry of `track` at `secs` onto `target`, or
    /// `None` when nothing shows then.
    pub(crate) fn encode(
        &mut self,
        gpu: &GpuContext,
        track: &OverlayTrack,
        secs: f64,
        target: &wgpu::Texture,
    ) -> Option<wgpu::CommandBuffer> {
        let index = track.index_at(secs)?;
        let image = track.entry(index)?;
        if self.current.as_ref().map(|(i, _)| *i) != Some(index) {
            let bind_group = self.upload(gpu, image);
            self.current = Some((index, bind_group));
        }
        let (_, bind_group) = self.current.as_ref()?;
        let uniforms = OverlayUniforms {
            rect: [
                image.x as f32,
                image.y as f32,
                image.width as f32,
                image.height as f32,
            ],
            frame: [target.width() as f32, target.height() as f32, 0.0, 0.0],
        };
        gpu.queue
            .write_buffer(&self.uniforms, 0, bytemuck::bytes_of(&uniforms));
        let view = target.create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("overlay_encoder"),
            });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("overlay_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: None,
                occlusion_query_set: None,
                timestamp_writes: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, bind_group, &[]);
            pass.draw(0..4, 0..1);
        }
        Some(encoder.finish())
    }

    fn upload(&self, gpu: &GpuContext, image: &OverlayImage) -> wgpu::BindGroup {
        let size = wgpu::Extent3d {
            width: image.width,
            height: image.height,
            depth_or_array_layers: 1,
        };
        let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("overlay_image"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.texture_format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        gpu.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &image.rgba,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(image.width * 4),
                rows_per_image: Some(image.height),
            },
            size,
        );
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("overlay_bind_group"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.uniforms.as_entire_binding(),
                },
            ],
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn img(w: u32) -> Arc<OverlayImage> {
        Arc::new(OverlayImage::new(0, 0, w, 1, vec![255; w as usize * 4]).unwrap())
    }

    #[test]
    fn image_size_is_checked() {
        assert!(OverlayImage::new(0, 0, 2, 2, vec![0; 16]).is_ok());
        assert!(OverlayImage::new(0, 0, 2, 2, vec![0; 15]).is_err());
        assert!(OverlayImage::new(0, 0, 0, 2, vec![]).is_err());
    }

    #[test]
    fn each_entry_shows_until_the_next() {
        let track = OverlayTrack::new(vec![
            (10.0, Some(img(1))),
            (20.0, None),
            (30.0, Some(img(3))),
        ])
        .unwrap();
        assert!(track.at(5.0).is_none());
        assert_eq!(track.at(10.0).unwrap().width(), 1);
        assert_eq!(track.at(19.9).unwrap().width(), 1);
        assert!(track.at(25.0).is_none());
        assert_eq!(track.at(1e6).unwrap().width(), 3);
        assert_eq!(track.index_at(30.0), Some(2));
    }

    #[test]
    fn entries_must_be_in_time_order() {
        assert!(OverlayTrack::new(vec![(2.0, None), (1.0, None)]).is_err());
        assert!(OverlayTrack::new(vec![(f64::NAN, None)]).is_err());
    }
}
