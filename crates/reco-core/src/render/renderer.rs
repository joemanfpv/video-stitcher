//! GPU renderer for the panoramic stitching pipeline.
//!
//! Manages wgpu render pipelines, textures, and bind groups for rendering
//! two fisheye-corrected camera planes into a stitched panoramic output.
//!
//! ## Pipeline
//!
//! ```text
//! YUV420P path:
//!   Left Y/U/V planes ──► 3 textures ──┐
//!                                       ├──► Render pass (YUV→RGB + fisheye) ──► RGBA output
//!   Right Y/U/V planes ──► 3 textures ──┘
//!
//! NV12 path:
//!   Left Y + UV planes ──► 2 textures ──┐
//!                                        ├──► Render pass (NV12→RGB + fisheye) ──► RGBA output
//!   Right Y + UV planes ──► 2 textures ──┘
//! ```
//!
//! Each plane is a textured quad positioned in 3D space (L-shape geometry).
//! YUV/NV12 to RGB conversion (BT.709), fisheye undistortion, and color
//! correction all happen in the fragment shader. Uploading YUV directly
//! reduces CPU-GPU transfer from 8.3 MB to 3.1 MB per frame (62% less
//! bandwidth) and eliminates CPU-side swscale color conversion entirely.

use super::scene::SceneGeometry;
use super::viewport::ResolvedViewport;
use crate::calibration::{CameraParams, MatchCalibration};
use crate::gpu::GpuContext;
use crate::projection::seam::{SEAM_ROWS, Seam};
use crate::render::image_adjust::ImageAdjust;
use crate::render::seam_match::{MATCH_SAMPLES, MATCH_SPREAD, SeamMatchConfig, SeamMatchGpu};

use bytemuck::{Pod, Zeroable};
use nalgebra::{Matrix4, Perspective3, Point3, UnitQuaternion};
use thiserror::Error;
use wgpu::util::DeviceExt;

// ---- Constants ----

/// Near clipping plane for the perspective projection.
const NEAR_PLANE: f32 = 0.01;
/// Far clipping plane for the perspective projection.
const FAR_PLANE: f32 = 5.0;
/// Aspect ratio of scene planes (matches GoPro 16:9 capture).
///
/// Deprecated: derive the aspect ratio from camera parameters instead.
/// Use [`SceneGeometry::from_layout_with_aspect`](crate::render::scene::SceneGeometry::from_layout_with_aspect)
/// with `camera.width as f32 / camera.height as f32`.
#[deprecated(
    since = "0.1.0",
    note = "derive aspect ratio from camera parameters (width/height) instead"
)]
pub const PLANE_ASPECT: f32 = 16.0 / 9.0;

/// Errors from the renderer.
#[derive(Debug, Clone, Error)]
pub enum RenderError {
    /// Frame data has wrong size.
    #[error("frame data size mismatch: expected {expected} bytes, got {actual}")]
    FrameSizeMismatch { expected: usize, actual: usize },
}

// ---- GPU-side structs ----

/// Uniform buffer layout (must match `Uniforms` in fisheye.wgsl exactly).
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub(crate) struct GpuUniforms {
    mvp: [[f32; 4]; 4],
    intrinsics: [f32; 4],
    dist: [f32; 4],
    color_scale: [f32; 4],
    color_offset_blend: [f32; 4],
    flags: [u32; 4],
    pub(crate) lens_preview: [f32; 4],
    /// Quad texture UV -> leveled-frame direction (see `Seam::quad_to_level`).
    seam_xform: [[f32; 4]; 4],
    /// `(pitch_min, pitch_step, half_blend, enabled)`.
    seam_params: [f32; 4],
    /// Seam yaw per row, `SEAM_ROWS` floats packed four to a vec4.
    seam_yaw: [[f32; 4]; SEAM_ROWS / 4],
    /// Seam color match `(luma, chroma)` gain per row, two rows per vec4.
    match_gain: [[f32; 4]; SEAM_ROWS / 2],
    /// `(reach radians, enabled, 0, 0)`.
    match_params: [f32; 4],
    /// Image adjustment `(brightness, contrast, saturation, enabled)`.
    adjust: [f32; 4],
}

impl GpuUniforms {
    /// Color match this plane toward the other camera near the seam:
    /// `gains` per seam row, fading out `reach` radians from the seam.
    pub(crate) fn set_seam_match(&mut self, gains: &[[f32; 2]; SEAM_ROWS], reach: f32) {
        for (i, g) in gains.iter().enumerate() {
            self.match_gain[i / 2][(i % 2) * 2] = g[0];
            self.match_gain[i / 2][(i % 2) * 2 + 1] = g[1];
        }
        self.match_params = [reach, 1.0, 0.0, 0.0];
    }

    /// Place `seam` on this plane: the right plane fades in across it
    /// (instead of at its own edge) and the left plane stops where the
    /// blend ends.
    pub(crate) fn set_seam(&mut self, seam: &Seam, model: &Matrix4<f32>, plane_aspect: f32) {
        self.seam_xform = matrix4_to_columns(&seam.quad_to_level(model, plane_aspect));
        self.seam_params = [seam.pitch_min, seam.pitch_step, seam.half_blend, 1.0];
        for (i, yaw) in seam.yaw.iter().enumerate() {
            self.seam_yaw[i / 4][i % 4] = *yaw;
        }
    }
}

/// Vertex with 3D position and UV coordinates.
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct Vertex {
    position: [f32; 3],
    uv: [f32; 2],
}

impl Vertex {
    const LAYOUT: wgpu::VertexBufferLayout<'static> = wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<Vertex>() as u64,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &[
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x3,
                offset: 0,
                shader_location: 0,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x2,
                offset: 12,
                shader_location: 1,
            },
        ],
    };
}

/// Generate quad vertices for a plane (1.0 wide, given aspect ratio).
///
/// The quad lies in the XY plane, centered at origin. The model matrix
/// positions and rotates it to match the v1 Three.js `PlaneGeometry`.
fn quad_vertices(aspect: f32) -> [Vertex; 6] {
    let hw = 0.5; // half width
    let hh = 0.5 / aspect; // half height
    [
        Vertex {
            position: [-hw, -hh, 0.0],
            uv: [0.0, 1.0],
        },
        Vertex {
            position: [hw, -hh, 0.0],
            uv: [1.0, 1.0],
        },
        Vertex {
            position: [hw, hh, 0.0],
            uv: [1.0, 0.0],
        },
        Vertex {
            position: [-hw, -hh, 0.0],
            uv: [0.0, 1.0],
        },
        Vertex {
            position: [hw, hh, 0.0],
            uv: [1.0, 0.0],
        },
        Vertex {
            position: [-hw, hh, 0.0],
            uv: [0.0, 0.0],
        },
    ]
}

// ---- Renderer ----

/// Per-plane GPU resources (YUV textures + uniform buffer + bind groups).
struct PlaneResources {
    y_texture: wgpu::Texture,
    u_texture: wgpu::Texture,
    v_texture: wgpu::Texture,
    texture_bind_group: wgpu::BindGroup,
    uniform_buffer: wgpu::Buffer,
    uniform_bind_group: wgpu::BindGroup,
    width: u32,
    height: u32,
}

/// Input pixel format for the renderer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InputFormat {
    /// YUV420P: three separate R8 textures (Y full-res, U half-res, V half-res).
    /// Used with software decode or CPU-side conversion.
    Yuv420p,
    /// NV12: Y as R8 (full-res) + interleaved UV as Rg8 (half-res).
    /// NVDEC native output format. V texture is a 1x1 dummy.
    Nv12,
    /// Packed BGRA / RGBA: a single `Rgba8Unorm` texture at full resolution
    /// holding pre-composited sRGB-domain RGB. Used by OBS Browser Source,
    /// screen capture, WebRTC ingest, and other non-camera sources whose
    /// native format is already RGB. The shader samples the single plane
    /// and writes the RGB triple straight out (no YUV conversion).
    /// `u_texture` / `v_texture` are 1x1 dummies in this mode.
    Bgra,
}

/// GPU-side pixel format for NV12-family zero-copy decode output.
///
/// Determines texture formats and byte widths for CUDA/Vulkan shared
/// texture creation. The shader works unchanged for all variants because
/// wgpu's Unorm normalization maps both 8-bit `[0, 255]` and 16-bit
/// `[0, 65535]` values to `[0.0, 1.0]` in the fragment shader.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum GpuPixelFormat {
    /// 8-bit NV12 (standard H.264/HEVC decode output).
    /// Y plane: `R8Unorm`, UV plane: `Rg8Unorm`, 1 byte per sample.
    Nv12,
    /// 10-bit P010 (e.g. DJI Action 4 HEVC 10-bit).
    /// Y plane: `R16Unorm`, UV plane: `Rg16Unorm`, 2 bytes per sample.
    /// NVDEC stores 10-bit values in the upper bits of each `u16`.
    P010,
}

impl GpuPixelFormat {
    /// wgpu texture format for the Y (luma) plane.
    pub fn y_format(self) -> wgpu::TextureFormat {
        match self {
            Self::Nv12 => wgpu::TextureFormat::R8Unorm,
            Self::P010 => wgpu::TextureFormat::R16Unorm,
        }
    }

    /// wgpu texture format for the UV (chroma) plane.
    pub fn uv_format(self) -> wgpu::TextureFormat {
        match self {
            Self::Nv12 => wgpu::TextureFormat::Rg8Unorm,
            Self::P010 => wgpu::TextureFormat::Rg16Unorm,
        }
    }

    /// Bytes per luma/chroma sample (1 for 8-bit, 2 for 10-bit).
    pub fn bytes_per_sample(self) -> usize {
        match self {
            Self::Nv12 => 1,
            Self::P010 => 2,
        }
    }

    /// wgpu texture format for the full NV12/P010 texture (used for D3D11 import).
    pub fn wgpu_format(self) -> wgpu::TextureFormat {
        match self {
            Self::Nv12 => wgpu::TextureFormat::NV12,
            Self::P010 => wgpu::TextureFormat::P010,
        }
    }
}

/// The GPU renderer for panoramic stitching.
///
/// Holds all wgpu resources: pipelines, textures, bind groups, and buffers.
/// Created once per pipeline and reused for every frame.
pub(crate) struct Renderer {
    pipeline: wgpu::RenderPipeline,
    vertex_buffer: wgpu::Buffer,
    left: PlaneResources,
    right: PlaneResources,
    render_target: wgpu::Texture,
    render_target_view: wgpu::TextureView,
    output_width: u32,
    output_height: u32,
    /// Input pixel format (YUV420P or NV12).
    input_format: InputFormat,
    /// Full-range YUV (0-255) instead of limited (16-235).
    is_full_range: bool,
    /// Stored for creating bind groups from external textures (zero-copy).
    texture_layout: wgpu::BindGroupLayout,
    /// Shared sampler, stored for bind group creation.
    sampler: wgpu::Sampler,
    /// The last seam placed and what it was placed for: the seam only
    /// changes with the calibration, rig level or blend, not per frame.
    seam_cache: std::sync::Mutex<Option<(Vec<u64>, Option<Seam>)>>,
    /// Seam color matching, when turned on.
    seam_match: Option<SeamMatchConfig>,
    /// Measurement pass and running estimate for seam color matching.
    seam_match_gpu: std::sync::Mutex<SeamMatchGpu>,
    /// Brightness, contrast and saturation for the whole picture.
    image_adjust: ImageAdjust,
    /// Vertical scale of the picture: `1.0` = as projected, below 1
    /// squashes (people look shorter), above 1 stretches.
    vertical_scale: f32,
    /// Device handle for creating bind groups (Arc-based, cheap to clone).
    device: wgpu::Device,
    /// Whether to flip UV coordinates for 180-degree rotation per camera [left, right].
    /// Set by the zero-copy path when the source video has rotation metadata.
    /// The CPU decode path handles rotation by reversing buffers instead.
    flip_180: [bool; 2],
}

impl Renderer {
    /// Create a new renderer with all GPU resources.
    ///
    /// Allocates textures, buffers, and compiles the shader pipeline.
    /// This is called once during pipeline initialization.
    ///
    /// `input_format` selects between YUV420P (3 separate planes) and
    /// NV12 (Y + interleaved UV). NV12 is the native NVDEC output format.
    pub fn new(
        gpu: &GpuContext,
        output_width: u32,
        output_height: u32,
        input_width: u32,
        input_height: u32,
        output_format: wgpu::TextureFormat,
        input_format: InputFormat,
        scene: &SceneGeometry,
    ) -> Self {
        let device = &gpu.device;

        // Shader
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("fisheye"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/fisheye.wgsl").into()),
        });

        // Vertex buffer (quad for both planes — same shape, different model matrices)
        let vertices = quad_vertices(scene.plane_aspect);
        let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("quad_vertices"),
            contents: bytemuck::cast_slice(&vertices),
            usage: wgpu::BufferUsages::VERTEX,
        });

        // Bind group layouts — YUV420P: 3 plane textures + 1 sampler
        let texture_entry = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let texture_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("texture_layout"),
            entries: &[
                texture_entry(0), // Y plane
                texture_entry(1), // U plane
                texture_entry(2), // V plane
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let uniform_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("uniform_layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        // Pipeline layout
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("stitch_pipeline_layout"),
            bind_group_layouts: &[&texture_layout, &uniform_layout],
            immediate_size: 0,
        });

        // Render pipeline with alpha blending for seam transition
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("stitch_render_pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[Vertex::LAYOUT],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: output_format,
                    blend: Some(wgpu::BlendState {
                        color: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::SrcAlpha,
                            dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                            operation: wgpu::BlendOperation::Add,
                        },
                        alpha: wgpu::BlendComponent::OVER,
                    }),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None, // Both sides visible
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let seam_match_gpu = SeamMatchGpu::new(device, &shader, &texture_layout, &uniform_layout);

        // Sampler (shared by both planes)
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("video_sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        // Per-plane resources
        let left = Self::create_plane_resources(
            device,
            &texture_layout,
            &uniform_layout,
            &sampler,
            input_width,
            input_height,
            input_format,
            "left",
        );
        let right = Self::create_plane_resources(
            device,
            &texture_layout,
            &uniform_layout,
            &sampler,
            input_width,
            input_height,
            input_format,
            "right",
        );

        // Render target (output-sized, RGBA)
        let render_target = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("render_target"),
            size: wgpu::Extent3d {
                width: output_width,
                height: output_height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: output_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let render_target_view = render_target.create_view(&wgpu::TextureViewDescriptor::default());

        Self {
            pipeline,
            vertex_buffer,
            left,
            right,
            render_target,
            render_target_view,
            output_width,
            output_height,
            input_format,
            is_full_range: false,
            texture_layout,
            sampler,
            device: device.clone(),
            flip_180: [false, false],
            seam_cache: std::sync::Mutex::new(None),
            seam_match: None,
            seam_match_gpu: std::sync::Mutex::new(seam_match_gpu),
            image_adjust: ImageAdjust::NEUTRAL,
            vertical_scale: 1.0,
        }
    }

    fn create_plane_resources(
        device: &wgpu::Device,
        texture_layout: &wgpu::BindGroupLayout,
        uniform_layout: &wgpu::BindGroupLayout,
        sampler: &wgpu::Sampler,
        width: u32,
        height: u32,
        input_format: InputFormat,
        label: &str,
    ) -> PlaneResources {
        let usage = wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST;

        let create_texture = |name: &str, w: u32, h: u32, format: wgpu::TextureFormat| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(&format!("{label}_{name}")),
                size: wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage,
                view_formats: &[],
            })
        };

        // Y plane format + u/v plane selection depend on input format.
        // For Bgra the "Y" slot actually holds a full-res Rgba8Unorm texture;
        // u/v are 1x1 dummies that the shader never samples.
        let y_texture = match input_format {
            InputFormat::Yuv420p | InputFormat::Nv12 => {
                create_texture("y", width, height, wgpu::TextureFormat::R8Unorm)
            }
            InputFormat::Bgra => {
                create_texture("rgba", width, height, wgpu::TextureFormat::Rgba8Unorm)
            }
        };

        let (u_texture, v_texture) = match input_format {
            InputFormat::Yuv420p => {
                // YUV420P: separate R8 U and V at half resolution
                let u = create_texture("u", width / 2, height / 2, wgpu::TextureFormat::R8Unorm);
                let v = create_texture("v", width / 2, height / 2, wgpu::TextureFormat::R8Unorm);
                (u, v)
            }
            InputFormat::Nv12 => {
                // NV12: interleaved UV as Rg8Unorm at half resolution
                let uv = create_texture("uv", width / 2, height / 2, wgpu::TextureFormat::Rg8Unorm);
                // Dummy V texture - shader won't sample it in NV12 mode
                let v_dummy = create_texture("v_dummy", 1, 1, wgpu::TextureFormat::R8Unorm);
                (uv, v_dummy)
            }
            InputFormat::Bgra => {
                // Shader skips u/v sampling on the Bgra path; 1x1 dummies
                // satisfy the bind group layout without wasting memory.
                let u_dummy = create_texture("u_dummy", 1, 1, wgpu::TextureFormat::R8Unorm);
                let v_dummy = create_texture("v_dummy", 1, 1, wgpu::TextureFormat::R8Unorm);
                (u_dummy, v_dummy)
            }
        };

        let y_view = y_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let u_view = u_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let v_view = v_texture.create_view(&wgpu::TextureViewDescriptor::default());

        let texture_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(&format!("{label}_texture_bg")),
            layout: texture_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&y_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&u_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&v_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(sampler),
                },
            ],
        });

        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(&format!("{label}_uniforms")),
            size: std::mem::size_of::<GpuUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let uniform_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(&format!("{label}_uniform_bg")),
            layout: uniform_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            }],
        });

        PlaneResources {
            y_texture,
            u_texture,
            v_texture,
            texture_bind_group,
            uniform_buffer,
            uniform_bind_group,
            width,
            height,
        }
    }

    /// Upload YUV420P planes to the left camera textures.
    #[cfg_attr(
        feature = "profiling",
        tracing::instrument(skip_all, name = "gpu_upload")
    )]
    pub fn upload_left_yuv(
        &self,
        gpu: &GpuContext,
        y: &[u8],
        u: &[u8],
        v: &[u8],
    ) -> Result<(), RenderError> {
        upload_yuv(gpu, &self.left, y, u, v)
    }

    /// Upload YUV420P planes to the right camera textures.
    pub fn upload_right_yuv(
        &self,
        gpu: &GpuContext,
        y: &[u8],
        u: &[u8],
        v: &[u8],
    ) -> Result<(), RenderError> {
        upload_yuv(gpu, &self.right, y, u, v)
    }

    /// Upload NV12 planes to the left camera textures.
    ///
    /// Y is R8Unorm at full resolution, UV is Rg8Unorm at half resolution.
    /// Requires the renderer to be initialized with `InputFormat::Nv12`.
    #[cfg_attr(
        feature = "profiling",
        tracing::instrument(skip_all, name = "gpu_upload_nv12")
    )]
    pub fn upload_left_nv12(
        &self,
        gpu: &GpuContext,
        y: &[u8],
        uv: &[u8],
    ) -> Result<(), RenderError> {
        debug_assert_eq!(
            self.input_format,
            InputFormat::Nv12,
            "upload_left_nv12 requires InputFormat::Nv12"
        );
        upload_nv12(gpu, &self.left, y, uv)
    }

    /// Upload NV12 planes to the right camera textures.
    pub fn upload_right_nv12(
        &self,
        gpu: &GpuContext,
        y: &[u8],
        uv: &[u8],
    ) -> Result<(), RenderError> {
        debug_assert_eq!(
            self.input_format,
            InputFormat::Nv12,
            "upload_right_nv12 requires InputFormat::Nv12"
        );
        upload_nv12(gpu, &self.right, y, uv)
    }

    /// Upload a packed BGRA/RGBA plane to the left camera texture.
    ///
    /// Data must be `width * height * 4` bytes in (R, G, B, A) byte order.
    /// Upload-side swizzling translates BGRA sources before calling this -
    /// see [`pipeline::BgraPlanes`](crate::render::pipeline::BgraPlanes).
    pub fn upload_left_bgra(&self, gpu: &GpuContext, rgba: &[u8]) -> Result<(), RenderError> {
        debug_assert_eq!(
            self.input_format,
            InputFormat::Bgra,
            "upload_left_bgra requires InputFormat::Bgra"
        );
        upload_bgra(gpu, &self.left, rgba)
    }

    /// Upload a packed BGRA/RGBA plane to the right camera texture.
    /// See [`Self::upload_left_bgra`].
    pub fn upload_right_bgra(&self, gpu: &GpuContext, rgba: &[u8]) -> Result<(), RenderError> {
        debug_assert_eq!(
            self.input_format,
            InputFormat::Bgra,
            "upload_right_bgra requires InputFormat::Bgra"
        );
        upload_bgra(gpu, &self.right, rgba)
    }

    /// Copy a GPU texture into the left input plane (BGRA mode).
    ///
    /// Zero-copy alternative to [`upload_left_bgra`]: the source texture
    /// must be `Rgba8Unorm` with matching dimensions. The copy is
    /// appended to `encoder` as a GPU-side blit with no CPU involvement.
    pub fn copy_texture_to_left(&self, encoder: &mut wgpu::CommandEncoder, source: &wgpu::Texture) {
        copy_texture_to_plane(encoder, source, &self.left);
    }

    /// Copy a GPU texture into the right input plane (BGRA mode).
    pub fn copy_texture_to_right(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        source: &wgpu::Texture,
    ) {
        copy_texture_to_plane(encoder, source, &self.right);
    }

    /// Create a texture bind group from external textures.
    ///
    /// Used for CUDA/Vulkan zero-copy: pre-build one bind group per
    /// double-buffer slot (before the render loop), then select the active
    /// slot each frame by cloning the appropriate pre-built group (cheap
    /// Arc refcount increment) and passing it to
    /// [`Self::set_left_bind_group`] / [`Self::set_right_bind_group`].
    /// `wgpu::BindGroup` implements `Clone`, so no GPU allocation occurs on
    /// the per-frame path.
    pub fn create_texture_bind_group(
        &self,
        y_texture: &wgpu::Texture,
        uv_texture: &wgpu::Texture,
        label: &str,
    ) -> wgpu::BindGroup {
        let y_view = y_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let uv_view = uv_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let v_view = self
            .left
            .v_texture
            .create_view(&wgpu::TextureViewDescriptor::default());

        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout: &self.texture_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&y_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&uv_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&v_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
            ],
        })
    }

    /// Create a texture bind group from pre-built texture views.
    ///
    /// Used by the D3D11VA zero-copy path where NV12 plane views require
    /// explicit `TextureAspect::Plane0` / `Plane1` and cannot be obtained
    /// from `TextureViewDescriptor::default()`.
    pub fn create_bind_group_from_views(
        &self,
        y_view: &wgpu::TextureView,
        uv_view: &wgpu::TextureView,
        label: &str,
    ) -> wgpu::BindGroup {
        let v_view = self
            .left
            .v_texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout: &self.texture_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(y_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(uv_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&v_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
            ],
        })
    }

    /// Set the left plane's texture bind group for the next render.
    pub fn set_left_bind_group(&mut self, bind_group: wgpu::BindGroup) {
        self.left.texture_bind_group = bind_group;
    }

    /// Set the right plane's texture bind group for the next render.
    pub fn set_right_bind_group(&mut self, bind_group: wgpu::BindGroup) {
        self.right.texture_bind_group = bind_group;
    }

    /// Turn seam color matching on (`Some`) or off (`None`).
    pub fn set_seam_match(&mut self, config: Option<SeamMatchConfig>) {
        self.seam_match = config;
    }

    /// Measure seam colors afresh on the next frame instead of easing
    /// from the last estimate (after a seek: the scene jumped).
    pub fn restart_seam_match(&self) {
        self.seam_match_gpu
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .restart();
    }

    /// Set the brightness, contrast and saturation of the whole picture
    /// (validate with [`ImageAdjust::validate`] first).
    pub fn set_image_adjust(&mut self, adjust: ImageAdjust) {
        self.image_adjust = adjust;
    }

    /// Set the picture's vertical scale (`1.0` = as projected; validate
    /// with [`validate_vertical_scale`] first). Applied as a one-axis
    /// zoom-in, so it never shows past the coverage.
    pub fn set_vertical_scale(&mut self, scale: f32) {
        self.vertical_scale = scale;
    }

    /// The picture's vertical scale (`1.0` = as projected).
    pub fn vertical_scale(&self) -> f32 {
        self.vertical_scale
    }

    /// Enable 180-degree UV flip for the GPU zero-copy path.
    ///
    /// When set, the shader flips texture coordinates before sampling,
    /// equivalent to the CPU path's buffer reversal for rotated video.
    pub fn set_flip_180(&mut self, left: bool, right: bool) {
        self.flip_180 = [left, right];
    }

    /// Set full-range YUV mode for the shader.
    pub fn set_full_range(&mut self, full_range: bool) {
        self.is_full_range = full_range;
    }

    /// Create fresh `TextureView`s for the left plane's Y/U/V
    /// textures. Needed by [`crate::gpu::yuv_stack_packer::YuvStackPacker`]
    /// when replay recording is enabled: the packer samples the same
    /// uploaded source data the stitch shader reads, producing a
    /// tiled atlas in parallel with the panorama render.
    ///
    /// For NV12 inputs the returned `U` view is the interleaved UV
    /// texture (Rg8Unorm) and the `V` view is the 1×1 dummy; the
    /// packer's NV12 kernel ignores the V binding.
    pub(crate) fn left_plane_views(
        &self,
    ) -> (wgpu::TextureView, wgpu::TextureView, wgpu::TextureView) {
        Self::plane_views(&self.left)
    }

    /// Right-side counterpart to [`Self::left_plane_views`].
    pub(crate) fn right_plane_views(
        &self,
    ) -> (wgpu::TextureView, wgpu::TextureView, wgpu::TextureView) {
        Self::plane_views(&self.right)
    }

    fn plane_views(
        plane: &PlaneResources,
    ) -> (wgpu::TextureView, wgpu::TextureView, wgpu::TextureView) {
        (
            plane
                .y_texture
                .create_view(&wgpu::TextureViewDescriptor::default()),
            plane
                .u_texture
                .create_view(&wgpu::TextureViewDescriptor::default()),
            plane
                .v_texture
                .create_view(&wgpu::TextureViewDescriptor::default()),
        )
    }

    /// Input format the renderer was built for. Surfaced so the
    /// stacked-video packer can pick the right shader variant
    /// (YUV420P vs NV12) at session setup.
    pub(crate) fn input_format(&self) -> InputFormat {
        self.input_format
    }

    /// Encode the shared stitch render pass: projection, uniforms, and draw calls.
    ///
    /// Returns the command encoder with the render pass already recorded.
    /// Callers handle submission, readback, or further encoding as needed.
    #[allow(clippy::too_many_arguments)]
    fn encode_stitch_pass(
        &self,
        gpu: &GpuContext,
        scene: &SceneGeometry,
        calibration: &MatchCalibration,
        viewport: &ResolvedViewport,
        blend_width: f32,
        target_view: &wgpu::TextureView,
        aspect: f32,
        encoder_label: &str,
    ) -> wgpu::CommandEncoder {
        let projection = opengl_to_wgpu_matrix()
            * Perspective3::new(
                aspect,
                viewport.config.fov_degrees.to_radians(),
                NEAR_PLANE,
                FAR_PLANE,
            )
            .to_homogeneous();
        let projection = vertical_scale_matrix(self.vertical_scale) * projection;
        let view = view_matrix(
            &scene.camera_position,
            viewport.position.yaw,
            viewport.position.pitch,
            viewport.config.rig_tilt,
            viewport.config.rig_roll,
        ) * sway_compensation(&scene.camera_position, viewport.frame_rotation);

        let left_mvp = projection * view * scene.model_matrix_left();
        let correction = viewport.config.lens_correction_amount;
        let mut left_uniforms = build_gpu_uniforms(
            &left_mvp,
            &calibration.left,
            false,
            blend_width,
            self.input_format,
            self.flip_180[0],
            self.is_full_range,
        );
        left_uniforms.lens_preview[0] = correction;
        left_uniforms.adjust = self.image_adjust.to_uniform();

        let right_mvp = projection * view * scene.model_matrix_right();
        let mut right_uniforms = build_gpu_uniforms(
            &right_mvp,
            &calibration.right,
            true,
            blend_width,
            self.input_format,
            self.flip_180[1],
            self.is_full_range,
        );
        right_uniforms.lens_preview[0] = correction;
        right_uniforms.adjust = self.image_adjust.to_uniform();
        {
            let (tilt, roll) = (viewport.config.rig_tilt, viewport.config.rig_roll);
            let key = Seam::inputs_key(calibration, scene, tilt, roll, blend_width);
            let mut cache = self
                .seam_cache
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if cache.as_ref().is_none_or(|(k, _)| *k != key) {
                let seam = Seam::compute(calibration, scene, tilt, roll, blend_width);
                *cache = Some((key, seam));
            }
            if let Some((key, Some(seam))) = cache.as_ref() {
                let right_model = scene.model_matrix_right();
                right_uniforms.set_seam(seam, &right_model, scene.plane_aspect);
                let left_model = scene.model_matrix_left();
                left_uniforms.set_seam(seam, &left_model, scene.plane_aspect);

                if let Some(config) = self.seam_match {
                    let mut m = self
                        .seam_match_gpu
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    if m.needs_samples(key) {
                        let samples =
                            seam.match_samples(calibration, scene, MATCH_SAMPLES, MATCH_SPREAD);
                        m.set_samples(gpu, key.clone(), &samples);
                    }
                    // The measurement reads this frame's input format and
                    // flips from the uniforms, so upload them first (the
                    // gains are written again below).
                    for (plane, uniforms) in
                        [(&self.left, &left_uniforms), (&self.right, &right_uniforms)]
                    {
                        gpu.queue.write_buffer(
                            &plane.uniform_buffer,
                            0,
                            bytemuck::bytes_of(uniforms),
                        );
                    }
                    m.tick(
                        gpu,
                        (&self.left.texture_bind_group, &self.left.uniform_bind_group),
                        (
                            &self.right.texture_bind_group,
                            &self.right.uniform_bind_group,
                        ),
                    );
                    if let Some(g) = m.estimator.gains() {
                        let reach = config.reach_degrees.to_radians();
                        left_uniforms.set_seam_match(&g.left, reach);
                        right_uniforms.set_seam_match(&g.right, reach);
                    }
                }
            }
        }

        gpu.queue.write_buffer(
            &self.left.uniform_buffer,
            0,
            bytemuck::bytes_of(&left_uniforms),
        );
        gpu.queue.write_buffer(
            &self.right.uniform_buffer,
            0,
            bytemuck::bytes_of(&right_uniforms),
        );

        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some(encoder_label),
            });

        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("stitch_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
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
            pass.set_vertex_buffer(0, self.vertex_buffer.slice(..));

            pass.set_bind_group(0, &self.left.texture_bind_group, &[]);
            pass.set_bind_group(1, &self.left.uniform_bind_group, &[]);
            pass.draw(0..6, 0..1);

            pass.set_bind_group(0, &self.right.texture_bind_group, &[]);
            pass.set_bind_group(1, &self.right.uniform_bind_group, &[]);
            pass.draw(0..6, 0..1);
        }

        encoder
    }

    /// Render a stitched frame to the internal render target, without readback.
    ///
    /// Returns the recorded `CommandBuffer` without submitting it.
    /// The caller should submit it (typically together with NV12 conversion
    /// commands) to ensure proper GPU synchronization.
    /// Use [`Self::render_target`] to get a reference to the output texture.
    #[cfg_attr(
        feature = "profiling",
        tracing::instrument(skip_all, name = "gpu_render_to_target")
    )]
    pub fn render_to_target(
        &self,
        gpu: &GpuContext,
        scene: &SceneGeometry,
        calibration: &MatchCalibration,
        viewport: &ResolvedViewport,
        blend_width: f32,
    ) -> wgpu::CommandBuffer {
        let aspect = self.output_width as f32 / self.output_height as f32;
        let encoder = self.encode_stitch_pass(
            gpu,
            scene,
            calibration,
            viewport,
            blend_width,
            &self.render_target_view,
            aspect,
            "stitch_to_target",
        );
        encoder.finish()
    }

    /// Access the internal render target texture.
    ///
    /// Used by [`Nv12Converter`](crate::gpu::nv12_converter::Nv12Converter) to read
    /// the RGBA output without an intermediate CPU copy.
    pub fn render_target(&self) -> &wgpu::Texture {
        &self.render_target
    }

    /// Render a stitched frame directly to a texture view (e.g., a window surface).
    ///
    /// Unlike [`Self::render_to_target`], this does NOT read back the result to CPU.
    /// Used for interactive preview windows.
    pub fn render_to_view(
        &self,
        gpu: &GpuContext,
        scene: &SceneGeometry,
        calibration: &MatchCalibration,
        viewport: &ResolvedViewport,
        blend_width: f32,
        target_view: &wgpu::TextureView,
    ) {
        let aspect = viewport.config.width as f32 / viewport.config.height as f32;
        let encoder = self.encode_stitch_pass(
            gpu,
            scene,
            calibration,
            viewport,
            blend_width,
            target_view,
            aspect,
            "preview_frame",
        );
        gpu.queue.submit(Some(encoder.finish()));
    }
}

// ---- Helper functions ----

/// Upload a packed RGBA plane (4 bytes per pixel) to a GPU texture.
///
/// Expects `width * height * 4` bytes in (R, G, B, A) order.
/// Callers with BGRA source data need to swizzle to RGBA before
/// this call - the shader samples `rgba.rgb` directly.
fn upload_bgra(gpu: &GpuContext, plane: &PlaneResources, rgba: &[u8]) -> Result<(), RenderError> {
    let w = plane.width;
    let h = plane.height;
    let expected = (w * h * 4) as usize;
    if rgba.len() != expected {
        return Err(RenderError::FrameSizeMismatch {
            expected,
            actual: rgba.len(),
        });
    }
    gpu.queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &plane.y_texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        rgba,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(w * 4),
            rows_per_image: Some(h),
        },
        wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
    );
    Ok(())
}

/// GPU-to-GPU texture copy into a plane's y_texture.
fn copy_texture_to_plane(
    encoder: &mut wgpu::CommandEncoder,
    source: &wgpu::Texture,
    plane: &PlaneResources,
) {
    let size = wgpu::Extent3d {
        width: plane.width,
        height: plane.height,
        depth_or_array_layers: 1,
    };
    encoder.copy_texture_to_texture(
        wgpu::TexelCopyTextureInfo {
            texture: source,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyTextureInfo {
            texture: &plane.y_texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        size,
    );
}

/// Upload a single R8Unorm plane to a GPU texture.
fn upload_plane(gpu: &GpuContext, texture: &wgpu::Texture, data: &[u8], width: u32, height: u32) {
    gpu.queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        data,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(width),
            rows_per_image: Some(height),
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
}

/// Upload YUV420P planes (Y full-res, U/V half-res) to GPU textures.
fn upload_yuv(
    gpu: &GpuContext,
    plane: &PlaneResources,
    y: &[u8],
    u: &[u8],
    v: &[u8],
) -> Result<(), RenderError> {
    let w = plane.width;
    let h = plane.height;
    let uv_w = w / 2;
    let uv_h = h / 2;

    if y.len() != (w * h) as usize {
        return Err(RenderError::FrameSizeMismatch {
            expected: (w * h) as usize,
            actual: y.len(),
        });
    }
    if u.len() != (uv_w * uv_h) as usize {
        return Err(RenderError::FrameSizeMismatch {
            expected: (uv_w * uv_h) as usize,
            actual: u.len(),
        });
    }
    if v.len() != (uv_w * uv_h) as usize {
        return Err(RenderError::FrameSizeMismatch {
            expected: (uv_w * uv_h) as usize,
            actual: v.len(),
        });
    }

    upload_plane(gpu, &plane.y_texture, y, w, h);
    upload_plane(gpu, &plane.u_texture, u, uv_w, uv_h);
    upload_plane(gpu, &plane.v_texture, v, uv_w, uv_h);
    Ok(())
}

/// Upload NV12 planes (Y full-res, interleaved UV half-res) to GPU textures.
///
/// UV plane is `Rg8Unorm` at half resolution in each dimension.
/// Each texel contains (U, V) as two bytes.
fn upload_nv12(
    gpu: &GpuContext,
    plane: &PlaneResources,
    y: &[u8],
    uv: &[u8],
) -> Result<(), RenderError> {
    let w = plane.width;
    let h = plane.height;
    let uv_w = w / 2;
    let uv_h = h / 2;

    if y.len() != (w * h) as usize {
        return Err(RenderError::FrameSizeMismatch {
            expected: (w * h) as usize,
            actual: y.len(),
        });
    }
    if uv.len() != (uv_w * uv_h * 2) as usize {
        return Err(RenderError::FrameSizeMismatch {
            expected: (uv_w * uv_h * 2) as usize,
            actual: uv.len(),
        });
    }

    upload_plane(gpu, &plane.y_texture, y, w, h);
    // UV plane is Rg8Unorm: 2 bytes per texel, so bytes_per_row = uv_w * 2
    gpu.queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &plane.u_texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        uv,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(uv_w * 2),
            rows_per_image: Some(uv_h),
        },
        wgpu::Extent3d {
            width: uv_w,
            height: uv_h,
            depth_or_array_layers: 1,
        },
    );
    Ok(())
}

/// Build the view matrix for the virtual camera.
///
/// Camera sits at `position` and looks at the origin (corner where the two
/// planes meet) by default. This matches v1 Three.js where the OrbitControls
/// target is `[0, 0, 0]`. `yaw` rotates around Y (left/right from center),
/// `pitch` rotates around X (up/down).
/// Cancels this frame's content rotation `rotation` (scaled axis, radians,
/// about the eye): the view looks at where the content moved, so the
/// picture holds still. Identity for a zero rotation.
fn sway_compensation(position: &[f32; 3], rotation: [f32; 3]) -> Matrix4<f32> {
    let axis = nalgebra::Vector3::new(rotation[0], rotation[1], rotation[2]);
    if axis.norm() < 1e-9 {
        return Matrix4::identity();
    }
    let eye = crate::projection::VirtualCamera::new(position).eye;
    let undo = UnitQuaternion::from_scaled_axis(axis).inverse();
    Matrix4::new_translation(&eye) * undo.to_homogeneous() * Matrix4::new_translation(&-eye)
}

/// The leveled frame's forward and up axes for a rig with `rig_tilt`
/// and `rig_roll` (radians): the frame the rendered view pans in, with
/// the horizon level. Shared by [`view_matrix`] and the stitch seam
/// ([`Seam`](crate::projection::seam::Seam)), which stands vertical in
/// this frame.
pub(crate) fn level_axes(
    position: &[f32; 3],
    rig_tilt: f32,
    rig_roll: f32,
) -> (nalgebra::Vector3<f32>, nalgebra::Vector3<f32>) {
    let cam = crate::projection::VirtualCamera::new(position);
    let mut base_forward = cam.base_forward;
    let base_right = cam.base_right;
    let mut world_up = crate::projection::VirtualCamera::world_up();

    // Rig tilt: rotate the entire reference frame around the base right axis.
    // This tilts "up" and "forward" so that yaw/pitch operate in the tilted
    // coordinate system. Panning in this tilted frame naturally introduces
    // roll that compensates for edge distortion from a tilted camera rig.
    if rig_tilt.abs() > 1e-6 {
        let tilt_q =
            UnitQuaternion::from_axis_angle(&nalgebra::Unit::new_normalize(base_right), rig_tilt);
        base_forward = tilt_q * base_forward;
        world_up = tilt_q * world_up;
    }

    // Rig roll: rotate around the forward axis to correct lateral lean.
    // Negated because roll describes the camera's lean direction, and we
    // need to rotate the opposite way to straighten the horizon.
    // (Tilt is not negated because it shifts the view center to match
    // where the camera points, which is the same direction.)
    if rig_roll.abs() > 1e-6 {
        let roll_q = UnitQuaternion::from_axis_angle(
            &nalgebra::Unit::new_normalize(base_forward),
            -rig_roll,
        );
        world_up = roll_q * world_up;
    }
    (base_forward, world_up)
}

/// Where the panorama direction (`yaw`, `pitch`, radians, as
/// [`camera_to_panorama`](crate::projection::camera_to_panorama) gives
/// it) appears in a view rendered with `viewport` at `aspect`
/// (width / height) and `vertical_scale`: normalized output coordinates
/// (x right, y down, `[0, 1]` on screen; outside that off screen), or
/// `None` behind the view.
pub(crate) fn project_direction(
    scene: &SceneGeometry,
    viewport: &ResolvedViewport,
    aspect: f32,
    vertical_scale: f32,
    yaw: f32,
    pitch: f32,
) -> Option<(f32, f32)> {
    let projection = vertical_scale_matrix(vertical_scale)
        * Perspective3::new(
            aspect,
            viewport.config.fov_degrees.to_radians(),
            NEAR_PLANE,
            FAR_PLANE,
        )
        .to_homogeneous();
    let view = view_matrix(
        &scene.camera_position,
        viewport.position.yaw,
        viewport.position.pitch,
        viewport.config.rig_tilt,
        viewport.config.rig_roll,
    ) * sway_compensation(&scene.camera_position, viewport.frame_rotation);
    let cam = crate::projection::VirtualCamera::new(&scene.camera_position);
    let point = Point3::from(cam.eye + cam.yaw_pitch_to_direction(yaw, pitch));
    let clip = projection * view * point.to_homogeneous();
    if clip.w <= 1e-6 {
        return None;
    }
    let (x, y) = (clip.x / clip.w, clip.y / clip.w);
    Some(((x + 1.0) * 0.5, (1.0 - y) * 0.5))
}

/// The panorama directions (yaw, pitch, radians) along the border of a
/// view rendered with `viewport` at `aspect` and `vertical_scale`,
/// clockwise from the top-left corner, `per_edge` points per edge.
pub(crate) fn view_border(
    scene: &SceneGeometry,
    viewport: &ResolvedViewport,
    aspect: f32,
    vertical_scale: f32,
    per_edge: usize,
) -> Vec<(f32, f32)> {
    let projection = vertical_scale_matrix(vertical_scale)
        * Perspective3::new(
            aspect,
            viewport.config.fov_degrees.to_radians(),
            NEAR_PLANE,
            FAR_PLANE,
        )
        .to_homogeneous();
    let view = view_matrix(
        &scene.camera_position,
        viewport.position.yaw,
        viewport.position.pitch,
        viewport.config.rig_tilt,
        viewport.config.rig_roll,
    ) * sway_compensation(&scene.camera_position, viewport.frame_rotation);
    let (Some(inv_projection), Some(inv_view)) = (projection.try_inverse(), view.try_inverse())
    else {
        return Vec::new();
    };
    let cam = crate::projection::VirtualCamera::new(&scene.camera_position);
    let n = per_edge.max(1);
    let corners = [(-1.0_f32, 1.0_f32), (1.0, 1.0), (1.0, -1.0), (-1.0, -1.0)];
    let mut out = Vec::with_capacity(4 * n);
    for e in 0..4 {
        let (a, b) = (corners[e], corners[(e + 1) % 4]);
        for k in 0..n {
            let f = k as f32 / n as f32;
            let (x, y) = (a.0 + (b.0 - a.0) * f, a.1 + (b.1 - a.1) * f);
            // The ray in camera space, then turned into the world (a
            // direction: no translation).
            let p = inv_projection * nalgebra::Vector4::new(x, y, 0.5, 1.0);
            if p.w.abs() < 1e-12 {
                continue;
            }
            let ray = nalgebra::Vector4::new(p.x / p.w, p.y / p.w, p.z / p.w, 0.0);
            let w = inv_view * ray;
            let dir = nalgebra::Vector3::new(w.x, w.y, w.z).normalize();
            let a = cam.direction_to_yaw_pitch(&dir);
            out.push((a.yaw, a.pitch));
        }
    }
    out
}

fn view_matrix(
    position: &[f32; 3],
    yaw: f32,
    pitch: f32,
    rig_tilt: f32,
    rig_roll: f32,
) -> Matrix4<f32> {
    // Basis is owned by VirtualCamera so view_matrix and the yaw/pitch
    // decomposition in projection.rs share a single source of truth.
    // The right-handed `(base_forward, base_right, world_up)` triple
    // makes view_matrix's yaw sign agree with
    // `direction_to_yaw_pitch` without any downstream sign reconciliation.
    let cam = crate::projection::VirtualCamera::new(position);
    let eye = Point3::from(cam.eye);
    let base_right = cam.base_right;
    let (base_forward, world_up) = level_axes(position, rig_tilt, rig_roll);

    // Yaw: rotate around the (possibly tilted) up axis
    let up_axis = nalgebra::Unit::new_normalize(world_up);
    let yaw_q = UnitQuaternion::from_axis_angle(&up_axis, yaw);
    // Pitch: rotate around the yaw-rotated right axis
    let right = yaw_q * base_right;
    let pitch_q = UnitQuaternion::from_axis_angle(&nalgebra::Unit::new_normalize(right), pitch);
    let rotation = pitch_q * yaw_q;
    let forward = rotation * base_forward;
    let up = rotation * world_up;
    let target = Point3::from(eye.coords + forward);
    nalgebra::Isometry3::look_at_rh(&eye, &target, &up).to_homogeneous()
}

/// Build the GPU uniform struct for one plane.
///
/// `flip_180`: when true, the shader flips UV coordinates to apply
/// 180-degree rotation. Used by the GPU zero-copy path where the CPU
/// buffer-reversal trick from the software decode path is not possible.
pub(crate) fn build_gpu_uniforms(
    mvp: &Matrix4<f32>,
    camera: &CameraParams,
    is_right: bool,
    blend_width: f32,
    input_format: InputFormat,
    flip_180: bool,
    is_full_range: bool,
) -> GpuUniforms {
    let w = camera.width as f32;
    let h = camera.height as f32;
    GpuUniforms {
        mvp: matrix4_to_columns(mvp),
        intrinsics: [
            camera.fx as f32 / w,
            camera.fy as f32 / h,
            camera.cx as f32 / w,
            camera.cy as f32 / h,
        ],
        dist: [
            camera.d[0] as f32,
            camera.d[1] as f32,
            camera.d[2] as f32,
            camera.d[3] as f32,
        ],
        color_scale: [1.0, 1.0, 1.0, 0.0],
        color_offset_blend: [0.0, 0.0, 0.0, blend_width],
        flags: [
            is_right as u32,
            match input_format {
                InputFormat::Yuv420p => 0,
                InputFormat::Nv12 => 1,
                InputFormat::Bgra => 2,
            },
            flip_180 as u32,
            is_full_range as u32,
        ],
        // Full correction for normal stitching. LensPreviewRenderer
        // overrides this field for the single-camera preview mode.
        lens_preview: [1.0, 0.0, 0.0, 0.0],
        // No seam: the right plane fades in at its own edge until
        // `set_seam` places one.
        seam_xform: [[0.0; 4]; 4],
        seam_params: [0.0; 4],
        seam_yaw: [[0.0; 4]; SEAM_ROWS / 4],
        // No color match until `set_seam_match`.
        match_gain: [[1.0; 4]; SEAM_ROWS / 2],
        match_params: [0.0; 4],
        // No image adjustment until `Renderer::set_image_adjust`.
        adjust: ImageAdjust::NEUTRAL.to_uniform(),
    }
}

/// Valid range for [`Renderer::set_vertical_scale`].
pub const VERTICAL_SCALE_RANGE: std::ops::RangeInclusive<f32> = 0.5..=2.0;

/// Check a vertical scale is finite and in [`VERTICAL_SCALE_RANGE`].
///
/// # Errors
/// Returns a description when it is not.
pub fn validate_vertical_scale(scale: f32) -> Result<(), String> {
    if scale.is_finite() && VERTICAL_SCALE_RANGE.contains(&scale) {
        Ok(())
    } else {
        Err(format!(
            "vertical scale must be between {} and {}, got {scale}",
            VERTICAL_SCALE_RANGE.start(),
            VERTICAL_SCALE_RANGE.end()
        ))
    }
}

/// Clip-space scale that changes the picture's height-to-width ratio by
/// `scale`.
///
/// It only ever magnifies one axis: a squash (`scale < 1`) widens
/// everything by `1 / scale`, a stretch magnifies the height by `scale`.
/// The view frustum therefore only narrows, so it never shows past the
/// coverage the pan clamp already allows for the configured FOV (no
/// black edges), at the cost of a slightly tighter shot.
pub(crate) fn vertical_scale_matrix(scale: f32) -> Matrix4<f32> {
    let (sx, sy) = if scale < 1.0 {
        (1.0 / scale, 1.0)
    } else {
        (1.0, scale)
    };
    Matrix4::new_nonuniform_scaling(&nalgebra::Vector3::new(sx, sy, 1.0))
}

/// Convert a nalgebra `Matrix4` to column-major `[[f32; 4]; 4]` for wgpu.
pub(crate) fn matrix4_to_columns(m: &Matrix4<f32>) -> [[f32; 4]; 4] {
    let s = m.as_slice();
    [
        [s[0], s[1], s[2], s[3]],
        [s[4], s[5], s[6], s[7]],
        [s[8], s[9], s[10], s[11]],
        [s[12], s[13], s[14], s[15]],
    ]
}

/// OpenGL to wgpu clip space correction: Z from \[-1,1\] to \[0,1\].
///
/// nalgebra's `Perspective3` uses OpenGL conventions. wgpu expects
/// clip space Z in [0, 1], so we apply this correction.
#[rustfmt::skip]
pub(crate) fn opengl_to_wgpu_matrix() -> Matrix4<f32> {
    Matrix4::new(
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 0.5, 0.5,
        0.0, 0.0, 0.0, 1.0,
    )
}

#[cfg(test)]
mod tests {
    #[test]
    fn vertical_scale_only_zooms_in() {
        use super::{validate_vertical_scale, vertical_scale_matrix};
        let id = vertical_scale_matrix(1.0);
        assert_eq!(id, nalgebra::Matrix4::identity());
        // Squash: widen x, keep y.
        let m = vertical_scale_matrix(0.8);
        assert!((m[(0, 0)] - 1.25).abs() < 1e-6 && (m[(1, 1)] - 1.0).abs() < 1e-6);
        // Stretch: magnify y, keep x.
        let m = vertical_scale_matrix(1.2);
        assert!((m[(0, 0)] - 1.0).abs() < 1e-6 && (m[(1, 1)] - 1.2).abs() < 1e-6);
        // Height-to-width ratio of the content changes by the scale.
        for s in [0.7_f32, 0.9, 1.1, 1.5] {
            let m = vertical_scale_matrix(s);
            assert!((m[(1, 1)] / m[(0, 0)] - s).abs() < 1e-6);
        }
        assert!(validate_vertical_scale(1.0).is_ok());
        assert!(validate_vertical_scale(0.4).is_err());
        assert!(validate_vertical_scale(f32::NAN).is_err());
    }

    use super::*;

    #[test]
    fn uniforms_are_normalized() {
        let camera = CameraParams {
            width: 3840,
            height: 2160,
            fx: 1796.32,
            fy: 1797.22,
            cx: 1919.37,
            cy: 1063.17,
            d: [0.0342, 0.0677, -0.0741, 0.0299],
        };
        let mvp = Matrix4::identity();
        let u = build_gpu_uniforms(
            &mvp,
            &camera,
            false,
            0.0,
            InputFormat::Yuv420p,
            false,
            false,
        );

        // fx/width ≈ 0.4678
        assert!((u.intrinsics[0] - 1796.32 / 3840.0).abs() < 1e-4);
        // cy/height ≈ 0.4922
        assert!((u.intrinsics[3] - 1063.17 / 2160.0).abs() < 1e-4);
        // is_right = 0, use_nv12 = 0
        assert_eq!(u.flags[0], 0);
        assert_eq!(u.flags[1], 0);
    }

    #[test]
    fn opengl_to_wgpu_maps_z() {
        let m = opengl_to_wgpu_matrix();
        // Point at Z = -1 (OpenGL near) should map to Z = 0 (wgpu near)
        let p = m * nalgebra::Vector4::new(0.0, 0.0, -1.0, 1.0);
        assert!((p.z - (-0.5 + 0.5)).abs() < 1e-5); // -0.5 + 0.5 = 0
        // Point at Z = 1 (OpenGL far) should map to Z = 1 (wgpu far)
        let p = m * nalgebra::Vector4::new(0.0, 0.0, 1.0, 1.0);
        assert!((p.z - 1.0).abs() < 1e-5);
    }

    #[test]
    fn view_border_projects_onto_the_frame_edge() {
        let scene = SceneGeometry::from_layout_with_aspect(
            &crate::calibration::PlaneLayout {
                camera_axis_offset: 0.24,
                intersect: 0.54,
                x_ty: 0.0,
                x_rz: 0.0,
                z_rx: 0.0,
                x_rx: 0.0,
                z_rz: 0.0,
            },
            16.0 / 9.0,
        );
        let viewport = ResolvedViewport {
            config: crate::render::viewport::ViewportConfig {
                fov_degrees: 40.0,
                rig_tilt: 0.1,
                rig_roll: 0.03,
                ..Default::default()
            },
            position: crate::detect::director::ViewportPosition {
                yaw: -0.4,
                pitch: -0.15,
                fov_degrees: None,
            },
            frame_rotation: [0.0; 3],
        };
        let border = view_border(&scene, &viewport, 2.0, 1.0, 4);
        assert_eq!(border.len(), 16);
        for &(yaw, pitch) in &border {
            let (x, y) = project_direction(&scene, &viewport, 2.0, 1.0, yaw, pitch).unwrap();
            let edge = x
                .abs()
                .min((x - 1.0).abs())
                .min(y.abs())
                .min((y - 1.0).abs());
            assert!(edge < 1e-3, "({x}, {y}) is not on the frame edge");
        }
        // Top-left first, then clockwise along the top.
        let (x0, y0) =
            project_direction(&scene, &viewport, 2.0, 1.0, border[0].0, border[0].1).unwrap();
        assert!(x0 < 1e-3 && y0 < 1e-3, "({x0}, {y0})");
    }

    #[test]
    fn project_direction_puts_the_view_centre_mid_screen() {
        let scene = SceneGeometry::from_layout_with_aspect(
            &crate::calibration::PlaneLayout {
                camera_axis_offset: 0.24,
                intersect: 0.54,
                x_ty: 0.0,
                x_rz: 0.0,
                z_rx: 0.0,
                x_rx: 0.0,
                z_rz: 0.0,
            },
            16.0 / 9.0,
        );
        let viewport = |yaw: f32, pitch: f32, tilt: f32| ResolvedViewport {
            config: crate::render::viewport::ViewportConfig {
                fov_degrees: 60.0,
                rig_tilt: tilt,
                ..Default::default()
            },
            position: crate::detect::director::ViewportPosition {
                yaw,
                pitch,
                fov_degrees: None,
            },
            frame_rotation: [0.0; 3],
        };
        // Untilted: the view direction lands in the middle; a point to
        // the left (higher yaw) lands left of it.
        let v = viewport(0.3, -0.2, 0.0);
        let (x, y) = project_direction(&scene, &v, 16.0 / 9.0, 1.0, 0.3, -0.2).unwrap();
        assert!((x - 0.5).abs() < 1e-4 && (y - 0.5).abs() < 1e-4, "{x} {y}");
        let (xl, _) = project_direction(&scene, &v, 16.0 / 9.0, 1.0, 0.4, -0.2).unwrap();
        let (_, yu) = project_direction(&scene, &v, 16.0 / 9.0, 1.0, 0.3, -0.1).unwrap();
        assert!(yu < 0.5, "higher pitch is higher on screen: {yu}");
        assert!(xl < 0.48, "higher yaw is further left: {xl}");
        // Behind the view.
        assert!(project_direction(&scene, &v, 16.0 / 9.0, 1.0, 0.3 + 3.1, 0.2).is_none());
        // Tilted rig: whatever the view looks along lands mid-screen.
        let v = viewport(0.5, -0.1, 0.15);
        let view = view_matrix(&scene.camera_position, 0.5, -0.1, 0.15, 0.0);
        let ahead = view.try_inverse().unwrap() * nalgebra::Vector4::new(0.0, 0.0, -1.0, 1.0);
        let cam = crate::projection::VirtualCamera::new(&scene.camera_position);
        let dir = (nalgebra::Vector3::new(ahead.x, ahead.y, ahead.z) - cam.eye).normalize();
        let world = cam.direction_to_yaw_pitch(&dir);
        let p = project_direction(&scene, &v, 16.0 / 9.0, 1.0, world.yaw, world.pitch).unwrap();
        assert!(
            (p.0 - 0.5).abs() < 1e-3 && (p.1 - 0.5).abs() < 1e-3,
            "{p:?}"
        );
    }

    #[test]
    fn view_matrix_self_consistent_with_direction_to_yaw_pitch() {
        // Step 1e (un-ignored by Step 2's VirtualCamera basis fix):
        // directions synthesized at a known (yaw, pitch), run through
        // direction_to_yaw_pitch, then fed to view_matrix, must
        // transform a point on the dir ray to the camera's -Z axis
        // (the right-hand convention nalgebra::Isometry3::look_at_rh
        // uses).
        //
        // rig_tilt and rig_roll are both zero here: direction_to_yaw_pitch
        // does not take them (Model 4), so any non-zero tilt/roll
        // would break the round-trip by definition. Step 4 lands
        // RigCorrection and unblocks the full (yaw, pitch, tilt, roll)
        // version of this test.
        let camera_position = [0.24_f32, 0.0, 0.24];
        let yaw_steps = [-1.0_f32, -0.5, -0.1, 0.0, 0.1, 0.5, 1.0];
        let pitch_steps = [-0.6_f32, -0.2, 0.0, 0.2, 0.6];

        for &yaw in &yaw_steps {
            for &pitch in &pitch_steps {
                let dir = crate::projection::yaw_pitch_to_direction(yaw, pitch, &camera_position);
                let pos = crate::projection::direction_to_yaw_pitch(&dir, &camera_position);

                let view = view_matrix(&camera_position, pos.yaw, pos.pitch, 0.0, 0.0);

                // A point at eye + dir (unit step along the direction)
                // must land on camera-space -Z at distance 1.
                let target = nalgebra::Vector4::new(
                    camera_position[0] + dir.x,
                    camera_position[1] + dir.y,
                    camera_position[2] + dir.z,
                    1.0,
                );
                let cam = view * target;

                assert!(
                    cam.x.abs() < 1e-4,
                    "x should be zero (on camera forward axis), got {} at yaw={yaw} pitch={pitch}",
                    cam.x
                );
                assert!(
                    cam.y.abs() < 1e-4,
                    "y should be zero (on camera forward axis), got {} at yaw={yaw} pitch={pitch}",
                    cam.y
                );
                assert!(
                    (cam.z + 1.0).abs() < 1e-4,
                    "z should be -1 (camera looks down -Z), got {} at yaw={yaw} pitch={pitch}",
                    cam.z
                );
            }
        }
    }
}
