use std::{
    ffi::{CStr, c_char, c_int, c_uint, c_void},
    fmt,
};

use bullet_compiler::tensor::DType;

use crate::runtime::Dialect;

/// Kernel grid or block dimensions
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct Dim3 {
    pub x: u32,
    pub y: u32,
    pub z: u32,
}

#[derive(Clone, Copy, Debug)]
pub struct GemmConfig {
    pub row_mjr_a: bool,
    pub row_mjr_b: bool,
    pub m: c_int,
    pub n: c_int,
    pub k: c_int,
    pub alpha: f32,
    pub beta: f32,
    pub dtype: DType,
}

/// Every CUDA device has 32 threads per warp
pub const CUDA_WARP_SIZE: usize = 32;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceProps {
    pub(super) name: String,
    pub(super) warp_size: Option<u8>,
    pub(super) stream_mem_alloc: bool,
    pub(super) vec_atomics: bool,
    pub(super) graphs: bool,
    pub(super) arch: Option<String>,
    pub(super) dialect: Dialect,
    pub(super) is_rocm: bool,
}

impl DeviceProps {
    /// Props for codegen tests, so that kernel generation can be exercised for
    /// every dialect without the corresponding device (or feature) being present.
    #[cfg(test)]
    pub(crate) fn testing(dialect: Dialect, warp_size: Option<u8>, is_rocm: bool) -> Self {
        Self {
            name: "testing".into(),
            warp_size,
            stream_mem_alloc: false,
            vec_atomics: false,
            graphs: false,
            arch: None,
            dialect,
            is_rocm,
        }
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn warp_size(&self) -> Option<u8> {
        self.warp_size
    }

    pub fn stream_mem_alloc(&self) -> bool {
        self.stream_mem_alloc
    }

    pub fn vec_atomics(&self) -> bool {
        self.vec_atomics
    }

    /// Whether work can be captured from a stream, see [`Graph`](crate::graph::Graph)
    pub fn supports_graphs(&self) -> bool {
        self.graphs
    }

    pub fn arch(&self) -> Option<&str> {
        self.arch.as_deref()
    }

    pub fn dialect(&self) -> Dialect {
        self.dialect
    }

    pub fn is_rocm(&self) -> bool {
        self.is_rocm
    }

    /// Whether kernels can sum over a warp of [`CUDA_WARP_SIZE`] threads
    pub fn supports_warp_sum(&self) -> bool {
        self.dialect == Dialect::CudaHip && !self.is_rocm && self.warp_size.map(usize::from) == Some(CUDA_WARP_SIZE)
    }
}

/// This is a private trait, so nobody outside the crate can access these methods
/// and instead must go through the `Device` and `Stream` structs
#[allow(clippy::missing_safety_doc)]
pub trait GpuBindings: 'static {
    type Err: fmt::Debug + Eq + From<String>;
    type Dev: Copy;
    type Ptr: Copy + Default + Eq + Ord;
    type Ctx: Copy;
    type Stream: Copy;
    type Event: Copy;
    type Graph: Copy;
    type BlasHandle: Copy;
    type Kernel: Copy;
    type Module: Copy;

    unsafe fn driver_init() -> Result<(), Self::Err>;

    unsafe fn device_get(ordinal: c_int) -> Result<Self::Dev, Self::Err>;

    unsafe fn device_count() -> Result<c_int, Self::Err>;

    unsafe fn device_props(device: Self::Dev) -> Result<DeviceProps, Self::Err>;

    unsafe fn device_can_access_peer(device: Self::Dev, peer: Self::Dev) -> Result<bool, Self::Err>;

    unsafe fn context_create(device: Self::Dev) -> Result<Self::Ctx, Self::Err>;

    unsafe fn context_destroy(device: Self::Dev) -> Result<(), Self::Err>;

    unsafe fn context_set(ctx: Self::Ctx) -> Result<(), Self::Err>;

    unsafe fn context_sync() -> Result<(), Self::Err>;

    unsafe fn context_enable_peer_access(peer: Self::Ctx) -> Result<(), Self::Err>;

    unsafe fn context_disable_peer_access(peer: Self::Ctx) -> Result<(), Self::Err>;

    unsafe fn context_malloc(bytes: usize) -> Result<Self::Ptr, Self::Err>;

    unsafe fn context_free(dev_ptr: Self::Ptr) -> Result<(), Self::Err>;

    unsafe fn context_memset(dev_ptr: Self::Ptr, bytes: usize, value: u8) -> Result<(), Self::Err>;

    unsafe fn context_memcpy_d2h(dst: *mut c_void, src: Self::Ptr, bytes: usize) -> Result<(), Self::Err>;

    unsafe fn context_memcpy_h2d(dst: Self::Ptr, src: *const c_void, bytes: usize) -> Result<(), Self::Err>;

    unsafe fn host_malloc(bytes: usize) -> Result<*mut c_void, Self::Err>;

    unsafe fn host_free(ptr: *mut c_void, bytes: usize) -> Result<(), Self::Err>;

    unsafe fn stream_create() -> Result<Self::Stream, Self::Err>;

    unsafe fn stream_destroy(stream: Self::Stream) -> Result<(), Self::Err>;

    unsafe fn stream_sync(stream: Self::Stream) -> Result<(), Self::Err>;

    unsafe fn stream_malloc(stream: Self::Stream, bytes: usize) -> Result<Self::Ptr, Self::Err>;

    unsafe fn stream_free(stream: Self::Stream, dev_ptr: Self::Ptr) -> Result<(), Self::Err>;

    unsafe fn stream_memset(stream: Self::Stream, dev_ptr: Self::Ptr, bytes: usize, value: u8)
    -> Result<(), Self::Err>;

    unsafe fn stream_memcpy_d2h(
        stream: Self::Stream,
        dst: *mut c_void,
        src: Self::Ptr,
        bytes: usize,
    ) -> Result<(), Self::Err>;

    unsafe fn stream_memcpy_h2d(
        stream: Self::Stream,
        dst: Self::Ptr,
        src: *const c_void,
        bytes: usize,
    ) -> Result<(), Self::Err>;

    unsafe fn stream_memcpy_d2d(
        stream: Self::Stream,
        dst: Self::Ptr,
        dst_offset: usize,
        src: Self::Ptr,
        src_offset: usize,
        bytes: usize,
    ) -> Result<(), Self::Err>;

    #[allow(clippy::too_many_arguments)]
    unsafe fn stream_memcpy_peer(
        stream: Self::Stream,
        dst: Self::Ptr,
        dst_ctx: Self::Ctx,
        dst_offset: usize,
        src: Self::Ptr,
        src_ctx: Self::Ctx,
        src_offset: usize,
        bytes: usize,
    ) -> Result<(), Self::Err>;

    unsafe fn event_create() -> Result<Self::Event, Self::Err>;

    unsafe fn event_destroy(event: Self::Event) -> Result<(), Self::Err>;

    unsafe fn event_record(event: Self::Event, stream: Self::Stream) -> Result<(), Self::Err>;

    /// Block the host until the most recent record of `event` has completed
    unsafe fn event_sync(event: Self::Event) -> Result<(), Self::Err>;

    unsafe fn stream_wait_event(stream: Self::Stream, event: Self::Event) -> Result<(), Self::Err>;

    /// Record work queued on `stream` rather than running it, until `stream_end_capture`
    unsafe fn stream_begin_capture(_stream: Self::Stream) -> Result<(), Self::Err> {
        Err("Graphs not supported!".to_string().into())
    }

    /// Must take `stream` out of capture mode even when returning an error
    unsafe fn stream_end_capture(_stream: Self::Stream) -> Result<Self::Graph, Self::Err> {
        Err("Graphs not supported!".to_string().into())
    }

    unsafe fn graph_launch(_graph: Self::Graph, _stream: Self::Stream) -> Result<(), Self::Err> {
        Err("Graphs not supported!".to_string().into())
    }

    unsafe fn graph_destroy(_graph: Self::Graph) -> Result<(), Self::Err> {
        Err("Graphs not supported!".to_string().into())
    }

    unsafe fn kernel_load(func: Self::Kernel) -> Result<(), Self::Err>;

    unsafe fn kernel_destroy(kernel: Self::Kernel) -> Result<(), Self::Err>;

    unsafe fn kernel_launch(
        func: Self::Kernel,
        stream: Self::Stream,
        grid_dim: Dim3,
        block_dim: Dim3,
        args: &mut [*mut c_void],
        smem: c_uint,
    ) -> Result<(), Self::Err>;

    unsafe fn module_create(code: *const c_void) -> Result<Self::Module, Self::Err>;

    unsafe fn module_destroy(module: Self::Module) -> Result<(), Self::Err>;

    unsafe fn module_get_kernel(module: Self::Module, kernel_name: &CStr) -> Result<Self::Kernel, Self::Err>;

    unsafe fn program_compile(
        source_code: &CStr,
        num_options: c_int,
        options: *const *const c_char,
    ) -> Result<Vec<c_char>, Self::Err>;

    unsafe fn blas_create() -> Result<Self::BlasHandle, Self::Err>;

    unsafe fn blas_destroy(handle: Self::BlasHandle) -> Result<(), Self::Err>;

    unsafe fn blas_set_stream(handle: Self::BlasHandle, stream: Self::Stream) -> Result<(), Self::Err>;

    unsafe fn blas_gemm(
        handle: Self::BlasHandle,
        config: GemmConfig,
        a: Self::Ptr,
        b: Self::Ptr,
        c: Self::Ptr,
    ) -> Result<(), Self::Err>;

    unsafe fn blas_gemm_batched(
        handle: Self::BlasHandle,
        batch_size: c_int,
        config: GemmConfig,
        a: Self::Ptr,
        b: Self::Ptr,
        c: Self::Ptr,
    ) -> Result<(), Self::Err>;
}

const _C_INT_IS_I32: () = assert!(std::mem::size_of::<i32>() == std::mem::size_of::<c_int>());
const _C_UINT_IS_U32: () = assert!(std::mem::size_of::<u32>() == std::mem::size_of::<c_uint>());
