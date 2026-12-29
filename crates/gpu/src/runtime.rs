//! Minimal runtime around CUDA/ROCm devices

mod bindings;
#[cfg(feature = "cuda")]
pub mod cuda;
#[cfg(feature = "metal")]
pub mod metal;
#[cfg(all(feature = "metal", not(target_os = "macos")))]
compile_error!("the `metal` feature requires macOS");
mod dialect;
pub mod mock;
#[cfg(feature = "rocm")]
pub mod rocm;

use std::{
    ffi::{CString, c_void},
    fmt,
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
};

pub use bindings::{CUDA_WARP_SIZE, DeviceProps, Dim3, GemmConfig};
pub use dialect::Dialect;

/// Marker trait for the CUDA and ROCm runtimes to implement
pub trait Gpu: bindings::GpuBindings<Err = Self::Error, Ptr = Self::DevicePtr> {
    type Error: fmt::Debug + Eq + From<String>;
    type DevicePtr: Copy + Default + Eq + Ord;
}

impl<G: bindings::GpuBindings> Gpu for G {
    type Error = G::Err;
    type DevicePtr = G::Ptr;
}

/// A GPU device, allowing the safe management of device streams
pub struct Device<G: Gpu> {
    ordinal: i32,
    context: G::Ctx,
    device: G::Dev,
    props: DeviceProps,
}

unsafe impl<G: Gpu> Send for Device<G> {}
unsafe impl<G: Gpu> Sync for Device<G> {}

impl<G: Gpu> Drop for Device<G> {
    fn drop(&mut self) {
        unsafe {
            let _ = G::context_destroy(self.device);
        }
    }
}

impl<G: Gpu> Device<G> {
    pub fn count() -> Result<usize, G::Error> {
        unsafe {
            G::driver_init()?;
            Ok(G::device_count()? as usize)
        }
    }

    pub fn new(ordinal: i32) -> Result<Arc<Self>, G::Error> {
        let count = Self::count()?;
        if !usize::try_from(ordinal).is_ok_and(|o| o < count) {
            return Err(format!("Attempted to create GPU{ordinal}, but only {count} device(s) are available!").into());
        }

        let device = unsafe { G::device_get(ordinal)? };
        let context = unsafe { G::context_create(device)? };
        let props = unsafe { G::device_props(device)? };

        Ok(Arc::new(Self { ordinal, context, device, props }))
    }

    pub fn ordinal(&self) -> i32 {
        self.ordinal
    }

    pub fn props(&self) -> &DeviceProps {
        &self.props
    }

    pub fn dialect(&self) -> Dialect {
        self.props.dialect()
    }

    pub fn can_access_peer(&self, peer: &Self) -> Result<bool, G::Error> {
        if self.ordinal == peer.ordinal {
            return Ok(true);
        }

        self.set()?;
        unsafe { G::device_can_access_peer(self.device, peer.device) }
    }

    pub fn enable_peer_access(&self, peer: &Self) -> Result<bool, G::Error> {
        if self.ordinal == peer.ordinal {
            return Ok(true);
        }

        if !self.can_access_peer(peer)? {
            return Ok(false);
        }

        unsafe { G::context_enable_peer_access(peer.context)? };
        Ok(true)
    }

    pub fn disable_peer_access(&self, peer: &Self) -> Result<(), G::Error> {
        if self.ordinal == peer.ordinal || !self.can_access_peer(peer)? {
            return Ok(());
        }

        self.set()?;
        unsafe { G::context_disable_peer_access(peer.context) }
    }

    pub(crate) fn check_same(&self, other: &Self, what: &str) -> Result<(), G::Error> {
        if self.ordinal != other.ordinal {
            return Err(format!("Attempted to use GPU{} {what} on GPU{}!", other.ordinal, self.ordinal).into());
        }

        Ok(())
    }

    /// Set this device as currently active for this thread,
    /// which should be done before calling most runtime functions
    pub fn set(&self) -> Result<(), G::Error> {
        unsafe { G::context_set(self.context) }
    }

    /// Block the current thread until all queued device work
    /// has finished executing
    pub fn sync(&self) -> Result<(), G::Error> {
        self.set()?;
        unsafe { G::context_sync() }
    }

    /// Create a new stream on this device
    pub fn new_stream(self: &Arc<Self>) -> Result<Arc<Stream<G>>, G::Error> {
        Stream::new(self.clone())
    }

    /// Alocate `bytes` amount of memory on this device, **blocking
    /// the entire device until done**
    pub fn malloc(&self, bytes: usize) -> Result<G::DevicePtr, G::Error> {
        self.sync()?;
        let ptr = unsafe { G::context_malloc(bytes)? };
        self.sync()?;
        Ok(ptr)
    }

    /// Free the given device pointer, **potentially blocking the
    /// entire device until done**
    ///
    /// ### Safety
    ///
    /// User must ensure `ptr` is pointing to a valid device allocation
    pub unsafe fn free(&self, ptr: G::DevicePtr) -> Result<(), G::Error> {
        self.sync()?;
        unsafe { G::context_free(ptr)? }
        self.sync()
    }

    /// Allocate `bytes` amount of page-locked (pinned) host memory,
    /// which allows host <-> device copies to be truly asynchronous
    pub fn malloc_host(&self, bytes: usize) -> Result<*mut c_void, G::Error> {
        self.set()?;
        unsafe { G::host_malloc(bytes) }
    }

    /// Free the given pinned host pointer
    ///
    /// ### Safety
    ///
    /// User must ensure `ptr` was returned by `malloc_host` with the same
    /// number of `bytes`, and is not in use by any queued operations
    pub unsafe fn free_host(&self, ptr: *mut c_void, bytes: usize) -> Result<(), G::Error> {
        self.set()?;
        unsafe { G::host_free(ptr, bytes) }
    }

    /// Memset the given number of `bytes` starting at `ptr` to `value`
    ///
    /// ### Safety
    /// User must ensure `ptr` is pointing to a valid device allocation of size at least `bytes`
    pub unsafe fn memset(&self, ptr: G::DevicePtr, bytes: usize, value: u8) -> Result<(), G::Error> {
        self.sync()?;
        unsafe { G::context_memset(ptr, bytes, value)? }
        self.sync()
    }

    /// Memcpy the given number of `bytes` starting at `src` to `dst`
    ///
    /// ### Safety
    /// User must ensure `src` is a valid device pointer and `dst` is a valid host pointer,
    /// both at least of size `bytes`
    pub unsafe fn memcpy_d2h(&self, src: G::DevicePtr, dst: *mut c_void, bytes: usize) -> Result<(), G::Error> {
        self.sync()?;
        unsafe { G::context_memcpy_d2h(dst, src, bytes)? }
        self.sync()
    }

    /// Memcpy the given number of `bytes` starting at `src` to `dst`
    ///
    /// ### Safety
    /// User must ensure `src` is a valid host pointer and `dst` is a valid device pointer,
    /// both at least of size `bytes`
    pub unsafe fn memcpy_h2d(&self, src: *const c_void, dst: G::DevicePtr, bytes: usize) -> Result<(), G::Error> {
        self.sync()?;
        unsafe { G::context_memcpy_h2d(dst, src, bytes)? }
        self.sync()
    }
}

/// A GPU stream associated with a GPU device
///
/// Safely handles the stream creation, destruction and syncing,
/// but exposes the raw unsafe stream operations such as allocating,
/// copying and launching kernels
pub struct Stream<G: Gpu> {
    id: usize,
    inner: G::Stream,
    device: Arc<Device<G>>,
    /// Number of buffers acquired so far by the current capture, if there is one
    capture: Mutex<Option<usize>>,
}

impl<G: Gpu> Drop for Stream<G> {
    fn drop(&mut self) {
        let _ = self.sync();
        let _ = unsafe { G::stream_destroy(self.inner) };
    }
}

impl<G: Gpu> PartialEq for Stream<G> {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id
    }
}

impl<G: Gpu> Eq for Stream<G> {}

impl<G: Gpu> Stream<G> {
    /// The device that this stream resides on
    pub fn device(&self) -> Arc<Device<G>> {
        self.device.clone()
    }

    /// Created a new stream on the given `device`
    pub fn new(device: Arc<Device<G>>) -> Result<Arc<Self>, G::Error> {
        device.set()?;

        let inner = unsafe { G::stream_create()? };

        static ID: AtomicUsize = AtomicUsize::new(0);

        Ok(Arc::new(Self { id: ID.fetch_add(1, Ordering::SeqCst), inner, device, capture: Mutex::new(None) }))
    }

    /// Block the host thread until all queued operations on this
    /// stream have completed
    pub fn sync(&self) -> Result<(), G::Error> {
        self.check_not_capturing("sync")?;
        self.device.set()?;
        unsafe { G::stream_sync(self.inner) }
    }

    /// Queue allocating `bytes` amount of memory on this stream
    pub fn malloc(&self, bytes: usize) -> Result<G::DevicePtr, G::Error> {
        self.check_not_capturing("allocate on")?;
        if !self.device.props.stream_mem_alloc {
            return Err("Stream-Ordered Memory Allocator not supported!".to_string().into());
        }

        self.device.set()?;
        unsafe { G::stream_malloc(self.inner, bytes) }
    }

    /// Queue freeing the given device pointer on this stream
    ///
    /// ### Safety
    ///
    /// User must ensure `ptr` is pointing to a valid device allocation
    pub unsafe fn free(&self, ptr: G::DevicePtr) -> Result<(), G::Error> {
        self.check_not_capturing("free on")?;
        if !self.device.props.stream_mem_alloc {
            return Err("Stream-Ordered Memory Allocator not supported!".to_string().into());
        }

        self.device.set()?;
        unsafe { G::stream_free(self.inner, ptr) }
    }

    /// Queue setting each byte in the `bytes` amount of memory on the
    /// device starting at `ptr` to `value` on this stream
    ///
    /// ### Safety
    ///
    /// User must ensure that `ptr` is pointing to a valid allocation
    /// on the device
    ///
    /// User must ensure that `ptr` remains valid until the memset has
    /// been ensured to have completed via a stream sync
    pub unsafe fn memset(&self, ptr: G::DevicePtr, bytes: usize, value: u8) -> Result<(), G::Error> {
        self.device.set()?;
        unsafe { G::stream_memset(self.inner, ptr, bytes, value) }
    }

    /// Queue a copy of `bytes` amount of memory from `src` to `dst`
    /// on this stream, where `src` and `dst` resides on host/device
    /// respectively
    ///
    /// ### Safety
    ///
    /// User must ensure that `src` and `dst` are pointing to valid
    /// allocations on the respective host/device
    ///
    /// User must ensure that `src` and `dst` remain valid until the
    /// copy has been ensured to have completed via a stream sync
    pub unsafe fn memcpy_h2d(&self, src: *const c_void, dst: G::DevicePtr, bytes: usize) -> Result<(), G::Error> {
        self.check_not_capturing("copy from the host on")?;
        self.device.set()?;
        unsafe { G::stream_memcpy_h2d(self.inner, dst, src, bytes) }
    }

    /// Queue a copy of `bytes` amount of memory from `src` to `dst`
    /// on this stream, where `src` and `dst` resides on device/host
    /// respectively
    ///
    /// ### Safety
    ///
    /// User must ensure that `src` and `dst` are pointing to valid
    /// allocations on the respective device/host
    ///
    /// User must ensure that `src` and `dst` remain valid until the
    /// copy has been ensured to have completed via a stream sync
    pub unsafe fn memcpy_d2h(&self, src: G::DevicePtr, dst: *mut c_void, bytes: usize) -> Result<(), G::Error> {
        self.check_not_capturing("copy to the host on")?;
        self.device.set()?;
        unsafe { G::stream_memcpy_d2h(self.inner, dst, src, bytes) }
    }

    pub fn record(&self, event: &Event<G>) -> Result<(), G::Error> {
        self.check_not_capturing("record an event on")?;
        self.device.check_same(&event.device, "event")?;
        self.device.set()?;
        unsafe { G::event_record(event.inner, self.inner) }
    }

    pub fn wait(&self, event: &Event<G>) -> Result<(), G::Error> {
        self.check_not_capturing("wait for an event on")?;
        self.device.set()?;
        unsafe { G::stream_wait_event(self.inner, event.inner) }
    }

    /// ### Safety
    ///
    /// User must ensure that `src` and `dst` are valid allocations on this stream's device, of at
    /// least `src_offset + bytes` and `dst_offset + bytes` bytes respectively, that remain valid
    /// until the copy has been ensured to have completed via a stream sync
    pub unsafe fn memcpy_d2d(
        &self,
        src: G::DevicePtr,
        src_offset: usize,
        dst: G::DevicePtr,
        dst_offset: usize,
        bytes: usize,
    ) -> Result<(), G::Error> {
        self.device.set()?;
        unsafe { G::stream_memcpy_d2d(self.inner, dst, dst_offset, src, src_offset, bytes) }
    }

    /// ### Safety
    ///
    /// User must ensure that `src` and `dst` are valid allocations on `src_device` and `dst_device`,
    /// of at least `src_offset + bytes` and `dst_offset + bytes` bytes respectively, that remain
    /// valid until the copy has been ensured to have completed via a stream sync
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn memcpy_peer(
        &self,
        src: G::DevicePtr,
        src_offset: usize,
        src_device: &Device<G>,
        dst: G::DevicePtr,
        dst_offset: usize,
        dst_device: &Device<G>,
        bytes: usize,
    ) -> Result<(), G::Error> {
        let (s, d, o) = (src_device.ordinal, dst_device.ordinal, self.device.ordinal);
        if o != s && o != d {
            return Err(format!("Attempted to copy GPU{s} -> GPU{d} on GPU{o} stream!").into());
        }

        self.device.set()?;
        unsafe {
            G::stream_memcpy_peer(
                self.inner,
                dst,
                dst_device.context,
                dst_offset,
                src,
                src_device.context,
                src_offset,
                bytes,
            )
        }
    }

    pub(crate) fn is_capturing(&self) -> bool {
        self.capture.lock().unwrap().is_some()
    }

    pub(crate) fn note_acquired(&self) {
        if let Some(acquired) = self.capture.lock().unwrap().as_mut() {
            *acquired += 1;
        }
    }

    fn check_not_capturing(&self, what: &str) -> Result<(), G::Error> {
        if self.is_capturing() {
            return Err(format!("Attempted to {what} a stream that is being captured!").into());
        }

        Ok(())
    }

    /// Record work queued on this stream instead of running it, until `end_capture`
    pub(crate) fn begin_capture(&self) -> Result<(), G::Error> {
        self.check_not_capturing("capture")?;

        if !self.device.props.graphs {
            return Err("Graphs not supported!".to_string().into());
        }

        self.device.set()?;
        unsafe { G::stream_begin_capture(self.inner)? };
        *self.capture.lock().unwrap() = Some(0);

        Ok(())
    }

    /// Get the captured work, and the number of buffers that were acquired for it
    pub(crate) fn end_capture(&self) -> Result<(CapturedWork<G>, usize), G::Error> {
        let acquired = self.capture.lock().unwrap().take().ok_or_else(|| "Not being captured!".to_string())?;
        self.device.set()?;
        let inner = unsafe { G::stream_end_capture(self.inner)? };

        Ok((CapturedWork { inner, device: self.device.clone() }, acquired))
    }

    /// ### Safety
    ///
    /// Everything used by the captured work must remain valid until it has been
    /// ensured to have completed via a stream sync, as must `work` itself
    pub(crate) unsafe fn launch_captured(&self, work: &CapturedWork<G>) -> Result<(), G::Error> {
        self.check_not_capturing("launch a graph on")?;
        self.device.check_same(&work.device, "graph")?;
        self.device.set()?;
        unsafe { G::graph_launch(work.inner, self.inner) }
    }
}

/// Raw handle for work captured from a stream
pub(crate) struct CapturedWork<G: Gpu> {
    inner: G::Graph,
    device: Arc<Device<G>>,
}

impl<G: Gpu> Drop for CapturedWork<G> {
    fn drop(&mut self) {
        let _ = self.device.set();
        let _ = unsafe { G::graph_destroy(self.inner) };
    }
}

pub struct Event<G: Gpu> {
    inner: G::Event,
    device: Arc<Device<G>>,
}

impl<G: Gpu> Drop for Event<G> {
    fn drop(&mut self) {
        let _ = self.device.set();
        let _ = unsafe { G::event_destroy(self.inner) };
    }
}

impl<G: Gpu> Event<G> {
    pub fn new(device: Arc<Device<G>>) -> Result<Self, G::Error> {
        device.set()?;
        let inner = unsafe { G::event_create()? };
        Ok(Self { inner, device })
    }

    /// Block the host thread until all work captured by the most
    /// recent record of this event has completed
    pub fn sync(&self) -> Result<(), G::Error> {
        self.device.set()?;
        unsafe { G::event_sync(self.inner) }
    }

    pub fn device(&self) -> Arc<Device<G>> {
        self.device.clone()
    }
}

pub struct Module<G: Gpu> {
    module: G::Module,
    device: Arc<Device<G>>,
}

impl<G: Gpu> Drop for Module<G> {
    fn drop(&mut self) {
        let _ = self.device.set();
        let _ = unsafe { G::module_destroy(self.module) };
    }
}

impl<G: Gpu> Module<G> {
    /// Compiles the source code and loads the resulting module
    /// onto the device
    pub fn new(device: Arc<Device<G>>, source_code: impl Into<String>) -> Result<Arc<Self>, G::Error> {
        device.set()?;

        let mut options = Vec::new();
        if let Some(arch) = device.props().arch() {
            let s = format!("--gpu-architecture={arch}");
            options.push(CString::new(s).unwrap())
        }

        if device.props().is_rocm() {
            options.push(CString::new("-munsafe-fp-atomics").unwrap());

            if let Ok(name) = std::env::var("GCN_ARCH_NAME") {
                options.push(CString::new(format!("--offload-arch={name}")).unwrap());
            }
        }

        let mut options_ptrs = Vec::new();
        for opt in &options {
            options_ptrs.push(opt.as_ptr());
        }

        let opt_ptr_ptr = if options_ptrs.is_empty() { std::ptr::null() } else { options_ptrs.as_ptr() };

        let src = CString::new(source_code.into()).map_err(|e| format!("{e:?}"))?;
        let code = unsafe { G::program_compile(&src, options_ptrs.len() as i32, opt_ptr_ptr)? };
        let module = unsafe { G::module_create(code.as_ptr().cast())? };

        Ok(Arc::new(Self { device, module }))
    }

    /// Get kernel with given name from module
    pub fn get_kernel(self: Arc<Self>, name: impl Into<String>) -> Result<Kernel<G>, G::Error> {
        self.device.set()?;

        let name = name.into();
        let cname = CString::new(name.clone()).map_err(|e| format!("{e:?}"))?;
        let kernel = unsafe { G::module_get_kernel(self.module, &cname)? };

        unsafe {
            G::kernel_load(kernel)?;
        }

        Ok(Kernel { name, kernel, module: self.clone() })
    }

    /// Get device that this module is on
    pub fn device(&self) -> Arc<Device<G>> {
        self.device.clone()
    }
}

pub struct Kernel<G: Gpu> {
    name: String,
    kernel: G::Kernel,
    module: Arc<Module<G>>,
}

impl<G: Gpu> Drop for Kernel<G> {
    fn drop(&mut self) {
        let _ = self.module.device.set();
        let _ = unsafe { G::kernel_destroy(self.kernel) };
    }
}

impl<G: Gpu> Kernel<G> {
    /// Queue a GPU kernel for execution on this stream.
    ///
    /// ### Safety
    ///
    /// User must ensure that invoking the provided kernel with
    /// the given arguments does not invoke undefined behaviour
    ///
    /// User must ensure that all device pointers in the `args`
    /// remain valid until the kernel has been ensured to have
    /// completed via a stream sync
    pub unsafe fn launch(
        &self,
        stream: &Stream<G>,
        grid_dim: Dim3,
        block_size: u32,
        args: &mut [*mut c_void],
        smem: u32,
    ) -> Result<(), G::Error> {
        let o1 = stream.device.ordinal();
        let o2 = self.module.device.ordinal();
        if o1 != o2 {
            return Err(format!("Attempted to launch GPU{o1} kernel on GPU{o2}!").into());
        }

        if block_size > 1024 {
            return Err(format!("Attempted to launch kernel with {block_size} > 1024 threads per block!").into());
        }

        let block_dim = Dim3 { x: block_size, y: 1, z: 1 };

        stream.device.set()?;
        unsafe { G::kernel_launch(self.kernel, stream.inner, grid_dim, block_dim, args, smem) }
    }

    /// Get the name of the kernel
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Get the raw kernel handle
    pub fn id(&self) -> G::Kernel {
        self.kernel
    }

    /// Get the device that this kernel is on
    pub fn device(&self) -> Arc<Device<G>> {
        self.module.device()
    }
}

pub struct Blas<G: Gpu> {
    handle: G::BlasHandle,
    device: Arc<Device<G>>,
}

impl<G: Gpu> Drop for Blas<G> {
    fn drop(&mut self) {
        let _ = self.device.set();
        let _ = unsafe { G::blas_destroy(self.handle) };
    }
}

impl<G: Gpu> Blas<G> {
    pub fn new(device: Arc<Device<G>>) -> Result<Self, G::Error> {
        device.set()?;
        let handle = unsafe { G::blas_create() }?;
        Ok(Self { handle, device })
    }

    /// ### Safety
    ///
    /// Valid pointers, non-overlapping ABb with C, etc
    pub unsafe fn gemm(
        &self,
        stream: &Stream<G>,
        cfg: GemmConfig,
        a: G::DevicePtr,
        b: G::DevicePtr,
        c: G::DevicePtr,
    ) -> Result<(), G::Error> {
        self.device.check_same(&stream.device, "stream")?;
        self.device.set()?;
        unsafe {
            G::blas_set_stream(self.handle, stream.inner)?;
            G::blas_gemm(self.handle, cfg, a, b, c)
        }
    }

    /// ### Safety
    ///
    /// Valid pointers, non-overlapping ABb with C, etc
    pub unsafe fn batched_gemm(
        &self,
        stream: &Stream<G>,
        batch: usize,
        cfg: GemmConfig,
        a: G::DevicePtr,
        b: G::DevicePtr,
        c: G::DevicePtr,
    ) -> Result<(), G::Error> {
        self.device.check_same(&stream.device, "stream")?;
        self.device.set()?;
        unsafe {
            G::blas_set_stream(self.handle, stream.inner)?;
            G::blas_gemm_batched(self.handle, batch.try_into().unwrap(), cfg, a, b, c)
        }
    }
}

#[cfg(any(feature = "cuda", feature = "rocm", feature = "metal"))]
#[cfg(test)]
mod tests {
    use super::*;

    fn create_malloc_copy_sync_drop<G: Gpu>() -> Result<(), G::Error> {
        let host_src = [1.0f32, 2.0, 3.0, 4.0];
        let mut host_dst = [0.0, 0.0, 0.0, 0.0];

        let device = Device::<G>::new(0)?;
        let stream = device.new_stream()?;

        unsafe {
            let dev_ptr = device.malloc(16)?;
            stream.sync()?;
            stream.memcpy_h2d(host_src.as_ptr().cast(), dev_ptr, 16)?;
            stream.memcpy_d2h(dev_ptr, host_dst.as_mut_ptr().cast(), 16)?;
            stream.sync()?;
            device.free(dev_ptr)?;
        }

        assert_eq!(host_dst, host_src);

        Ok(())
    }

    fn multiple_device_instances<G: Gpu>() -> Result<(), G::Error> {
        let a = Device::<G>::new(0)?;
        let sa = a.new_stream()?;
        let b = Device::<G>::new(0)?;
        let sb = b.new_stream()?;

        drop(sa);
        drop(a);
        drop(sb);
        drop(b);

        Ok(())
    }

    fn compile_load_execute_kernel<G: Gpu>() -> Result<(), G::Error> {
        let host_src = [1.0f32, 2.0, 3.0, 4.0];
        let mut host_dst = [0.0, 0.0, 0.0, 0.0];

        let device = Device::<G>::new(0)?;
        let stream = device.new_stream()?;

        let kernel_src = match device.dialect() {
            Dialect::CudaHip => {
                "extern \"C\" __global__ void add_one(const float* src, float* dst) {
                    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
                    dst[tid] = src[tid] + 1.0;
                }"
            }
            Dialect::Msl => {
                "#include <metal_stdlib>
                using namespace metal;
                kernel void add_one(
                    device const float* src [[buffer(0)]],
                    device float* dst [[buffer(1)]],
                    uint tid [[thread_position_in_grid]]
                ) {
                    dst[tid] = src[tid] + 1.0;
                }"
            }
        };

        let kernel = Module::new(device.clone(), kernel_src)?.get_kernel("add_one")?;

        unsafe {
            let dev_src = device.malloc(16)?;
            let dev_dst = device.malloc(16)?;

            stream.memcpy_h2d(host_src.as_ptr().cast(), dev_src, 16)?;

            let gdim = Dim3 { x: 1, y: 1, z: 1 };
            let mut args = Vec::new();
            args.push((&dev_src) as *const G::DevicePtr as *mut c_void);
            args.push((&dev_dst) as *const G::DevicePtr as *mut c_void);

            kernel.launch(&stream, gdim, 4, &mut args, 0)?;

            stream.sync()?;
            stream.memcpy_d2h(dev_dst, host_dst.as_mut_ptr().cast(), 16)?;

            device.free(dev_src)?;
            device.free(dev_dst)?;
        }

        for (d, s) in host_dst.into_iter().zip(host_src) {
            assert_eq!(d, s + 1.0);
        }

        Ok(())
    }

    #[cfg(feature = "cuda")]
    mod cuda {
        use crate::runtime::cuda::{Cuda, CudaError};

        #[test]
        fn create_malloc_copy_sync_drop() -> Result<(), CudaError> {
            super::create_malloc_copy_sync_drop::<Cuda>()
        }

        #[test]
        fn multiple_device_instances() -> Result<(), CudaError> {
            super::multiple_device_instances::<Cuda>()
        }

        #[test]
        fn compile_load_execute_kernel() -> Result<(), CudaError> {
            super::compile_load_execute_kernel::<Cuda>()
        }
    }

    #[cfg(feature = "rocm")]
    mod rocm {
        use crate::runtime::rocm::{ROCm, ROCmError};

        #[test]
        fn create_malloc_copy_sync_drop() -> Result<(), ROCmError> {
            super::create_malloc_copy_sync_drop::<ROCm>()
        }

        #[test]
        fn multiple_device_instances() -> Result<(), ROCmError> {
            super::multiple_device_instances::<ROCm>()
        }

        #[test]
        fn compile_load_execute_kernel() -> Result<(), ROCmError> {
            super::compile_load_execute_kernel::<ROCm>()
        }
    }

    #[cfg(feature = "metal")]
    mod metal {
        use crate::runtime::metal::{Metal, MetalError};

        #[test]
        fn create_malloc_copy_sync_drop() -> Result<(), MetalError> {
            super::create_malloc_copy_sync_drop::<Metal>()
        }

        #[test]
        fn multiple_device_instances() -> Result<(), MetalError> {
            super::multiple_device_instances::<Metal>()
        }

        #[test]
        fn compile_load_execute_kernel() -> Result<(), MetalError> {
            super::compile_load_execute_kernel::<Metal>()
        }
    }
}
