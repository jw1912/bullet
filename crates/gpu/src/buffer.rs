//! Simple GPU buffer, managed by a guard and a stream-syncing wrapper

use std::{
    any::Any,
    borrow::Borrow,
    ffi::c_void,
    marker::PhantomData,
    ops::Deref,
    sync::{Arc, Mutex},
};

use bullet_compiler::tensor::{DType, TValue, bf16, f16};

use crate::runtime::{Device, Event, Gpu, Stream};

/// Anything that needs to outlive work queued on a stream
pub(crate) type KeptAlive = Vec<Box<dyn Any>>;

/// Keeps buffer ownership alive on a given stream until
/// dropped, at which point it syncs the stream
///
/// By default this waits for everything on the stream, use
/// `checkpoint` to allow for more work to be queued behind
/// this without also having to wait for that
pub struct SyncOnDrop<G: Gpu> {
    stream: Arc<Stream<G>>,
    guards: Vec<BufferGuard<G>>,
    values: KeptAlive,
    checkpoint: Option<Event<G>>,
    /// Whether this only covers work that is being captured, so not actually queued
    captured: bool,
    synced: bool,
}

impl<G: Gpu> Drop for SyncOnDrop<G> {
    fn drop(&mut self) {
        if !self.synced {
            self.wait().unwrap();
        }
    }
}

impl<G: Gpu> SyncOnDrop<G> {
    pub fn new(stream: Arc<Stream<G>>) -> Self {
        let captured = stream.is_capturing();
        Self { stream, guards: Vec::new(), values: Vec::new(), checkpoint: None, captured, synced: false }
    }

    pub fn sync(mut self) -> Result<(), G::Error> {
        self.wait()?;
        self.synced = true;
        Ok(())
    }

    fn wait(&self) -> Result<(), G::Error> {
        if self.captured && self.stream.is_capturing() {
            return Ok(());
        }

        match &self.checkpoint {
            Some(event) => event.sync(),
            None => self.stream.sync(),
        }
    }

    /// Mark the current end of the stream as the point this needs to
    /// wait for, rather than waiting for whatever has been queued by
    /// the time it is synced
    ///
    /// All work using the attached buffers has already been queued, so
    /// is always covered. Attaching anything else clears the checkpoint.
    pub fn checkpoint(&mut self) -> Result<(), G::Error> {
        let event = Event::new(self.stream.device())?;
        self.stream.record(&event)?;
        self.checkpoint = Some(event);
        Ok(())
    }

    /// Take over the buffers and value of another guard on the same
    /// stream, so that they can all be synced at once
    pub fn absorb<T: 'static>(&mut self, other: SyncOnValue<G, T>) -> Result<(), G::Error> {
        if other.sync.stream != self.stream {
            return Err("Guard is for a different stream!".to_string().into());
        }

        let SyncOnValue { mut sync, value } = other;

        self.checkpoint = None;
        self.captured &= sync.captured;
        self.guards.append(&mut sync.guards);
        self.values.append(&mut sync.values);
        self.values.push(Box::new(value));

        // everything it was protecting is now protected by `self`
        sync.synced = true;

        Ok(())
    }

    /// Take everything this is keeping alive, for work which was only captured
    pub(crate) fn into_captured(mut self) -> (Vec<Arc<Buffer<G>>>, KeptAlive) {
        self.synced = true;
        (self.guards.iter().map(|guard| guard.0.clone()).collect(), std::mem::take(&mut self.values))
    }

    pub(crate) fn keep_alive(&mut self, value: impl Any) {
        self.values.push(Box::new(value));
    }

    pub fn stream(&self) -> Arc<Stream<G>> {
        self.stream.clone()
    }

    pub fn guards(&self) -> &[BufferGuard<G>] {
        &self.guards
    }

    pub fn attach(&mut self, guard: BufferGuard<G>) -> Result<(), G::Error> {
        if guard.owner().unwrap() != self.stream {
            return Err("Guard is owned by a different stream!".to_string().into());
        }

        self.checkpoint = None;
        self.guards.push(guard);

        Ok(())
    }
}

/// Like `SyncOnDrop` but with an attached value
pub struct SyncOnValue<G: Gpu, T> {
    sync: SyncOnDrop<G>,
    value: T,
}

impl<G: Gpu, T> SyncOnValue<G, T> {
    pub fn new(sync: SyncOnDrop<G>, value: T) -> Self {
        Self { sync, value }
    }

    /// Consume self, which causes a stream sync, and return
    /// stored value
    pub fn value(self) -> Result<T, G::Error> {
        self.sync.sync()?;
        Ok(self.value)
    }

    pub(crate) fn into_parts(self) -> (SyncOnDrop<G>, T) {
        (self.sync, self.value)
    }

    /// See `SyncOnDrop::checkpoint`
    pub fn checkpoint(&mut self) -> Result<(), G::Error> {
        self.sync.checkpoint()
    }

    /// Get a reference to the stored value
    ///
    /// ### Safety
    ///
    /// This is marked as blanket "unsafe" because some values may
    /// require stream syncing before they can legally be accessed
    pub unsafe fn value_ref(&self) -> &T {
        &self.value
    }

    /// Drop the stored value, returning the SyncOnDrop only (so
    /// not syncing)
    ///
    /// ### Safety
    ///
    /// This is marked as blanket "unsafe" because some values may
    /// require stream syncing before they can legally be dropped
    pub unsafe fn detach_value(self) -> SyncOnDrop<G> {
        self.sync
    }

    pub fn stream(&self) -> Arc<Stream<G>> {
        self.sync.stream()
    }

    pub fn guards(&self) -> &[BufferGuard<G>] {
        self.sync.guards()
    }

    pub fn attach_guard(&mut self, guard: BufferGuard<G>) {
        self.sync.checkpoint = None;
        self.sync.guards.push(guard);
    }

    pub fn attach_value<U>(self, other: U) -> SyncOnValue<G, (T, U)> {
        SyncOnValue { sync: self.sync, value: (self.value, other) }
    }
}

pub struct Buffer<G: Gpu> {
    ptr: G::DevicePtr,
    dtype: DType,
    size: usize,
    device: Arc<Device<G>>,
    owner: Mutex<Option<(Arc<Stream<G>>, usize)>>,
}

impl<G: Gpu> Drop for Buffer<G> {
    fn drop(&mut self) {
        unsafe {
            self.device.free(self.ptr).unwrap();
        }
    }
}

impl<G: Gpu> Buffer<G> {
    /// New uninitialised buffer on the device with given size and dtype
    ///
    /// ### Safety
    ///
    /// The user must ensure that the memory is initialised before it
    /// is ever read
    pub unsafe fn uninit(device: &Arc<Device<G>>, dtype: DType, size: usize) -> Result<Arc<Self>, G::Error> {
        if size == 0 {
            return Err("Attempted to allocated 0-size device memory!".to_string().into());
        }

        let ptr = device.malloc(dtype.bytes() * size)?;

        Ok(Arc::new(Self { ptr, dtype, size, device: device.clone(), owner: Mutex::new(None) }))
    }

    /// New zeroed buffer on the device with given size and dtype
    pub fn zeroed(device: &Arc<Device<G>>, dtype: DType, size: usize) -> Result<Arc<Self>, G::Error> {
        unsafe {
            let buf = Self::uninit(device, dtype, size)?;
            device.memset(buf.ptr, buf.bytes(), 0)?;
            Ok(buf)
        }
    }

    pub fn dtype(&self) -> DType {
        self.dtype
    }

    pub fn size(&self) -> usize {
        self.size
    }

    /// Size of the buffer in raw bytes
    pub fn bytes(&self) -> usize {
        self.dtype.bytes() * self.size
    }

    pub fn device(&self) -> Arc<Device<G>> {
        self.device.clone()
    }

    pub fn owner(&self) -> Option<Arc<Stream<G>>> {
        self.owner.lock().unwrap().as_ref().map(|x| x.0.clone())
    }

    /// Take "ownership" of this buffer with the given stream,
    /// allowing acces to the raw device pointer
    ///
    /// Returns an error if this buffer is already owned by a
    /// different stream
    pub fn acquire(self: &Arc<Self>, stream: Arc<Stream<G>>) -> Result<BufferGuard<G>, G::Error> {
        self.device.check_same(&stream.device(), "stream")?;
        unsafe { self.acquire_unchecked(stream) }
    }

    unsafe fn acquire_unchecked(self: &Arc<Self>, stream: Arc<Stream<G>>) -> Result<BufferGuard<G>, G::Error> {
        let mut owner = self.owner.lock().unwrap();
        let acquiring = stream.clone();

        if let Some((owning, count)) = owner.as_mut() {
            if owning.as_ref() == stream.as_ref() {
                *count += 1;
            } else {
                return Err("Buffer is already owned!".to_string().into());
            }
        } else {
            *owner = Some((stream, 1));
        }

        drop(owner);
        acquiring.note_acquired();

        Ok(BufferGuard(self.clone()))
    }

    /// Copy buffer to host on the given stream
    pub fn to_host_async(self: &Arc<Self>, stream: &Arc<Stream<G>>) -> Result<SyncOnValue<G, TValue>, G::Error> {
        let guard = self.clone().acquire(stream.clone())?;
        let mut value = TValue::zeros(guard.dtype, guard.size);

        unsafe {
            stream.memcpy_d2h(guard.ptr(), value.mut_ptr(), guard.bytes())?;
        }

        let mut sync = SyncOnDrop::new(stream.clone());
        sync.attach(guard)?;

        Ok(SyncOnValue::new(sync, value))
    }

    /// Queue a copy into pinned host memory on the given stream, which unlike
    /// `to_host_async` does not block the host until the stream reaches the copy
    pub fn to_pinned_async(
        self: &Arc<Self>,
        stream: &Arc<Stream<G>>,
        value: PinnedBuffer<G>,
    ) -> Result<SyncOnValue<G, PinnedBuffer<G>>, G::Error> {
        self.check_matches(value.dtype(), value.size())?;

        let guard = self.acquire(stream.clone())?;

        unsafe {
            stream.memcpy_d2h(guard.ptr(), value.ptr, guard.bytes())?;
        }

        let mut sync = SyncOnDrop::new(stream.clone());
        sync.attach(guard)?;

        Ok(SyncOnValue::new(sync, value))
    }

    fn check_matches(&self, dtype: DType, size: usize) -> Result<(), G::Error> {
        if self.size() != size {
            return Err(format!("Mismatched sizes: {} != {size}", self.size()).into());
        }

        if self.dtype() != dtype {
            return Err(format!("Mismatched DType: {:?} != {dtype:?}", self.dtype()).into());
        }

        Ok(())
    }

    /// Copy buffer to host
    pub fn to_host(self: &Arc<Self>) -> Result<TValue, G::Error> {
        let mut value = TValue::zeros(self.dtype, self.size);

        unsafe {
            self.device.memcpy_d2h(self.ptr, value.mut_ptr(), self.bytes())?;
        }

        Ok(value)
    }

    /// Create buffer from host values on the given device
    pub fn from_host(device: &Arc<Device<G>>, value: &TValue) -> Result<Arc<Self>, G::Error> {
        unsafe {
            let buf = Self::uninit(device, value.dtype(), value.size())?;
            device.memcpy_h2d(value.ptr(), buf.ptr, buf.bytes())?;
            Ok(buf)
        }
    }

    pub fn copy_from_host_async<'a>(
        self: &Arc<Self>,
        stream: &Arc<Stream<G>>,
        value: &'a TValue,
    ) -> Result<SyncOnValue<G, &'a TValue>, G::Error> {
        if self.size() != value.size() {
            return Err(format!("Mismatched sizes: {} != {}", self.size(), value.size()).into());
        }

        if self.dtype() != value.dtype() {
            return Err(format!("Mismatched DType: {:?} != {:?}", self.dtype(), value.dtype()).into());
        }

        unsafe {
            let mut sync = SyncOnDrop::new(stream.clone());
            let guard = self.clone().acquire(stream.clone())?;

            stream.memcpy_h2d(value.ptr(), guard.ptr(), guard.bytes())?;

            sync.attach(guard)?;
            Ok(SyncOnValue::new(sync, value))
        }
    }

    pub fn copy_from_host(self: &Arc<Self>, value: &TValue) -> Result<(), G::Error> {
        if self.size() != value.size() {
            return Err(format!("Mismatched sizes: {} != {}", self.size(), value.size()).into());
        }

        if self.dtype() != value.dtype() {
            return Err(format!("Mismatched DType: {:?} != {:?}", self.dtype(), value.dtype()).into());
        }

        unsafe { self.device.memcpy_h2d(value.ptr(), self.ptr, self.bytes()) }
    }

    /// Create buffer from pinned host values on the given device
    pub fn from_pinned(device: &Arc<Device<G>>, value: &PinnedBuffer<G>) -> Result<Arc<Self>, G::Error> {
        unsafe {
            let buf = Self::uninit(device, value.dtype(), value.size())?;
            device.memcpy_h2d(value.ptr(), buf.ptr, buf.bytes())?;
            Ok(buf)
        }
    }

    /// Queue a copy from pinned host values on the given stream, which
    /// can overlap with other work queued on the device
    ///
    /// The host values may be either borrowed or (shared) owned
    pub fn copy_from_pinned_async<V: Borrow<PinnedBuffer<G>>>(
        self: &Arc<Self>,
        stream: &Arc<Stream<G>>,
        value: V,
    ) -> Result<SyncOnValue<G, V>, G::Error> {
        let pinned: &PinnedBuffer<G> = value.borrow();
        self.check_matches(pinned.dtype(), pinned.size())?;

        unsafe {
            let mut sync = SyncOnDrop::new(stream.clone());
            let guard = self.clone().acquire(stream.clone())?;

            stream.memcpy_h2d(pinned.ptr(), guard.ptr(), guard.bytes())?;

            sync.attach(guard)?;
            Ok(SyncOnValue::new(sync, value))
        }
    }

    pub fn copy_from_async(
        self: &Arc<Self>,
        stream: &Arc<Stream<G>>,
        src: &Arc<Self>,
    ) -> Result<SyncOnDrop<G>, G::Error> {
        if self.size() != src.size() {
            return Err(format!("Mismatched sizes: {} != {}", self.size(), src.size()).into());
        }

        self.copy_range_from_async(stream, 0, src, 0, self.size())
    }

    pub fn copy_range_from_async(
        self: &Arc<Self>,
        stream: &Arc<Stream<G>>,
        dst_start: usize,
        src: &Arc<Self>,
        src_start: usize,
        len: usize,
    ) -> Result<SyncOnDrop<G>, G::Error> {
        if Arc::ptr_eq(self, src) {
            return Err("Cannot copy a buffer into itself!".to_string().into());
        }

        if self.dtype() != src.dtype() {
            return Err(format!("Mismatched DType: {:?} != {:?}", self.dtype(), src.dtype()).into());
        }

        if len == 0 {
            return Err("Attempted 0-size copy!".to_string().into());
        }

        let in_bounds = |start: usize, size: usize| start.checked_add(len).is_some_and(|end| end <= size);
        if !in_bounds(dst_start, self.size()) || !in_bounds(src_start, src.size()) {
            return Err("Copy range out of bounds!".to_string().into());
        }

        let (s, d, o) = (src.device.ordinal(), self.device.ordinal(), stream.device().ordinal());
        if o != s && o != d {
            return Err(format!("Attempted to copy GPU{s} -> GPU{d} on GPU{o} stream!").into());
        }

        let dst_guard = unsafe { self.acquire_unchecked(stream.clone())? };
        let src_guard = unsafe { src.acquire_unchecked(stream.clone())? };

        let bytes = self.dtype.bytes();
        let (dst_offset, src_offset) = (dst_start * bytes, src_start * bytes);
        let (src_ptr, dst_ptr) = (src_guard.ptr(), dst_guard.ptr());

        unsafe {
            if s == d {
                stream.memcpy_d2d(src_ptr, src_offset, dst_ptr, dst_offset, len * bytes)?;
            } else {
                stream.memcpy_peer(src_ptr, src_offset, &src.device, dst_ptr, dst_offset, &self.device, len * bytes)?;
            }
        }

        let mut sync = SyncOnDrop::new(stream.clone());
        sync.attach(dst_guard)?;
        sync.attach(src_guard)?;

        Ok(sync)
    }
}

/// Element types that can be stored in a `PinnedBuffer`
pub trait PinnedElement: Copy + 'static {
    const DTYPE: DType;
}

impl PinnedElement for f32 {
    const DTYPE: DType = DType::F32;
}

impl PinnedElement for f16 {
    const DTYPE: DType = DType::F16;
}

impl PinnedElement for i32 {
    const DTYPE: DType = DType::I32;
}

impl PinnedElement for bf16 {
    const DTYPE: DType = DType::Bf16;
}

/// Page-locked (pinned) host buffer, which allows copies
/// between it and the device to be truly asynchronous
///
/// The buffer has a fixed `capacity`, but its logical `size`
/// can be changed freely within that, which makes it
/// suitable for reuse
pub struct PinnedBuffer<G: Gpu> {
    ptr: *mut c_void,
    dtype: DType,
    size: usize,
    capacity: usize,
    device: Arc<Device<G>>,
}

// The buffer uniquely owns its allocation, like a `Vec`
unsafe impl<G: Gpu> Send for PinnedBuffer<G> {}
unsafe impl<G: Gpu> Sync for PinnedBuffer<G> {}

impl<G: Gpu> Drop for PinnedBuffer<G> {
    fn drop(&mut self) {
        unsafe {
            self.device.free_host(self.ptr, self.dtype.bytes() * self.capacity).unwrap();
        }
    }
}

impl<G: Gpu> PinnedBuffer<G> {
    /// New zeroed pinned buffer with given dtype, and both size and capacity `capacity`
    pub fn zeroed(device: &Arc<Device<G>>, dtype: DType, capacity: usize) -> Result<Self, G::Error> {
        if capacity == 0 {
            return Err("Attempted to allocated 0-size pinned memory!".to_string().into());
        }

        let bytes = dtype.bytes() * capacity;
        let ptr = device.malloc_host(bytes)?;

        unsafe {
            std::ptr::write_bytes(ptr.cast::<u8>(), 0, bytes);
        }

        Ok(Self { ptr, dtype, size: capacity, capacity, device: device.clone() })
    }

    /// New pinned buffer holding a copy of the given host values
    pub fn from_host(device: &Arc<Device<G>>, value: &TValue) -> Result<Self, G::Error> {
        let buf = Self::zeroed(device, value.dtype(), value.size())?;

        unsafe {
            std::ptr::copy_nonoverlapping(value.ptr().cast::<u8>(), buf.ptr.cast::<u8>(), buf.bytes());
        }

        Ok(buf)
    }

    pub fn dtype(&self) -> DType {
        self.dtype
    }

    pub fn size(&self) -> usize {
        self.size
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Size of the buffer in raw bytes
    pub fn bytes(&self) -> usize {
        self.dtype.bytes() * self.size
    }

    pub fn device(&self) -> Arc<Device<G>> {
        self.device.clone()
    }

    pub fn ptr(&self) -> *const c_void {
        self.ptr
    }

    /// Set the logical size of the buffer, which must not exceed its capacity
    ///
    /// Memory is always initialised, so any newly exposed
    /// elements retain whatever values they previously held
    pub fn set_size(&mut self, size: usize) -> Result<(), G::Error> {
        if size > self.capacity {
            return Err(format!("Size {size} exceeds capacity {}!", self.capacity).into());
        }

        self.size = size;
        Ok(())
    }

    pub fn as_slice<T: PinnedElement>(&self) -> Option<&[T]> {
        (T::DTYPE == self.dtype).then(|| unsafe { std::slice::from_raw_parts(self.ptr.cast(), self.size) })
    }

    pub fn as_mut_slice<T: PinnedElement>(&mut self) -> Option<&mut [T]> {
        (T::DTYPE == self.dtype).then(|| unsafe { std::slice::from_raw_parts_mut(self.ptr.cast(), self.size) })
    }

    /// Copy the contents out into a regular host value
    pub fn to_host(&self) -> TValue {
        let mut value = TValue::zeros(self.dtype, self.size);

        unsafe {
            std::ptr::copy_nonoverlapping(self.ptr.cast::<u8>(), value.mut_ptr().cast::<u8>(), self.bytes());
        }

        value
    }
}

/// Single value on the device that is regularly updated from the host
///
/// Each write goes through pinned memory that no queued copy is still
/// reading from, so writes never have to wait for previous ones
pub struct DeviceScalar<G: Gpu, T> {
    buffer: Arc<Buffer<G>>,
    staging: Vec<Arc<PinnedBuffer<G>>>,
    phantom: PhantomData<T>,
}

impl<G: Gpu, T: PinnedElement> DeviceScalar<G, T> {
    pub fn zeroed(device: &Arc<Device<G>>) -> Result<Self, G::Error> {
        Ok(Self { buffer: Buffer::zeroed(device, T::DTYPE, 1)?, staging: Vec::new(), phantom: PhantomData })
    }

    pub fn buffer(&self) -> &Arc<Buffer<G>> {
        &self.buffer
    }

    /// Queue setting the value on the given stream
    pub fn write_async(
        &mut self,
        stream: &Arc<Stream<G>>,
        value: T,
    ) -> Result<SyncOnValue<G, Arc<PinnedBuffer<G>>>, G::Error> {
        // copies share ownership of their source until synced, so
        // anything that is uniquely owned is free to be reused
        let idx = match self.staging.iter_mut().position(|buf| Arc::get_mut(buf).is_some()) {
            Some(idx) => idx,
            None => {
                self.staging.push(Arc::new(PinnedBuffer::zeroed(&self.buffer.device, T::DTYPE, 1)?));
                self.staging.len() - 1
            }
        };

        let staging = &mut self.staging[idx];
        Arc::get_mut(staging).unwrap().as_mut_slice().unwrap()[0] = value;

        self.buffer.copy_from_pinned_async(stream, staging.clone())
    }
}

pub struct BufferGuard<G: Gpu>(Arc<Buffer<G>>);

impl<G: Gpu> Deref for BufferGuard<G> {
    type Target = Arc<Buffer<G>>;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl<G: Gpu> Drop for BufferGuard<G> {
    fn drop(&mut self) {
        let mut owner = self.0.owner.lock().unwrap();

        if let Some((_, count)) = owner.as_mut() {
            *count -= 1;

            if *count == 0 {
                *owner = None;
            }
        }
    }
}

impl<G: Gpu> BufferGuard<G> {
    pub fn ptr(&self) -> G::DevicePtr {
        self.0.ptr
    }
}

#[cfg(test)]
mod mock_tests {
    use crate::runtime::mock::MockGpu;

    use super::*;

    #[test]
    fn scalar_staging_is_not_reused_in_flight() -> Result<(), String> {
        let device = Device::<MockGpu>::new(0)?;
        let stream = device.new_stream()?;
        let mut scalar = DeviceScalar::<_, f32>::zeroed(&device)?;

        let a = scalar.write_async(&stream, 1.0)?;
        let b = scalar.write_async(&stream, 2.0)?;
        assert_eq!(scalar.staging.len(), 2);
        assert_eq!(a.value()?.to_host(), TValue::F32(vec![1.0]));

        // the first is free again, but the second is not
        let c = scalar.write_async(&stream, 3.0)?;
        assert_eq!(scalar.staging.len(), 2);
        assert_eq!(b.value()?.to_host(), TValue::F32(vec![2.0]));
        c.value()?;

        assert_eq!(scalar.buffer().to_host()?, TValue::F32(vec![3.0]));

        Ok(())
    }

    #[test]
    fn absorbed_guards_stay_owned_until_synced() -> Result<(), String> {
        let device = Device::<MockGpu>::new(0)?;
        let stream = device.new_stream()?;
        let other = device.new_stream()?;

        let pinned = Arc::new(PinnedBuffer::from_host(&device, &TValue::F32(vec![1.0]))?);
        let buf = Buffer::zeroed(&device, DType::F32, 1)?;

        let mut sync = SyncOnDrop::new(stream.clone());
        sync.absorb(buf.copy_from_pinned_async(&stream, pinned.clone())?)?;
        sync.checkpoint()?;

        assert_eq!(Arc::strong_count(&pinned), 2);
        assert!(buf.acquire(other.clone()).is_err());

        // a later step on the same stream is independent of the first
        let mut later = buf.to_pinned_async(&stream, PinnedBuffer::zeroed(&device, DType::F32, 1)?)?;
        later.checkpoint()?;

        sync.sync()?;
        assert_eq!(Arc::strong_count(&pinned), 1);
        assert!(buf.acquire(other.clone()).is_err());

        assert_eq!(later.value()?.to_host(), TValue::F32(vec![1.0]));
        assert!(buf.acquire(other.clone()).is_ok());

        let copy = buf.copy_from_pinned_async(&other, pinned.clone())?;
        assert!(SyncOnDrop::new(stream).absorb(copy).is_err());

        Ok(())
    }

    #[test]
    fn attaching_clears_checkpoint() -> Result<(), String> {
        let device = Device::<MockGpu>::new(0)?;
        let stream = device.new_stream()?;
        let buf = Buffer::zeroed(&device, DType::F32, 1)?;

        let mut sync = SyncOnDrop::new(stream.clone());
        sync.checkpoint()?;
        assert!(sync.checkpoint.is_some());

        sync.attach(buf.acquire(stream)?)?;
        assert!(sync.checkpoint.is_none());

        Ok(())
    }
}

#[cfg(any(feature = "cuda", feature = "rocm", feature = "metal"))]
#[cfg(test)]
mod tests {
    use crate::runtime::Device;

    use super::*;

    fn from_to_host<G: Gpu>() -> Result<(), G::Error> {
        let host_src = TValue::F32(vec![1.0, 2.0, 3.0, 4.0]);

        let device = Device::<G>::new(0)?;

        let buf = Buffer::from_host(&device, &host_src)?;
        let host_dst = buf.to_host()?;

        assert_eq!(host_src, host_dst);

        Ok(())
    }

    fn pinned_to_device_async<G: Gpu>() -> Result<(), G::Error> {
        let host_src = TValue::F32(vec![1.0, 2.0, 3.0, 4.0]);

        let device = Device::<G>::new(0)?;
        let stream = device.new_stream()?;

        let mut pinned = PinnedBuffer::from_host(&device, &host_src)?;
        assert_eq!(pinned.to_host(), host_src);

        let buf = Buffer::zeroed(&device, DType::F32, 4)?;
        buf.copy_from_pinned_async(&stream, &pinned)?.value()?;
        assert_eq!(buf.to_host()?, host_src);

        pinned.set_size(2)?;
        assert_eq!(pinned.as_slice::<f32>(), Some(&[1.0, 2.0][..]));
        assert!(pinned.as_slice::<i32>().is_none());
        assert!(pinned.set_size(5).is_err());

        let small = Buffer::from_pinned(&device, &pinned)?;
        assert_eq!(small.to_host()?, TValue::F32(vec![1.0, 2.0]));
        assert!(buf.copy_from_pinned_async(&stream, &pinned).is_err());

        Ok(())
    }

    #[cfg(feature = "cuda")]
    mod cuda {
        use crate::runtime::cuda::{Cuda, CudaError};

        #[test]
        fn from_to_host() -> Result<(), CudaError> {
            super::from_to_host::<Cuda>()
        }

        #[test]
        fn pinned_to_device_async() -> Result<(), CudaError> {
            super::pinned_to_device_async::<Cuda>()
        }
    }

    #[cfg(feature = "rocm")]
    mod rocm {
        use crate::runtime::rocm::{ROCm, ROCmError};

        #[test]
        fn from_to_host() -> Result<(), ROCmError> {
            super::from_to_host::<ROCm>()
        }

        #[test]
        fn pinned_to_device_async() -> Result<(), ROCmError> {
            super::pinned_to_device_async::<ROCm>()
        }
    }

    #[cfg(feature = "metal")]
    mod metal {
        use crate::runtime::metal::{Metal, MetalError};

        #[test]
        fn from_to_host() -> Result<(), MetalError> {
            super::from_to_host::<Metal>()
        }

        #[test]
        fn pinned_to_device_async() -> Result<(), MetalError> {
            super::pinned_to_device_async::<Metal>()
        }
    }
}
