//! Capturing work from a stream, to replay it with a single launch

use std::{rc::Rc, sync::Arc};

use crate::{
    buffer::{Buffer, KeptAlive, SyncOnDrop, SyncOnValue},
    runtime::{CapturedWork, Gpu, Stream},
};

/// Work captured from a stream, which can be queued on that
/// stream again without launching each kernel individually
///
/// This keeps all of the buffers and kernels used alive, but only
/// takes ownership of the buffers whilst the work is queued
pub struct Graph<G: Gpu, T> {
    work: Arc<CapturedWork<G>>,
    stream: Arc<Stream<G>>,
    buffers: Vec<Arc<Buffer<G>>>,
    kept: Rc<KeptAlive>,
    value: T,
}

impl<G: Gpu, T: Clone> Graph<G, T> {
    /// Capture all work that `f` queues on `stream`, **without running it**
    ///
    /// Only the work on the device is replayed, not anything `f` does on the host. As such
    /// this returns an error if `f` attempts to sync the stream or copy to or from the host.
    ///
    /// The guard returned by `f` must cover everything it queued.
    pub fn capture(
        stream: &Arc<Stream<G>>,
        f: impl FnOnce() -> Result<SyncOnValue<G, T>, G::Error>,
    ) -> Result<Self, G::Error> {
        stream.begin_capture()?;
        let guard = f();
        let captured = stream.end_capture();

        let guard = guard?;
        let (work, acquired) = captured?;

        if guard.stream() != *stream {
            return Err("Captured work is guarded by a different stream!".to_string().into());
        }

        if guard.guards().len() != acquired {
            return Err("Captured work uses buffers that are not guarded!".to_string().into());
        }

        let (sync, value) = guard.into_parts();
        let (buffers, kept) = sync.into_captured();

        Ok(Self { work: Arc::new(work), stream: stream.clone(), buffers, kept: Rc::new(kept), value })
    }

    /// Queue the captured work, returning the same as if it had been queued normally
    pub fn launch(&self) -> Result<SyncOnValue<G, T>, G::Error> {
        let guards =
            self.buffers.iter().map(|buf| buf.acquire(self.stream.clone())).collect::<Result<Vec<_>, G::Error>>()?;

        let mut sync = SyncOnDrop::new(self.stream.clone());
        for guard in guards {
            sync.attach(guard)?;
        }

        sync.keep_alive(self.work.clone());
        sync.keep_alive(self.kept.clone());

        unsafe { self.stream.launch_captured(&self.work)? };

        Ok(SyncOnValue::new(sync, self.value.clone()))
    }
}

#[cfg(test)]
mod tests {
    use bullet_compiler::tensor::{DType, TValue};

    use crate::{
        buffer::PinnedBuffer,
        runtime::{Device, mock::MockGpu},
    };

    use super::*;

    type Buf = Arc<Buffer<MockGpu>>;

    fn setup() -> Result<(Arc<Stream<MockGpu>>, Buf, Buf), String> {
        let device = Device::<MockGpu>::new(0)?;
        let src = Buffer::from_host(&device, &TValue::F32(vec![1.0, 2.0]))?;
        let dst = Buffer::zeroed(&device, DType::F32, 2)?;
        Ok((device.new_stream()?, src, dst))
    }

    #[test]
    fn replays_with_current_contents() -> Result<(), String> {
        let (stream, src, dst) = setup()?;

        let kept = Arc::new(());
        let copy = || Ok(SyncOnValue::new(dst.copy_from_async(&stream, &src)?, kept.clone()));
        let graph = Graph::capture(&stream, copy)?;

        // not actually run yet, and doesn't own the buffers
        assert_eq!(dst.to_host()?, TValue::F32(vec![0.0, 0.0]));
        assert!(src.owner().is_none() && dst.owner().is_none());

        for x in [3.0, 5.0] {
            src.copy_from_host(&TValue::F32(vec![x, x]))?;
            let guard = graph.launch()?;
            assert!(src.owner().is_some() && dst.owner().is_some());
            guard.value()?;
            assert!(src.owner().is_none() && dst.owner().is_none());
            assert_eq!(dst.to_host()?, TValue::F32(vec![x, x]));
        }

        // a launch outlives the graph it came from
        let guard = graph.launch()?;
        let work = Arc::downgrade(&graph.work);
        drop(graph);
        assert_eq!(work.strong_count(), 1);
        drop(guard);
        assert_eq!(work.strong_count(), 0);
        assert_eq!(Arc::strong_count(&kept), 1);

        Ok(())
    }

    #[test]
    fn respects_buffer_ownership() -> Result<(), String> {
        let (stream, src, dst) = setup()?;
        let other = src.device().new_stream()?;

        let graph = Graph::capture(&stream, || Ok(SyncOnValue::new(dst.copy_from_async(&stream, &src)?, ())))?;

        let guard = src.acquire(other)?;
        assert!(graph.launch().is_err());
        assert!(dst.owner().is_none());
        drop(guard);
        graph.launch()?.value()
    }

    /// Anything that can't be replayed is an error, and leaves the stream usable
    #[test]
    fn invalid_captures() -> Result<(), String> {
        let (stream, src, dst) = setup()?;
        let device = src.device();
        let host = Arc::new(PinnedBuffer::from_host(&device, &TValue::F32(vec![4.0, 4.0]))?);

        let copy = || dst.copy_from_async(&stream, &src);
        let guarded = |sync| Ok(SyncOnValue::new(sync, ()));

        let attempts: [&dyn Fn() -> Result<SyncOnValue<MockGpu, ()>, String>; 7] = [
            // host copies
            &|| src.copy_from_pinned_async(&stream, host.clone()).and_then(|x| guarded(x.into_parts().0)),
            &|| {
                let host = PinnedBuffer::zeroed(&device, DType::F32, 2)?;
                src.to_pinned_async(&stream, host).and_then(|x| guarded(x.into_parts().0))
            },
            // syncs and events
            &|| {
                stream.sync()?;
                guarded(copy()?)
            },
            &|| {
                let mut sync = copy()?;
                sync.checkpoint()?;
                guarded(sync)
            },
            // not covered by the guard
            &|| {
                drop(copy()?);
                guarded(SyncOnDrop::new(stream.clone()))
            },
            // fails after having queued some work
            &|| {
                let _sync = copy()?;
                Err("Failed!".to_string())
            },
            // nested
            &|| Graph::capture(&stream, || guarded(copy()?)).and_then(|graph| graph.launch()),
        ];

        for (i, attempt) in attempts.into_iter().enumerate() {
            assert!(Graph::capture(&stream, attempt).is_err(), "{i}");
            assert!(!stream.is_capturing());
            assert_eq!(dst.to_host()?, TValue::F32(vec![0.0, 0.0]), "{i}");
            assert!(src.owner().is_none() && dst.owner().is_none(), "{i}");
        }

        Graph::capture(&stream, || guarded(copy()?))?.launch()?.value()?;
        assert_eq!(dst.to_host()?, TValue::F32(vec![1.0, 2.0]));

        Ok(())
    }
}
