//! Framebuffers from dmabufs, imported into the KMS device by PRIME without GBM.

use std::os::fd::AsFd;

use tracing::warn;

use drm::{
    buffer::{Buffer as DrmBuffer, Handle as BufferHandle, PlanarBuffer},
    control::{framebuffer, Device, FbCmd2Flags},
    node::DrmNode,
};
use drm_fourcc::{DrmFourcc, DrmModifier};

use super::{ExportBuffer, ExportFramebuffer};
use crate::backend::{
    allocator::{
        dmabuf::{AsDmabuf, Dmabuf},
        format::get_opaque,
        Buffer,
    },
    drm::{DrmDeviceFd, Framebuffer},
};

/// A framebuffer of a dmabuf.
#[derive(Debug)]
pub struct DmabufFramebuffer {
    fb: framebuffer::Handle,
    format: drm_fourcc::DrmFormat,
    drm: DrmDeviceFd,
}

impl Drop for DmabufFramebuffer {
    fn drop(&mut self) {
        if let Err(err) = self.drm.destroy_framebuffer(self.fb) {
            warn!(fb = ?self.fb, ?err, "failed to destroy framebuffer");
        }
    }
}

impl AsRef<framebuffer::Handle> for DmabufFramebuffer {
    fn as_ref(&self) -> &framebuffer::Handle {
        &self.fb
    }
}

impl Framebuffer for DmabufFramebuffer {
    fn format(&self) -> drm_fourcc::DrmFormat {
        self.format
    }
}

struct Planes<'a> {
    dmabuf: &'a Dmabuf,
    code: DrmFourcc,
    handles: [Option<BufferHandle>; 4],
}

impl DrmBuffer for Planes<'_> {
    fn size(&self) -> (u32, u32) {
        let size = self.dmabuf.size();
        (size.w as u32, size.h as u32)
    }

    fn format(&self) -> DrmFourcc {
        self.code
    }

    fn pitch(&self) -> u32 {
        self.dmabuf.strides().next().unwrap_or(0)
    }

    fn handle(&self) -> BufferHandle {
        self.handles[0].unwrap()
    }
}

impl PlanarBuffer for Planes<'_> {
    fn size(&self) -> (u32, u32) {
        DrmBuffer::size(self)
    }

    fn format(&self) -> DrmFourcc {
        self.code
    }

    fn modifier(&self) -> Option<DrmModifier> {
        Some(self.dmabuf.format().modifier)
    }

    fn pitches(&self) -> [u32; 4] {
        let mut pitches = [0; 4];
        for (pitch, stride) in pitches.iter_mut().zip(self.dmabuf.strides()) {
            *pitch = stride;
        }
        pitches
    }

    fn handles(&self) -> [Option<BufferHandle>; 4] {
        self.handles
    }

    fn offsets(&self) -> [u32; 4] {
        let mut offsets = [0; 4];
        for (offset, plane) in offsets.iter_mut().zip(self.dmabuf.offsets()) {
            *offset = plane;
        }
        offsets
    }
}

/// Adds a framebuffer for `dmabuf` on `drm`. The GEM handles are closed again right away: the
/// framebuffer holds its own references to the buffer objects.
pub fn framebuffer_from_dmabuf(
    drm: &DrmDeviceFd,
    dmabuf: &Dmabuf,
    use_opaque: bool,
) -> std::io::Result<DmabufFramebuffer> {
    let mut handles = [None; 4];
    for (handle, fd) in handles.iter_mut().zip(dmabuf.handles()) {
        *handle = Some(drm.prime_fd_to_buffer(fd.as_fd())?);
    }
    let format = dmabuf.format();
    let code = if use_opaque {
        get_opaque(format.code).unwrap_or(format.code)
    } else {
        format.code
    };
    let planes = Planes { dmabuf, code, handles };
    let flags = if format.modifier == DrmModifier::Invalid {
        FbCmd2Flags::empty()
    } else {
        FbCmd2Flags::MODIFIERS
    };
    let result = drm.add_planar_framebuffer(&planes, flags);
    let mut closed = [None; 4];
    for handle in handles.into_iter().flatten() {
        if !closed.contains(&Some(handle)) {
            let _ = drm.close_buffer(handle);
            closed.iter_mut().find(|slot| slot.is_none()).map(|slot| *slot = Some(handle));
        }
    }
    Ok(DmabufFramebuffer {
        fb: result?,
        format: drm_fourcc::DrmFormat {
            code,
            modifier: format.modifier,
        },
        drm: drm.clone(),
    })
}

/// Exports framebuffers of dmabuf-backed buffers.
///
/// Client buffers are considered for direct scanout only when they come from `import_node`.
#[derive(Debug, Clone)]
pub struct DmabufFramebufferExporter {
    import_node: Option<DrmNode>,
}

impl DmabufFramebufferExporter {
    /// Initializes a new framebuffer exporter.
    pub fn new(import_node: Option<DrmNode>) -> Self {
        Self { import_node }
    }
}

impl<B: Buffer + AsDmabuf> ExportFramebuffer<B> for DmabufFramebufferExporter
where
    <B as AsDmabuf>::Error: std::error::Error + Send + Sync + 'static,
{
    type Framebuffer = DmabufFramebuffer;
    type Error = std::io::Error;

    fn add_framebuffer(
        &self,
        drm: &DrmDeviceFd,
        buffer: ExportBuffer<'_, B>,
        use_opaque: bool,
    ) -> Result<Option<Self::Framebuffer>, Self::Error> {
        let dmabuf = match buffer {
            #[cfg(feature = "wayland_frontend")]
            ExportBuffer::Wayland(buffer) => match crate::wayland::dmabuf::get_dmabuf(buffer) {
                Ok(dmabuf) => dmabuf.clone(),
                Err(_) => return Ok(None),
            },
            ExportBuffer::Allocator(buffer) => buffer.export().map_err(std::io::Error::other)?,
        };
        framebuffer_from_dmabuf(drm, &dmabuf, use_opaque).map(Some)
    }

    fn can_add_framebuffer(&self, buffer: &ExportBuffer<'_, B>) -> bool {
        match buffer {
            #[cfg(feature = "wayland_frontend")]
            ExportBuffer::Wayland(buffer) => crate::wayland::dmabuf::get_dmabuf(buffer)
                .ok()
                .is_some_and(|dmabuf| self.import_node.is_some() && dmabuf.node() == self.import_node),
            ExportBuffer::Allocator(_) => true,
        }
    }
}
