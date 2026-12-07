//! Minimal compatibility with the ZIP API compiled by tch/torch-sys 0.24.
//! No archive is read, decompressed, extracted or written. This is deliberately
//! not a general replacement for the upstream zip crate.
#![forbid(unsafe_code)]

use std::io::{self, Read, Seek, Write};
use std::marker::PhantomData;
use std::path::PathBuf;

pub mod result {
    use std::fmt;

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct ZipError;

    impl fmt::Display for ZipError {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("ZIP/NPZ archives are disabled in kronos-next; use safetensors")
        }
    }
    impl std::error::Error for ZipError {}
    pub type ZipResult<T> = Result<T, ZipError>;
}

use result::{ZipError, ZipResult};

fn unsupported() -> io::Error {
    io::Error::new(io::ErrorKind::Unsupported, ZipError)
}

#[derive(Clone, Copy)]
pub enum CompressionMethod {
    Stored,
}

pub mod write {
    use super::CompressionMethod;

    #[derive(Clone, Copy, Default)]
    pub struct FileOptions {
        _private: (),
    }
    impl FileOptions {
        pub fn compression_method(self, _: CompressionMethod) -> Self {
            self
        }
    }
}

/// Cannot be constructed: rejection happens before the input is read or sought.
pub struct ZipArchive<R> {
    _reader: PhantomData<R>,
}
impl<R: Read + Seek> ZipArchive<R> {
    pub fn new(_: R) -> ZipResult<Self> {
        Err(ZipError)
    }
    pub fn len(&self) -> usize {
        0
    }
    pub fn is_empty(&self) -> bool {
        true
    }
    pub fn by_index(&mut self, _: usize) -> ZipResult<ZipFile<'_>> {
        Err(ZipError)
    }
}

/// Unconstructible entry type needed to compile the upstream extraction loop.
pub struct ZipFile<'a> {
    _archive: PhantomData<&'a ()>,
}
impl ZipFile<'_> {
    pub fn name(&self) -> &str {
        ""
    }
    pub fn mangled_name(&self) -> PathBuf {
        PathBuf::new()
    }
    pub fn size(&self) -> u64 {
        0
    }
}
impl Read for ZipFile<'_> {
    fn read(&mut self, _: &mut [u8]) -> io::Result<usize> {
        Err(unsupported())
    }
}

/// The upstream constructor is infallible; every subsequent operation fails.
/// The writer is dropped without writing any bytes, including on destruction.
pub struct ZipWriter<W> {
    _writer: PhantomData<W>,
}
impl<W: Write + Seek> ZipWriter<W> {
    pub fn new(_: W) -> Self {
        Self {
            _writer: PhantomData,
        }
    }
    pub fn start_file<S: Into<String>>(&mut self, _: S, _: write::FileOptions) -> ZipResult<()> {
        Err(ZipError)
    }
    pub fn finish(self) -> ZipResult<W> {
        Err(ZipError)
    }
}
impl<W: Write + Seek> Write for ZipWriter<W> {
    fn write(&mut self, _: &[u8]) -> io::Result<usize> {
        Err(unsupported())
    }
    fn flush(&mut self) -> io::Result<()> {
        Err(unsupported())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Cursor, SeekFrom};

    struct Untouched;
    impl Read for Untouched {
        fn read(&mut self, _: &mut [u8]) -> io::Result<usize> {
            panic!("archive input must never be read")
        }
    }
    impl Seek for Untouched {
        fn seek(&mut self, _: SeekFrom) -> io::Result<u64> {
            panic!("archive input/output must never be sought")
        }
    }
    impl Write for Untouched {
        fn write(&mut self, _: &[u8]) -> io::Result<usize> {
            panic!("archive output must never be written")
        }
        fn flush(&mut self) -> io::Result<()> {
            panic!("archive output must never be flushed")
        }
    }

    #[test]
    fn rejects_archives_without_touching_input() {
        assert!(ZipArchive::new(Untouched).is_err());
        // A valid empty ZIP must fail too, not just malformed archive bytes.
        let empty_zip = [
            80, 75, 5, 6, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        ];
        assert!(ZipArchive::new(Cursor::new(empty_zip)).is_err());
    }

    #[test]
    fn rejects_every_writer_operation_without_touching_output() {
        let mut writer = ZipWriter::new(Untouched);
        assert!(writer
            .start_file("tensor.npy", write::FileOptions::default())
            .is_err());
        assert_eq!(
            writer.write(b"data").unwrap_err().kind(),
            io::ErrorKind::Unsupported
        );
        assert_eq!(
            writer.flush().unwrap_err().kind(),
            io::ErrorKind::Unsupported
        );
        assert!(writer.finish().is_err());
    }
}
