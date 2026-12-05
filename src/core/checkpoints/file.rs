use crate::error::{GaneshError, GaneshResult};
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use std::{
    fs::{self, File, OpenOptions},
    io::{BufRead, BufReader, BufWriter, ErrorKind, Read, Write},
    path::{Path, PathBuf},
};

const FILE_HEADER: &[u8] = b"ganesh-checkpoint\0\x01";

/// A serializable algorithm checkpoint with a versioned schema and configuration checks.
pub trait DiskCheckpoint<C>: Serialize + DeserializeOwned {
    /// A stable identifier for the checkpoint's algorithm and data format.
    const SCHEMA: &'static str;
    /// Version of this checkpoint's schema and configuration representation.
    const VERSION: u32;

    /// The settings that must agree before a checkpoint can be loaded.
    /// Use a deterministic representation and bump the schema version when that representation changes.
    fn configuration(config: &C) -> impl Serialize;

    /// Validate checkpoint state against the run configuration.
    ///
    /// # Errors
    /// Returns an error for an incompatible parameter layout or saved state.
    fn validate_for_file(&self, config: &C) -> GaneshResult<()>;
}

#[derive(Serialize, Deserialize)]
struct Metadata<S, I, C> {
    schema: S,
    version: u32,
    run_identity: I,
    configuration: C,
}

/// A versioned CBOR checkpoint that can be replaced atomically at a step boundary.
///
/// You supply a run identity that represents the objective, its data, the original
/// initialization, and the choice and settings of any coordinate transform.
/// Keep the identity stable for the same run and change it when any of those inputs
/// change. The file also records the algorithm's own configuration. Resume with
/// [`CheckpointableAlgorithm::process_from_checkpoint`](crate::traits::CheckpointableAlgorithm::process_from_checkpoint)
/// and supply the objective, initialization and callbacks for the new process.
#[derive(Clone, Debug)]
pub struct CheckpointFile {
    path: PathBuf,
    run_identity: String,
}

impl CheckpointFile {
    /// Open a checkpoint location using a caller-defined run identity.
    pub fn new(path: impl Into<PathBuf>, run_identity: impl Into<String>) -> Self {
        Self {
            path: path.into(),
            run_identity: run_identity.into(),
        }
    }

    /// Write a checkpoint and replace any previous file at this location.
    ///
    /// Supply the configuration used to create the checkpoint. The new file is synced
    /// before it replaces the previous file. On Unix, the parent directory is also synced
    /// after replacement.
    ///
    /// # Errors
    /// Returns an error if the state is invalid, encoding fails, or a filesystem operation fails.
    pub fn save<D, C>(&self, checkpoint: &D, config: &C) -> GaneshResult<()>
    where
        D: DiskCheckpoint<C>,
    {
        checkpoint.validate_for_file(config)?;
        let metadata = Metadata {
            schema: D::SCHEMA,
            version: D::VERSION,
            run_identity: self.run_identity.as_str(),
            configuration: configuration_bytes::<D, C>(config)?,
        };
        let parent = self
            .path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty());
        let parent = parent.unwrap_or_else(|| Path::new("."));
        let (temporary, file) = temporary_file(parent)?;
        let result = (|| {
            let mut writer = BufWriter::new(file);
            writer
                .write_all(FILE_HEADER)
                .map_err(GaneshError::CheckpointIo)?;
            encode(&metadata, &mut writer)?;
            encode(checkpoint, &mut writer)?;
            writer.flush().map_err(GaneshError::CheckpointIo)?;
            writer
                .get_ref()
                .sync_all()
                .map_err(GaneshError::CheckpointIo)?;
            drop(writer);
            fs::rename(&temporary, &self.path).map_err(GaneshError::CheckpointIo)?;
            #[cfg(unix)]
            File::open(parent)
                .and_then(|directory| directory.sync_all())
                .map_err(GaneshError::CheckpointIo)?;
            Ok(())
        })();
        if result.is_err() {
            let _ = fs::remove_file(temporary);
        }
        result
    }

    /// Load a checkpoint after checking its schema, run identity, and configuration.
    ///
    /// # Errors
    /// Returns an error for an incompatible, unreadable, or malformed checkpoint file.
    pub fn load<D, C>(&self, config: &C) -> GaneshResult<D>
    where
        D: DiskCheckpoint<C>,
    {
        let mut reader = BufReader::new(File::open(&self.path).map_err(GaneshError::CheckpointIo)?);
        let mut header = [0; FILE_HEADER.len()];
        reader
            .read_exact(&mut header)
            .map_err(GaneshError::CheckpointIo)?;
        if header != FILE_HEADER {
            return Err(GaneshError::ConfigError(
                "unsupported checkpoint file format".into(),
            ));
        }
        let metadata: Metadata<String, String, Vec<u8>> = decode(&mut reader)?;
        if metadata.schema != D::SCHEMA || metadata.version != D::VERSION {
            return Err(GaneshError::ConfigError(format!(
                "checkpoint schema {} v{} does not match {} v{}",
                metadata.schema,
                metadata.version,
                D::SCHEMA,
                D::VERSION,
            )));
        }
        if metadata.run_identity != self.run_identity {
            return Err(GaneshError::ConfigError(
                "checkpoint run identity does not match".into(),
            ));
        }
        if metadata.configuration != configuration_bytes::<D, C>(config)? {
            return Err(GaneshError::ConfigError(
                "checkpoint configuration does not match".into(),
            ));
        }
        let checkpoint: D = decode(&mut reader)?;
        if !reader
            .fill_buf()
            .map_err(GaneshError::CheckpointIo)?
            .is_empty()
        {
            return Err(GaneshError::ConfigError(
                "unexpected data after checkpoint".into(),
            ));
        }
        checkpoint.validate_for_file(config)?;
        Ok(checkpoint)
    }
}

fn configuration_bytes<D: DiskCheckpoint<C>, C>(config: &C) -> GaneshResult<Vec<u8>> {
    let mut bytes = Vec::new();
    encode(&D::configuration(config), &mut bytes)?;
    Ok(bytes)
}

fn encode(value: &impl Serialize, writer: impl Write) -> GaneshResult<()> {
    ciborium::into_writer(value, writer).map_err(|error| match error {
        ciborium::ser::Error::Io(source) => GaneshError::CheckpointIo(source),
        error => GaneshError::ConfigError(format!("cannot encode checkpoint: {error}")),
    })
}

fn decode<T: DeserializeOwned>(reader: impl Read) -> GaneshResult<T> {
    ciborium::from_reader(reader).map_err(|error| match error {
        ciborium::de::Error::Io(source) => GaneshError::CheckpointIo(source),
        error => GaneshError::ConfigError(format!("cannot decode checkpoint: {error}")),
    })
}

fn temporary_file(parent: &Path) -> GaneshResult<(PathBuf, File)> {
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    loop {
        let suffix = fastrand::u64(..);
        let path = parent.join(format!(".ganesh-checkpoint-{suffix:016x}.tmp"));
        match options.open(&path) {
            Ok(file) => return Ok((path, file)),
            Err(error) if error.kind() == ErrorKind::AlreadyExists => continue,
            Err(error) => return Err(GaneshError::CheckpointIo(error)),
        }
    }
}
