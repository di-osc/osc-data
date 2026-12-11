use std::fmt;
use std::fs;
use std::future::Future;
use std::path::{Path, PathBuf};

use anyhow::Context;
use thiserror::Error;

use crate::audio_db::{AudioDb, AudioDbError, AudioDbMode};

const README_FILE: &str = "README.md";
const TRAIN_DB_FILE: &str = "train.db";
const VAL_DB_FILE: &str = "val.db";
const TEST_DB_FILE: &str = "test.db";
const DEFAULT_MODELSCOPE_REVISION: &str = "master";

type OptionalDatabase = Option<(PathBuf, AudioDb)>;

/// 带名称、版本和可选 train/val/test 库的数据集。
pub struct AudioDataset {
    name: String,
    version: String,
    license: String,
    snapshot_path: Option<PathBuf>,
    train_database_path: Option<PathBuf>,
    val_database_path: Option<PathBuf>,
    test_database_path: Option<PathBuf>,
    train: Option<AudioDb>,
    val: Option<AudioDb>,
    test: Option<AudioDb>,
}

/// 从 ModelScope 下载或打开本地 split 库时的错误。
#[derive(Debug, Error)]
pub enum AudioDatasetError {
    #[error("ModelScope repository id must not be empty")]
    EmptyRepositoryId,
    #[error("ModelScope revision must not be empty")]
    EmptyRevision,
    #[error("failed to download ModelScope dataset {repo_id:?} at revision {revision:?}: {source}")]
    ModelScopeDownload {
        repo_id: String,
        revision: String,
        #[source]
        source: anyhow::Error,
    },
    #[error("failed to read dataset license from {path:?}: {source}")]
    ReadLicense {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("invalid dataset license metadata in {path:?}: {reason}")]
    InvalidLicense { path: PathBuf, reason: String },
    #[error("failed to open {split} database at {path:?}: {source}")]
    Database {
        split: &'static str,
        path: PathBuf,
        #[source]
        source: AudioDbError,
    },
}

impl AudioDataset {
    /// Wrap optional existing databases as an unnamed local dataset.
    ///
    /// This low-level constructor does not infer repository identity. Datasets
    /// loaded with [`Self::from_modelscope`] receive their name, version, and
    /// license from the repository and revision.
    pub fn new(train: OptionalDatabase, val: OptionalDatabase, test: OptionalDatabase) -> Self {
        let (train_database_path, train) = split_database_parts(train);
        let (val_database_path, val) = split_database_parts(val);
        let (test_database_path, test) = split_database_parts(test);
        Self {
            name: String::new(),
            version: String::new(),
            license: String::new(),
            snapshot_path: None,
            train_database_path,
            val_database_path,
            test_database_path,
            train,
            val,
            test,
        }
    }

    /// Download the complete ModelScope dataset repository with modelhub, then
    /// open any `train.db`, `val.db`, and `test.db` files that exist.
    ///
    /// Missing split databases are represented as [`None`]. Existing split
    /// databases are opened read-only. `cache_dir` is the modelhub cache root
    /// and defaults to `MODELHUB_CACHE` or `~/.cache/modelhub`. `revision`
    /// defaults to `master`. The snapshot lives at
    /// `{cache}/datasets/{repo--id}/modelscope/snapshots/{revision}`.
    pub fn from_modelscope(
        repo_id: &str,
        revision: Option<&str>,
        cache_dir: Option<&Path>,
    ) -> Result<Self, AudioDatasetError> {
        Self::from_modelscope_with_downloader(&ModelHubDownloader, repo_id, revision, cache_dir)
    }

    /// 仓库 ID，例如 `org/name`。
    pub fn name(&self) -> &str {
        &self.name
    }

    /// 使用的 revision，默认 `master`。
    pub fn version(&self) -> &str {
        &self.version
    }

    /// README front matter 里的 license；没有则为空串。
    pub fn license(&self) -> &str {
        &self.license
    }

    /// 下载后的快照根目录。
    pub fn snapshot_path(&self) -> Option<&Path> {
        self.snapshot_path.as_deref()
    }

    /// `train.db` 路径。
    pub fn train_database_path(&self) -> Option<&Path> {
        self.train_database_path.as_deref()
    }

    /// `val.db` 路径。
    pub fn val_database_path(&self) -> Option<&Path> {
        self.val_database_path.as_deref()
    }

    /// `test.db` 路径。
    pub fn test_database_path(&self) -> Option<&Path> {
        self.test_database_path.as_deref()
    }

    /// 只读打开的训练集。
    pub fn train(&self) -> Option<&AudioDb> {
        self.train.as_ref()
    }

    /// 只读打开的验证集。
    pub fn val(&self) -> Option<&AudioDb> {
        self.val.as_ref()
    }

    /// 只读打开的测试集。
    pub fn test(&self) -> Option<&AudioDb> {
        self.test.as_ref()
    }

    /// 拆出三个 split 数据库，丢掉路径元数据。
    pub fn into_databases(self) -> (Option<AudioDb>, Option<AudioDb>, Option<AudioDb>) {
        (self.train, self.val, self.test)
    }

    /// 用可注入的 downloader 下载快照并打开存在的 split 库。
    fn from_modelscope_with_downloader<D: ModelScopeDownloader>(
        downloader: &D,
        repo_id: &str,
        revision: Option<&str>,
        cache_dir: Option<&Path>,
    ) -> Result<Self, AudioDatasetError> {
        if repo_id.trim().is_empty() {
            return Err(AudioDatasetError::EmptyRepositoryId);
        }
        let revision = revision.unwrap_or(DEFAULT_MODELSCOPE_REVISION);
        if revision.trim().is_empty() {
            return Err(AudioDatasetError::EmptyRevision);
        }
        let cache_dir = cache_dir.map(Path::to_path_buf).unwrap_or_else(|| {
            // modelhub 0.2 的缓存根目录没有单独的公开函数，构造选项时会填入默认值。
            modelhub::DownloadOptions::new("").cache_root
        });

        let snapshot_path = downloader
            .download_dataset(repo_id, revision, &cache_dir)
            .map_err(|source| AudioDatasetError::ModelScopeDownload {
                repo_id: repo_id.to_owned(),
                revision: revision.to_owned(),
                source,
            })?;

        let license = read_optional_modelscope_license(&snapshot_path.join(README_FILE))?;
        let (train_database_path, train) =
            open_optional_database("train", &snapshot_path.join(TRAIN_DB_FILE))?;
        let (val_database_path, val) =
            open_optional_database("val", &snapshot_path.join(VAL_DB_FILE))?;
        let (test_database_path, test) =
            open_optional_database("test", &snapshot_path.join(TEST_DB_FILE))?;

        Ok(Self {
            name: repo_id.to_owned(),
            version: revision.to_owned(),
            license,
            snapshot_path: Some(snapshot_path),
            train_database_path,
            val_database_path,
            test_database_path,
            train,
            val,
            test,
        })
    }
}

impl fmt::Debug for AudioDataset {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("AudioDataset")
            .field("name", &self.name)
            .field("version", &self.version)
            .field("license", &self.license)
            .field("snapshot_path", &self.snapshot_path)
            .field("train_database_path", &self.train_database_path)
            .field("val_database_path", &self.val_database_path)
            .field("test_database_path", &self.test_database_path)
            .finish_non_exhaustive()
    }
}

/// 拆开可选的 `(path, db)`。
fn split_database_parts(database: OptionalDatabase) -> (Option<PathBuf>, Option<AudioDb>) {
    match database {
        Some((path, db)) => (Some(path), Some(db)),
        None => (None, None),
    }
}

/// 文件存在则只读打开，不存在则返回 `None`。
fn open_optional_database(
    split: &'static str,
    database_path: &Path,
) -> Result<(Option<PathBuf>, Option<AudioDb>), AudioDatasetError> {
    if !database_path.exists() {
        return Ok((None, None));
    }
    let db = AudioDb::open(database_path, AudioDbMode::ReadOnly).map_err(|source| {
        AudioDatasetError::Database {
            split,
            path: database_path.to_path_buf(),
            source,
        }
    })?;
    Ok((Some(database_path.to_path_buf()), Some(db)))
}

/// 从 README.md YAML front matter 读取 license；文件不存在则空串。
fn read_optional_modelscope_license(readme_path: &Path) -> Result<String, AudioDatasetError> {
    if !readme_path.exists() {
        return Ok(String::new());
    }
    let readme =
        fs::read_to_string(readme_path).map_err(|source| AudioDatasetError::ReadLicense {
            path: readme_path.to_path_buf(),
            source,
        })?;
    parse_modelscope_license(&readme).map_err(|reason| AudioDatasetError::InvalidLicense {
        path: readme_path.to_path_buf(),
        reason,
    })
}

/// 解析 README 开头 `---` 包裹的 YAML 中的 `license` 字段。
fn parse_modelscope_license(readme: &str) -> Result<String, String> {
    let readme = readme.strip_prefix('\u{feff}').unwrap_or(readme);
    let mut lines = readme.lines();
    if lines.next().map(str::trim) != Some("---") {
        return Ok(String::new());
    }

    let mut license = None;
    let mut closed = false;
    for line in lines {
        if line.trim() == "---" {
            closed = true;
            break;
        }
        if line.starts_with(char::is_whitespace) {
            continue;
        }
        let Some((key, value)) = line.split_once(':') else {
            continue;
        };
        if key.trim() != "license" {
            continue;
        }
        if license.is_some() {
            return Err("front matter contains more than one license field".to_owned());
        }
        license = Some(parse_license_scalar(value.trim())?);
    }

    if !closed {
        return Err("README.md front matter is missing its closing delimiter".to_owned());
    }
    Ok(license.unwrap_or_default())
}

/// 解析 YAML 标量 license：支持裸字符串、单/双引号；拒绝列表和对象。
fn parse_license_scalar(value: &str) -> Result<String, String> {
    if value.is_empty() || value == "null" || value == "~" {
        return Ok(String::new());
    }
    if value.starts_with('"') {
        return serde_json::from_str(value)
            .map_err(|error| format!("license must be a valid quoted string: {error}"));
    }
    if let Some(value) = value.strip_prefix('\'') {
        let Some(value) = value.strip_suffix('\'') else {
            return Err("license must be a valid quoted string".to_owned());
        };
        return Ok(value.replace("''", "'"));
    }
    if matches!(value.as_bytes().first(), Some(b'[' | b'{')) {
        return Err("license must be a string".to_owned());
    }
    Ok(value.to_owned())
}

/// 下载 ModelScope 数据集快照的抽象，便于测试注入。
trait ModelScopeDownloader {
    /// 下载 `repo_id` 在 `revision` 的完整快照，返回本地目录。
    fn download_dataset(
        &self,
        repo_id: &str,
        revision: &str,
        cache_dir: &Path,
    ) -> anyhow::Result<PathBuf>;
}

/// 默认 downloader：用 modelhub 下载完整数据集仓库。
struct ModelHubDownloader;

impl ModelScopeDownloader for ModelHubDownloader {
    fn download_dataset(
        &self,
        repo_id: &str,
        revision: &str,
        cache_dir: &Path,
    ) -> anyhow::Result<PathBuf> {
        block_on(download_modelscope_snapshot(repo_id, revision, cache_dir))
    }
}

impl AudioDb {
    /// 下载 ModelScope 数据集中的一个数据库文件，并以只读方式打开。
    ///
    /// `file_path` 是仓库内相对路径，例如 `train.db`。`revision` 缺省为
    /// `master`。`cache_dir` 是 modelhub 缓存根目录，缺省为 `MODELHUB_CACHE`
    /// 或 `~/.cache/modelhub`。缓存中的发布库保持只读。
    ///
    /// # Errors
    ///
    /// 身份为空、下载失败、仓库不是数据集，或文件不是受支持的 AudioDB 时返回错误。
    pub fn from_modelscope(
        repo_id: &str,
        file_path: &str,
        revision: Option<&str>,
        cache_dir: Option<&Path>,
    ) -> Result<Self, AudioDbError> {
        Ok(open_modelscope_database(repo_id, file_path, revision, cache_dir)?.1)
    }
}

/// 下载单个数据库文件并只读打开，同时返回落盘路径。
///
/// Python 绑定需要路径来填充 `AudioDB.path`。
///
/// # Errors
///
/// 身份为空、下载失败、仓库不是数据集，或文件不是受支持的 AudioDB 时返回错误。
pub(crate) fn open_modelscope_database(
    repo_id: &str,
    file_path: &str,
    revision: Option<&str>,
    cache_dir: Option<&Path>,
) -> Result<(PathBuf, AudioDb), AudioDbError> {
    let repo_id = repo_id.trim();
    let file_path = file_path.trim();
    let revision = revision.unwrap_or(DEFAULT_MODELSCOPE_REVISION).trim();
    if repo_id.is_empty() {
        return Err(AudioDbError::EmptyRepositoryId);
    }
    if file_path.is_empty() {
        return Err(AudioDbError::EmptyFilePath);
    }
    if revision.is_empty() {
        return Err(AudioDbError::EmptyRevision);
    }
    let path = block_on(download_modelscope_database_file(
        repo_id, file_path, revision, cache_dir,
    ))
    .map_err(|source| AudioDbError::ModelScopeDownload {
        repo_id: repo_id.to_owned(),
        file_path: file_path.to_owned(),
        revision: revision.to_owned(),
        source,
    })?;
    let database = AudioDb::open(&path, AudioDbMode::ReadOnly)?;
    Ok((path, database))
}

/// 若当前已在 tokio runtime 内，则到新线程里 `block_on`，避免嵌套 runtime。
fn block_on<F>(future: F) -> F::Output
where
    F: Future + Send,
    F::Output: Send,
{
    if tokio::runtime::Handle::try_current().is_ok() {
        return std::thread::scope(|scope| {
            scope
                .spawn(|| {
                    tokio::runtime::Runtime::new()
                        .expect("create tokio runtime")
                        .block_on(future)
                })
                .join()
                .expect("join download thread")
        });
    }
    tokio::runtime::Runtime::new()
        .expect("create tokio runtime")
        .block_on(future)
}

/// 用 modelhub 下载完整数据集，返回 ModelScope 快照目录。
///
/// 快照目录是 `{cache}/datasets/{repo--id}/modelscope/snapshots/{revision}`。
///
/// # Errors
///
/// 下载失败、仓库不是数据集，或没有 ModelScope 快照时返回错误。
async fn download_modelscope_snapshot(
    repo_id: &str,
    revision: &str,
    cache_dir: &Path,
) -> anyhow::Result<PathBuf> {
    let mut options = modelhub::DownloadOptions::new(repo_id);
    // 已知是 ModelScope 数据集，跳过对 Hugging Face 和模型仓库的探测。
    options.kind = Some(modelhub::RepoKind::Dataset);
    options.backend = Some(modelhub::Backend::ModelScope);
    options.revision = Some(revision.to_owned());
    options.cache_root = cache_dir.to_path_buf();
    options.progress = false;
    let downloaded = modelhub::download(&options)
        .await
        .with_context(|| format!("failed to download ModelScope dataset {repo_id}@{revision}"))?;
    if downloaded.kind != modelhub::RepoKind::Dataset {
        anyhow::bail!("ModelScope repository {repo_id:?} is not a dataset");
    }
    let root = downloaded.modelscope_root.with_context(|| {
        format!("ModelScope dataset {repo_id}@{revision} did not produce a snapshot")
    })?;
    Ok(root.join("snapshots").join(revision))
}

/// 用 modelhub 下载数据集中的单个文件，返回落盘路径。
///
/// `cache_dir` 为 `None` 时使用 modelhub 默认缓存根目录。
///
/// # Errors
///
/// 下载失败、仓库不是数据集，或 modelhub 没有返回文件路径时返回错误。
async fn download_modelscope_database_file(
    repo_id: &str,
    file_path: &str,
    revision: &str,
    cache_dir: Option<&Path>,
) -> anyhow::Result<PathBuf> {
    let mut options = modelhub::DownloadOptions::new(repo_id);
    // 已知是 ModelScope 数据集，只请求这一个文件。
    options.kind = Some(modelhub::RepoKind::Dataset);
    options.backend = Some(modelhub::Backend::ModelScope);
    options.revision = Some(revision.to_owned());
    options.file = Some(file_path.to_owned());
    options.progress = false;
    if let Some(cache_dir) = cache_dir {
        options.cache_root = cache_dir.to_path_buf();
    }
    let downloaded = modelhub::download(&options).await.with_context(|| {
        format!(
            "failed to download ModelScope dataset {repo_id:?} file {file_path:?} at revision {revision:?}"
        )
    })?;
    if downloaded.kind != modelhub::RepoKind::Dataset {
        anyhow::bail!("ModelScope repository {repo_id:?} is not a dataset");
    }
    downloaded.file.with_context(|| {
        format!(
            "modelhub did not return a local path for ModelScope dataset {repo_id:?} file {file_path:?}"
        )
    })
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use super::*;

    #[derive(Debug, Clone, PartialEq, Eq)]
    struct DownloadRequest {
        repo_id: String,
        revision: String,
        cache_dir: PathBuf,
    }

    struct FakeDownloader {
        snapshot_path: PathBuf,
        request: Mutex<Option<DownloadRequest>>,
    }

    impl ModelScopeDownloader for FakeDownloader {
        fn download_dataset(
            &self,
            repo_id: &str,
            revision: &str,
            cache_dir: &Path,
        ) -> anyhow::Result<PathBuf> {
            *self.request.lock().expect("request lock") = Some(DownloadRequest {
                repo_id: repo_id.to_owned(),
                revision: revision.to_owned(),
                cache_dir: cache_dir.to_path_buf(),
            });
            Ok(self.snapshot_path.clone())
        }
    }

    struct FailingDownloader;

    impl ModelScopeDownloader for FailingDownloader {
        fn download_dataset(
            &self,
            _repo_id: &str,
            _revision: &str,
            _cache_dir: &Path,
        ) -> anyhow::Result<PathBuf> {
            anyhow::bail!("repository download failed")
        }
    }

    fn temp_snapshot(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!("asr-data-{name}-{}", uuid::Uuid::new_v4()))
    }

    fn create_database(path: &Path) {
        drop(AudioDb::create(path).expect("create database"));
    }

    #[test]
    fn modelscope_downloads_snapshot_and_opens_only_present_split_databases() {
        let snapshot_path = temp_snapshot("modelscope-snapshot");
        fs::create_dir_all(&snapshot_path).expect("create snapshot");
        fs::write(
            snapshot_path.join(README_FILE),
            "---\nlicense: Apache License 2.0\nlanguage: zh\n---\n# Calls\n",
        )
        .expect("write README");
        create_database(&snapshot_path.join(TRAIN_DB_FILE));
        create_database(&snapshot_path.join(TEST_DB_FILE));

        let downloader = FakeDownloader {
            snapshot_path: snapshot_path.clone(),
            request: Mutex::new(None),
        };
        let cache_dir = std::env::temp_dir().join("asr-data-modelscope-cache");
        let dataset = AudioDataset::from_modelscope_with_downloader(
            &downloader,
            "di-osc/calls",
            Some("v1"),
            Some(&cache_dir),
        )
        .expect("open dataset");

        assert_eq!(dataset.name(), "di-osc/calls");
        assert_eq!(dataset.version(), "v1");
        assert_eq!(dataset.license(), "Apache License 2.0");
        assert_eq!(dataset.snapshot_path(), Some(snapshot_path.as_path()));
        assert!(dataset.train().is_some());
        assert!(dataset.val().is_none());
        assert!(dataset.test().is_some());
        assert!(dataset.train_database_path().is_some());
        assert!(dataset.val_database_path().is_none());
        assert!(dataset.test_database_path().is_some());
        assert_eq!(
            *downloader.request.lock().expect("request lock"),
            Some(DownloadRequest {
                repo_id: "di-osc/calls".to_owned(),
                revision: "v1".to_owned(),
                cache_dir,
            })
        );
        assert!(
            dataset
                .train()
                .expect("train database")
                .set_metadata("changed", &true.into())
                .is_err()
        );

        drop(dataset);
        fs::remove_dir_all(snapshot_path).expect("remove snapshot");
    }

    #[test]
    fn snapshot_without_readme_or_split_databases_is_valid() {
        let snapshot_path = temp_snapshot("empty-snapshot");
        fs::create_dir_all(&snapshot_path).expect("create snapshot");
        let downloader = FakeDownloader {
            snapshot_path: snapshot_path.clone(),
            request: Mutex::new(None),
        };
        let dataset =
            AudioDataset::from_modelscope_with_downloader(&downloader, "di-osc/empty", None, None)
                .expect("empty snapshot is valid");

        assert_eq!(dataset.license(), "");
        assert!(dataset.train().is_none());
        assert!(dataset.val().is_none());
        assert!(dataset.test().is_none());

        fs::remove_dir_all(snapshot_path).expect("remove snapshot");
    }

    #[test]
    fn modelscope_license_supports_plain_and_quoted_scalars() {
        assert_eq!(
            parse_modelscope_license("---\nlicense: Apache License 2.0\n---\n"),
            Ok("Apache License 2.0".to_owned())
        );
        assert_eq!(
            parse_modelscope_license("---\nlicense: \"CC-BY-4.0\"\n---\n"),
            Ok("CC-BY-4.0".to_owned())
        );
        assert_eq!(
            parse_modelscope_license("---\nlicense: 'ODC-BY'\n---\n"),
            Ok("ODC-BY".to_owned())
        );
        assert_eq!(
            parse_modelscope_license("# No front matter\n"),
            Ok(String::new())
        );
        assert_eq!(
            parse_modelscope_license("---\nlanguage: zh\n---\n"),
            Ok(String::new())
        );
        assert!(parse_modelscope_license("---\nlicense: [MIT]\n---\n").is_err());
        assert!(parse_modelscope_license("---\nlicense: MIT\n").is_err());
    }

    #[test]
    fn invalid_present_split_database_has_a_contextual_error() {
        let snapshot_path = temp_snapshot("invalid-snapshot");
        fs::create_dir_all(&snapshot_path).expect("create snapshot");
        fs::write(snapshot_path.join(VAL_DB_FILE), "not sqlite").expect("write invalid database");
        let downloader = FakeDownloader {
            snapshot_path: snapshot_path.clone(),
            request: Mutex::new(None),
        };
        let error =
            AudioDataset::from_modelscope_with_downloader(&downloader, "di-osc/broken", None, None)
                .expect_err("invalid database should fail");

        assert!(matches!(
            &error,
            AudioDatasetError::Database { split, .. } if *split == "val"
        ));
        assert!(error.to_string().contains("val"));

        fs::remove_dir_all(snapshot_path).expect("remove snapshot");
    }

    #[test]
    fn audio_db_from_modelscope_rejects_empty_identity() {
        assert!(matches!(
            AudioDb::from_modelscope(" ", "train.db", None, None),
            Err(AudioDbError::EmptyRepositoryId)
        ));
        assert!(matches!(
            AudioDb::from_modelscope("di-osc/calls", "  ", None, None),
            Err(AudioDbError::EmptyFilePath)
        ));
        assert!(matches!(
            AudioDb::from_modelscope("di-osc/calls", "train.db", Some(""), None),
            Err(AudioDbError::EmptyRevision)
        ));
    }

    #[test]
    fn modelscope_download_failure_has_repository_context() {
        let error = AudioDataset::from_modelscope_with_downloader(
            &FailingDownloader,
            "di-osc/missing",
            Some("v2"),
            None,
        )
        .expect_err("download should fail");

        assert!(matches!(
            &error,
            AudioDatasetError::ModelScopeDownload {
                repo_id,
                revision,
                ..
            } if repo_id == "di-osc/missing" && revision == "v2"
        ));
    }
}
