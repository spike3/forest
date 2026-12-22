//! 可选真机测试。创建隔离工作目录，使用本机 codex，无凭据，不调用模型。
use forest::{CodexHarness, HarnessAdapter, SessionOptions, StandardMessage};
use std::{env, fs, path::PathBuf};
use tokio::process::Command;

struct TempHome(PathBuf);
impl Drop for TempHome {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[tokio::test]
#[ignore = "requires a local codex app-server on PATH"]
async fn local_codex_session_and_injection() -> Result<(), Box<dyn std::error::Error>> {
    let home = TempHome(env::temp_dir().join(format!("forest-test-{}", uuid::Uuid::new_v4())));
    fs::create_dir(&home.0)?;
    let mut cmd = Command::new("codex");
    cmd.arg("app-server")
        .current_dir(&home.0)
        .env_clear()
        .env("HOME", &home.0)
        .env("CODEX_HOME", &home.0)
        .env("PATH", env::var_os("PATH").unwrap_or_default());
    let client = CodexHarness::connect(cmd).await?;
    let session = client
        .start_session(SessionOptions {
            cwd: Some(home.0.clone()),
            ..SessionOptions::default()
        })
        .await?;
    assert!(!session.as_str().is_empty());
    client
        .inject(
            &session,
            &[
                &StandardMessage::user("forest-local-check"),
                &StandardMessage::assistant("Acknowledged"),
            ],
        )
        .await?;
    // inject 不新建 Turn，查询公开历史可能为空。实际 item 回放由模拟服务测试覆盖。
    let _history = client.history(&session).await?;
    let fork = client.fork(&session).await?;
    assert_ne!(fork, session);
    assert_eq!(client.resume(&session).await?, session);
    Ok(())
}
