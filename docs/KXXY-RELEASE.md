# Metheus kxxy 发布与更新

Android 安装包名为 `dev.kroma.open.kxxy`。保留 `dev.kroma.open` 源码命名空间，原生引擎依靠这个类路径调用 JNI。原版 Metheus 与此版本可并存，应用私有数据各自独立。

## 保留签名

请将 `%USERPROFILE%/.android/dev.kroma.open.kxxy/` 下的两个文件一起加密备份到安全位置。不要提交到 Git，也不要随 APK 分发。

- `metheus-kxxy-release.p12` 是发布密钥库。
- `keystore.properties` 含密码、别名和密钥库路径。换电脑后将两个文件恢复到新用户的同名目录，并把 `storeFile` 改为新的绝对路径，路径分隔符使用 `/`。

发布证书 SHA-256 指纹为 `91cb70915abef8f790d50148be248f5d43e84266b833a3733d80a4b05acf0a30`。丢失私钥后无法用新密钥直接覆盖已安装的版本。

## 构建后续版本

1. 保持包名和签名不变，在 `app/build.gradle` 中递增 `versionCode`（本版为 1400，版本名 0.14.0），并更新 `versionName`。
2. 如果是全新检出，按 [构建说明](BUILDING.md) 配置 Android SDK 并补齐原生库。当前版本取自 [上游 v0.12.1 正式版](https://github.com/Pixfanthav/Metheus/releases/tag/v0.12.1) 的 `metheus-0.12.1.apk`，SHA-256 为 `35c9f9824fc41beba38958559f0e9b2fc55f72178727bdd029400a1a5191134f`。仅复制文档列出的 12 个库，ONNX Runtime 由 Gradle 提供。升级引擎时请同步匹配新版本。
3. 在项目根目录打开 PowerShell，运行 `./gradlew.bat :app:testGithubReleaseUnitTest :app:assembleGithubRelease`。
4. 从 `app/build/outputs/apk/github/release/` 获取 `app-github-release.apk`。用 Android 构建工具的 `apksigner verify --verbose --print-certs` 检查 APK 签名及上述指纹后再发布。
