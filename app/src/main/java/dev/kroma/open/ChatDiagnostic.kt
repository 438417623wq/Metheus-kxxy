package dev.kroma.open

import java.io.InputStream

internal class ChatEngineError(message: String, val probe: Boolean) : IllegalStateException(message)

/** Drain continuously so the native process never blocks. Only emit known diagnostic fields. */
internal class ChatDiagnostic {
    private val missing = Regex("tensor '(blk[.][0-9]{1,5}[.][a-zA-Z0-9_.]{1,80})' not found")
    @Volatile private var reason: String? = null

    fun read(stream: InputStream) {
        stream.bufferedReader(Charsets.UTF_8).use { reader ->
            val buf = CharArray(2048)
            var overlap = ""
            while (true) {
                val n = reader.read(buf)
                if (n < 0) return
                if (reason != null) continue
                val part = overlap + String(buf, 0, n)
                val tensor = missing.find(part)?.groupValues?.get(1)
                val text = part.lowercase()
                reason = when {
                    tensor != null -> "引擎找不到权重 $tensor。请检查模型是否完整，或换用兼容的 GGUF 版本。"
                    "unknown model architecture" in text || "unsupported model architecture" in text -> "当前引擎不支持此模型架构，请换用兼容的文字模型。"
                    "wrong shape" in text || "check_tensor_dims:" in text && "expected" in text -> "权重尺寸与模型结构不匹配，请检查模型版本。"
                    "failed to allocate" in text || "cannot allocate memory" in text || "out of memory" in text -> "分配内存失败，请释放内存或选择更小的模型。"
                    "invalid argument:" in text || "unknown argument:" in text -> "文字引擎不支持当前启动参数，请更新应用。"
                    "failed to open gguf file" in text -> "无法打开模型文件，请重新导入。"
                    "failed to read tensor" in text || "unexpected end of file" in text -> "读取权重失败，请检查文件是否完整。"
                    else -> null
                }
                overlap = part.takeLast(160)
            }
        }
    }

    fun describe(code: Int): String {
        val detail = reason ?: when (code) {
            10 -> "设备驱动不可用或未授权。"
            11 -> "模型未成功加载到加速设备。"
            3, 4, 8 -> "当前设备无法运行这组推理参数，请尝试自动注意力和 F16 缓存。"
            132 -> "当前处理器不支持引擎使用的指令。"
            137 -> "文字进程被系统终止。请检查可用内存后重试。"
            134, 139 -> "文字引擎运行时异常退出，请检查模型兼容性。"
            else -> "文字引擎未能完成推理，请检查模型兼容性和可用内存。"
        }
        return "$detail（引擎 b13559，退出码 $code）"
    }
}
