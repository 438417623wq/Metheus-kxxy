package dev.kroma.open

import android.content.Context
import android.net.Uri
import android.provider.OpenableColumns
import org.json.JSONObject
import java.io.DataInputStream
import java.io.File
import java.util.UUID

/** Only accept a single GGUF with a known turn format. Never evaluate templates from a file. */
internal enum class ChatFormat(val stop: String) {
    CHATML("<|im_end|>"), LLAMA3("<|eot_id|>"), GEMMA("<end_of_turn>"), PHI("<|end|>");

    fun turn(role: String, value: String? = null): String {
        val header = when (this) {
            CHATML -> "<|im_start|>$role\n"
            LLAMA3 -> "<|start_header_id|>$role<|end_header_id|>\n\n"
            GEMMA -> "<start_of_turn>${if (role == "assistant") "model" else role}\n"
            PHI -> "<|$role|>\n"
        }
        if (value == null) return header
        val safe = value.replace("<|", "＜|").replace("<start_of_turn>", "＜start_of_turn>").replace("<end_of_turn>", "＜end_of_turn>")
        return header + safe + stop + if (this == LLAMA3) "" else "\n"
    }

    companion object {
        fun detect(template: String) = when {
            "<|im_start|>" in template && CHATML.stop in template -> CHATML
            "<|start_header_id|>" in template && LLAMA3.stop in template -> LLAMA3
            "<start_of_turn>" in template && GEMMA.stop in template -> GEMMA
            "<|user|>" in template && PHI.stop in template -> PHI
            else -> error("未识别对话模板，请使用 ChatML、Llama 3、Gemma 或 Phi 指令模型。")
        }
    }
}

internal data class ChatModel(val file: File, val name: String, val arch: String, val format: ChatFormat,
                              val layers: Int = 0, val window: Int = 0, val thinking: Boolean = false) {
    val id get() = file.parentFile!!.name
    val size get() = "%.2f GB".format(file.length() / 1e9)
    val title get() = name.removeSuffix(".gguf").substringBefore("-Instruct").take(44)
}

internal object ChatFiles {
    private fun root(ctx: Context) = File(ctx.noBackupFilesDir, "chat-models").apply { mkdirs() }
    // The worker is shared with all imports. A previous process may have died during a multi-GB copy.
    fun cleanInterrupted(ctx: Context) {
        root(ctx).listFiles().orEmpty().filter { it.isDirectory && it.name.startsWith(".partial-") }.forEach { it.deleteRecursively() }
        File(ctx.cacheDir, "chat-input").listFiles().orEmpty().filter { it.isFile && it.extension == "txt" }.forEach { it.delete() }
    }
    fun list(ctx: Context): List<ChatModel> = root(ctx).listFiles().orEmpty().filterNot { it.name.startsWith(".") }.mapNotNull { dir ->
        runCatching {
            val f = File(dir, "model.gguf")
            val info = JSONObject(File(dir, "info.json").readText())
            check(f.isFile && f.length() == info.getLong("size"))
            val known = enriched[dir.name]
            known ?: ChatModel(f, info.getString("name"), info.getString("arch"), ChatFormat.valueOf(info.getString("format")),
                info.optInt("layers"),info.optInt("window"), info.optBoolean("thinking"))
        }.getOrNull()
    }.sortedBy { it.name }

    private val enriched = java.util.concurrent.ConcurrentHashMap<String, ChatModel>()

    // Called on Resident's worker. Keep metadata intact if unlinking the imported file fails.
    fun deleteCopy(ctx: Context, model: ChatModel) {
        val dir = File(root(ctx),model.id)
        val copy = File(dir,"model.gguf")
        require(dir.canonicalFile.parentFile == root(ctx).canonicalFile && dir.canonicalFile.name == model.id &&
            model.file == copy && copy.isFile && File(dir,"info.json").isFile) { "找不到应用内的模型副本" }
        if (ChatRuntime.ready(model.id)) ChatRuntime.drop()
        check(copy.delete()) { "未能删除模型文件，请稍后重试" }
        File(dir,"info.json").delete()
        dir.delete()
        enriched.remove(model.id)
        ChatRuntime.reports.remove(model.id)
        ChatSettings.remove(ctx,model.id)
    }

    // Legacy imports are inspected only on the worker thread when the settings are opened.
    fun inspect(model: ChatModel): ChatModel = if (model.layers > 0) model else enriched[model.id] ?: runCatching {
        read(model.file, model.name).also { enriched[model.id] = it }
    }.getOrDefault(model)

    fun read(file: File, name: String): ChatModel = DataInputStream(file.inputStream().buffered(65536)).use { data ->
        fun int() = Integer.reverseBytes(data.readInt())
        fun long() = java.lang.Long.reverseBytes(data.readLong())
        fun length(limit: Long): Int = long().also { require(it in 0..limit) { "GGUF 元数据超出限制" } }.toInt()
        fun string(max: Long): String = ByteArray(length(max)).also { data.readFully(it) }.toString(Charsets.UTF_8)
        fun skip(n: Int) { require(data.skipBytes(n) == n) { "模型文件不完整" } }
        fun skipValues(type: Int, count: Int) {
            val width = when (type) {
                0, 1, 7 -> 1
                2, 3 -> 2
                4, 5, 6 -> 4
                10, 11, 12 -> 8
                8 -> { repeat(count) { skip(length(8L shl 20)) }; return }
                else -> error("不支持这种 GGUF 元数据")
            }
            skip(width * count)
        }
        require(int() == 0x46554747 && int() in 2..3 && long() in 1..1000000) { "请选择完整的 GGUF v2 / v3 文字模型" }
        var arch = ""; var template = ""; var layers = 0; var window = 0
        repeat(length(65536)) {
            val key = string(4096); val kind = int()
            when {
                key == "general.architecture" && kind == 8 -> arch = string(128)
                key == "tokenizer.chat_template" && kind == 8 -> template = string(2L shl 20)
                kind == 4 && key.endsWith(".block_count") -> layers = int().coerceIn(0, 4096)
                kind == 4 && key.endsWith(".context_length") -> window = int().coerceAtLeast(0)
                key == "split.count" && kind == 2 -> require(java.lang.Short.reverseBytes(data.readShort()).toInt() == 1) { "暂不支持分片模型，请使用单文件 GGUF" }
                kind == 9 -> skipValues(int(), length(4000000))
                else -> skipValues(kind, 1)
            }
        }
        require(arch.isNotEmpty() && data.read() >= 0) { "模型文件不完整" }
        ChatModel(file, name, arch, ChatFormat.detect(template),layers,window,
            arch.startsWith("qwen3") && "enable_thinking" in template)
    }

    fun import(ctx: Context, uri: Uri, run: ChatRun, progress: (String) -> Unit): ChatModel {
        val resolver = ctx.contentResolver
        var name = "本地模型.gguf"; var size = -1L
        runCatching { resolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME, OpenableColumns.SIZE), null, null, null)?.use {
            if (it.moveToFirst()) {
                name = it.getString(0)?.take(180) ?: name
                if (!it.isNull(1)) size = it.getLong(1)
            }
        } }
        require(name.endsWith(".gguf", true)) { "请从手机中选择 .gguf 文件" }
        val root = root(ctx); val id = UUID.randomUUID().toString()
        val dir = File(root, ".partial-$id"); check(dir.mkdir()) { "无法创建模型目录" }
        try {
            val f = File(dir, "model.gguf")
            val capacity = dir.usableSpace - (128L shl 20)
            require(size <= capacity) { "手机剩余存储空间不足，请先腾出空间" }
            checkNotNull(resolver.openInputStream(uri)) { "无法打开选中的文件" }.use { input ->
                f.outputStream().use { out ->
                    val buf = ByteArray(1024 * 1024); var written = 0L; var next = 0L
                    while (true) {
                        run.checkActive()
                        val n = input.read(buf); if (n < 0) break
                        written += n; require(written <= capacity) { "手机剩余存储空间不足" }
                        out.write(buf, 0, n)
                        if (written >= next) {
                            next = written + (16L shl 20)
                            progress(if (size > 0) "正在导入  ${100 * written / size}%" else "正在导入  ${written shr 20} MB")
                        }
                    }
                    require(size <= 0 || size == written) { "模型文件不完整，请重新选择" }
                }
            }
            progress("正在检查模型和对话模板…")
            val model = try { read(f, name) } catch (_: java.io.EOFException) { error("模型文件不完整，请重新选择") }
            progress("正在试加载 ${model.title}…")
            run.complete(ctx, model, emptyList(), "你好", probe = true)
            run.checkActive()
            val info = JSONObject().put("name", name).put("size", f.length()).put("arch", model.arch).put("format", model.format.name)
                .put("layers",model.layers).put("window",model.window).put("thinking",model.thinking)
            File(dir, "info.json").writeText(info.toString())
            val dest = File(root, id)
            check(dir.renameTo(dest)) { "保存模型失败" }
            return model.copy(file = File(dest, f.name))
        } finally { if (dir.exists()) dir.deleteRecursively() }
    }
}
