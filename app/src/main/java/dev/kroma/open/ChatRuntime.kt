package dev.kroma.open

import android.app.ActivityManager
import android.content.Context
import android.os.Build
import android.os.SystemClock
import java.io.*
import java.util.concurrent.ScheduledThreadPoolExecutor
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.concurrent.thread

internal data class ChatReport(val backend: String, val layers: Int, val bufferKB: Int, val context: Int,
    val fallback: String, val input: Int = 0, val output: Int = 0, val firstMs: Int = 0, val speed: Double = 0.0) {
    fun summary() = buildString {
        append(backend)
        if (layers > 0) append(" · $layers 层 · 设备权重 "+bufferKB/1024+" MiB")
        if (input > 0) {
            append("\n上下文 "+(input+output)+" / $context · 首字 $firstMs ms")
            if (speed > 0) append(" · %.1f token/s".format(speed))
        }
        if (fallback.isNotEmpty()) append("\n$fallback")
    }
}

/** Only Resident's worker takes/parks sessions. UI cancellation may kill the checked-out child. */
internal object ChatRuntime {
    const val KEEP = "chat_keep"
    const val AUTO = "chat_auto"
    const val IMAGE_AUTO = "chat_image_auto"
    val clock = ScheduledThreadPoolExecutor(1) { r -> Thread(r,"chat-timeout").apply { isDaemon = true } }
        .apply { removeOnCancelPolicy = true }
    @Volatile private var idle: Session? = null
    private val fastCpuAvailable by lazy {
        if (Build.VERSION.SDK_INT < 31 || !Build.SUPPORTED_64_BIT_ABIS.contains("arm64-v8a")) false
        else runCatching {
            val features = File("/proc/cpuinfo").readText()
            // armv8.2-a+dotprod+i8mm+fp16, the instruction set used by the
            // tuned worker. The generic worker remains the compatibility path.
            listOf("i8mm", "asimddp", "asimdhp").all { it in features }
        }.getOrDefault(false)
    }
    val reports = java.util.concurrent.ConcurrentHashMap<String,ChatReport>()
    fun ready(id: String?) = idle?.let { it.id == id && it.process.isAlive } == true
    fun release() = Resident.submit { drop() }
    fun drop() { val old = idle; idle = null; old?.close() }
    fun beforeDrawing(ctx: Context) {
        if (idle != null && low(ctx, 2100L shl 20)) drop()
    }
    fun low(ctx: Context, need: Long): Boolean {
        val info = ActivityManager.MemoryInfo()
        ctx.getSystemService(ActivityManager::class.java).getMemoryInfo(info)
        return info.lowMemory || info.availMem < maxOf(need, info.threshold * 2)
    }
    fun take(model: ChatModel, engine: ChatEngine): Session? {
        val old = idle; idle = null
        if (old != null && old.id == model.id && old.engine == engine && old.process.isAlive) return old
        old?.close(); return null
    }
    fun start(ctx: Context, model: ChatModel, engine: ChatEngine, device: String, reason: String): Session {
        val need = model.file.length() + (640L shl 20) + (engine.context.toLong() shl 15)
        if (low(ctx,need)) Resident.makeRoom()
        require(!low(ctx,need)) { "可用内存不足，模型 "+model.size+"。请降低上下文、释放其他模型或选择更小的模型。" }
        val dir = ctx.applicationInfo.nativeLibraryDir
        val fast = File(dir,"libchatcompletion-fast.so")
        val exe = if (device == "CPU" && fastCpuAvailable && fast.isFile) fast else File(dir,"libchatcompletion.so")
        check(exe.isFile) { "缺少本地文字引擎，请重新安装完整 APK" }
        val process = ProcessBuilder(exe.path,model.file.path,device,engine.context.toString(),engine.batch.toString(),
            engine.threads.toString(),engine.layers.toString(),engine.kv,engine.flash.toString()).apply {
            environment()["HOME"] = ctx.filesDir.path
            environment()["LD_LIBRARY_PATH"] = "$dir:/vendor/lib64"
            environment()["ADSP_LIBRARY_PATH"] = "$dir;/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp;/vendor/dsp"
            environment()["GGML_OPENCL_KERNEL_CACHE_DIR"] = File(ctx.cacheDir,"opencl-b13559").apply { mkdirs() }.path
        }.start()
        return Session(model.id,process,engine,device,reason)
    }
    fun park(session: Session, ctx: Context) {
        idle = session
        val app = ctx.applicationContext
        val start = SystemClock.elapsedRealtime()
        fun checkIdle() {
            if (idle !== session || session.parkedAt != start) return
            val mins = ChatSettings.read(app,session.id).idle
            if (!session.process.isAlive || (mins > 0 && SystemClock.elapsedRealtime() - start >= mins*60000L) || low(app,768L shl 20)) drop()
            else clock.schedule({ Resident.submit { checkIdle() } }, 15, TimeUnit.SECONDS)
        }
        session.parkedAt = start
        checkIdle()
    }
    class Session(val id: String, val process: Process, val engine: ChatEngine, val device: String, val reason: String) {
        var parkedAt = 0L
        private val diagnostic = ChatDiagnostic()
        private val drain = thread(name="chat-stderr",isDaemon=true) {
            try { diagnostic.read(process.errorStream) } catch (_: IOException) { /* cancelled */ }
        }
        private val input = DataInputStream(process.inputStream.buffered())
        private val output = DataOutputStream(process.outputStream.buffered())
        lateinit var report: ChatReport
        fun init() {
            if (!::report.isInitialized) {
                check(input.readInt() == 0x58593138) { "文字引擎版本不匹配" }
                report = ChatReport(device,input.readInt(),input.readInt(),engine.context,reason)
                check(device == "CPU" || report.layers > 0 && report.bufferKB > 0) { "设备未载入权重" }
            }
        }
        fun failure(probe: Boolean): ChatEngineError {
            if (process.waitFor(1, TimeUnit.SECONDS)) drain.join(500)
            return ChatEngineError(diagnostic.describe(if (process.isAlive) -1 else process.exitValue()), probe)
        }
        fun close() {
            if (process.isAlive) { process.destroyForcibly(); process.waitFor(2,TimeUnit.SECONDS) }
            runCatching { output.close() }; runCatching { input.close() }
        }
        fun reply(packet: ChatPacket, limit: Int, sampling: ChatSampling, show: Boolean, stream: (String,Int) -> Unit): Pair<String,String> {
            val data = packet.text.toByteArray()
            output.writeInt(data.size); output.writeInt(limit); output.writeInt(packet.cuts.size-1)
            sampling.words().forEach(output::writeInt); packet.cuts.forEach(output::writeInt)
            output.write(data); output.flush()
            val used = input.readInt()
            require(used > 0) { "当前输入和回复预留超过上下文，请增加上下文、缩短消息或调低回复上限" }
            val result = ByteArrayOutputStream(); var updated = 0L
            fun split(): Pair<String,String> {
                val raw = result.toString("UTF-8").trimEnd('�')
                val (thought,body) = ChatMarkdown.thinkingAndText(if (packet.reasoning) "<think>"+raw else raw)
                return ChatPrompt.clean(body) to if (show) thought else ""
            }
            val buffer = ByteArray(8192)
            var emitted = 0
            while (true) {
                val n = input.readInt(); if (n == 0) break
                check(n in 1..buffer.size && result.size()+n <= 1048576) { "文字输出异常" }
                input.readFully(buffer,0,n); result.write(buffer,0,n); emitted++
                val now = SystemClock.elapsedRealtime()
                if (now-updated >= 90) {
                    val (body,thought) = split()
                    stream(if (thought.isEmpty()) body else "<think>$thought</think>$body",emitted)
                    updated = now
                }
            }
            val count = input.readInt(); val first = input.readInt(); val elapsed = input.readInt()
            val intervals = if (count == limit) count-1 else count
            report = report.copy(input=used,output=count,firstMs=first,speed=if (elapsed>0) intervals*1e6/elapsed else 0.0)
            return split()
        }
    }
}

internal class ChatRun {
    private val cancelled = AtomicBoolean()
    @Volatile private var process: Process? = null
    val active get() = !cancelled.get()
    @Volatile var outputTokens = 0
        private set
    var thought = ""
        private set
    fun stop() { cancelled.set(true); process?.destroyForcibly() }
    fun checkActive() { check(!cancelled.get()) { "已停止" } }
    fun warm(ctx: Context, model: ChatModel) {
        execute(ctx,model,ChatSettings.read(ctx,model.id),null,0,true) {}
        check(ChatRuntime.ready(model.id)) { "内存紧张，文字模型已释放" }
    }
    fun benchmark(ctx: Context,model: ChatModel,settings: ChatSettings): ChatReport {
        val packet = ChatPrompt.packet(model,emptyList(),"请用中文写一段一百字左右的海边日出描写，包含天空、大海和沙滩。",false,null,false,8192)
        val test = settings.copy(show=false,think=false,sample=ChatSampling(temp=0))
        execute(ctx,model,test,packet,64,settings.keep) {}
        return ChatRuntime.reports.getValue(model.id)
    }
    fun complete(ctx: Context, model: ChatModel, history: List<ChatMessage>, input: String,
                 draw: Boolean = false, probe: Boolean = false, keep: Boolean = false, stream: (String) -> Unit = {},
                 system: String? = null): String {
        var cfg = ChatSettings.read(ctx,model.id)
        if (draw || probe) cfg = cfg.copy(think=false,show=false,sample=cfg.sample.copy(temp=300))
        val m = if (cfg.think) ChatFiles.inspect(model) else model
        val prompt = ChatPrompt.packet(m,history,input,draw,system,cfg.think,minOf(1048576,cfg.engine.context*16))
        return execute(ctx,m,cfg,prompt,if (probe) 1 else if (draw) 320 else cfg.limit,keep,stream)
    }
    private fun execute(ctx: Context, model: ChatModel, cfg: ChatSettings, prompt: ChatPacket?, limit: Int,
                        keep: Boolean, stream: (String) -> Unit): String {
        checkActive(); cfg.checked()
        val engine = cfg.engine
        var reused = ChatRuntime.take(model,engine)
        val order = engine.order().dropWhile { reused != null && it != reused?.device }
        val failures = mutableListOf<String>()
        for (device in order) {
            val session = reused ?: ChatRuntime.start(ctx,model,engine,device,failures.joinToString("\n"))
            reused = null
            process = session.process
            val timedOut = AtomicBoolean()
            val guard = ChatRuntime.clock.schedule({ timedOut.set(true); session.process.destroyForcibly() },
                if (limit <= 1) 120L else maxOf(300L,limit/4L),TimeUnit.SECONDS)
            var success = false
            var published = false
            try {
                checkActive(); session.init(); checkActive()
                val (text,thinking) = if (prompt == null) "" to "" else session.reply(prompt,limit,cfg.sample,cfg.show) { it, count ->
                    outputTokens = count
                    if (it.isNotEmpty()) { published = true; stream(it) }
                }
                checkActive(); success = true
                if (!model.id.startsWith(".partial-")) ChatRuntime.reports[model.id] = session.report
                thought = thinking
                check(limit <= 1 || text.isNotBlank()) {
                    if (prompt?.reasoning == true) "模型未结束思考，请增加回复上限或关闭思考" else "没有收到文字回复，请检查模型或缩短上文"
                }
                return text
            } catch (_: IOException) {
                checkActive()
                val err = if (timedOut.get()) ChatEngineError("模型响应超时",limit==1) else session.failure(limit==1)
                checkActive()
                failures.add(device+" · "+err.message)
                if (published || device == "CPU") throw ChatEngineError(failures.joinToString("\n"),limit==1)
            } finally {
                guard.cancel(false); process = null
                if (success && keep && active && session.process.isAlive) ChatRuntime.park(session,ctx) else session.close()
            }
            checkActive()
        }
        error("未找到可用的推理设备")
    }
}
