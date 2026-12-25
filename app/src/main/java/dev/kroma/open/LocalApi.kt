package dev.kroma.open

import org.json.JSONArray
import org.json.JSONObject
import java.io.BufferedInputStream
import java.io.InputStream
import java.io.OutputStream
import java.net.InetAddress
import java.net.InetSocketAddress
import java.net.ServerSocket
import java.net.Socket
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import kotlin.concurrent.thread

/**
 * The local picture API (Settings, off by default): other apps on this phone (SillyTavern and the like) ask the app for a
 * picture over HTTP at 127.0.0.1:8081, or the whole network when "allow the network" is on too.
 *
 * Two forms of the same thing, written here from their public descriptions (no code taken):
 *  - the AUTOMATIC1111 WebUI's: what SillyTavern's "Stable Diffusion WebUI (AUTOMATIC1111)" source calls. The lists it reads
 *    (models, samplers, ...) hold the model on Metheus's screen only; POST /sdapi/v1/txt2img answers when the picture is done.
 *  - Local Dream's: GET /health, POST /generate answered as server-sent events (progress, then complete or error), the
 *    picture as bare RGB like theirs. GET /status, /props and /last.png answer as the community fork of Kroma that first
 *    had this API describes them in its docs, so the SillyTavern scripts made for it keep working.
 *
 * A request may name the model (the screen switches to it, as if picked there), its LoRAs, the steps, the size (fitted to
 * the model) and the seed; what it leaves out is what is on Metheus's screen. The sampling is always the screen's. The start picture and the references on the screen are left out,
 * and the content filter is the same as for the Generate button: a refused prompt, a blurred or discarded picture is an error
 * here, never the picture. One picture at a time: a request while a picture is being drawn is answered busy.
 */
object LocalApi {
    const val PORT = 8081
    /** the port it listens on: Settings may move it off 8081 when another app (Local Dream) holds that */
    @Volatile var port = PORT; private set
    fun portOf(prefs: android.content.SharedPreferences) = prefs.getInt("api_port", PORT).takeIf { it in 1024..65535 } ?: PORT

    class Req(val prompt: String, val w: Int, val h: Int, val seed: Long?, val steps: Int = 0, val model: String = "",
              val loras: List<Pair<String, Int>>? = null)
    /** One request's picture: [png] (the saved file, with its settings in it) or [err], when [latch] opens */
    class Task {
        internal var chat = false
        internal var ticket: TavernTicket? = null
        internal var file: java.io.File? = null
        internal var options: Kxxy? = null
        internal var tuning: Advanced.Tuning? = null
        internal var advanced: Boolean? = null
        internal var translate: Boolean? = null
        internal var fixed: String? = null
        internal var accelerated = false
        @Volatile var png: ByteArray? = null; @Volatile var err: String? = null
        @Volatile var seed = 0L; @Volatile var w = 0; @Volatile var h = 0
        val latch = CountDownLatch(1); val t0 = System.currentTimeMillis()
        fun fail(e: String) = apply { err = e; latch.countDown() }
    }

    /** the activity whose screen a request draws with (set on its start, cleared when it goes) */
    @Volatile var act: MainActivity? = null
    @Volatile private var server: ServerSocket? = null
    val on get() = server?.isClosed == false

    @Synchronized fun start(lan: Boolean, at: Int = PORT): Boolean {
        port = at
        server?.let { runCatching { it.close() } }; server = null
        return runCatching {
            val s = ServerSocket(); s.reuseAddress = true
            s.bind(InetSocketAddress(if (lan) InetAddress.getByName("0.0.0.0") else InetAddress.getLoopbackAddress(), port))
            server = s
            thread(name = "kroma-api", isDaemon = true) {
                while (!s.isClosed) { val c = runCatching { s.accept() }.getOrNull() ?: break
                    thread(isDaemon = true) { runCatching { serve(c) }.onFailure { Logs.add("local API: ${it.message}") } } }
            }
            Logs.add("local API on ${if (lan) "0.0.0.0" else "127.0.0.1"}:$port"); true
        }.getOrElse { Logs.add("local API could not start: ${it.message}"); false }
    }
    @Synchronized fun stop() {
        server?.let { runCatching { it.close() }; Logs.add("local API off") }
        server = null
        tavern.stop()?.let(::interruptTicket)
    }

    // ------------------------------------------------------------------ HTTP (one request a connection)

    private fun readLine(i: InputStream): String? {
        val b = StringBuilder(); while (true) { val c = i.read(); if (c < 0) return if (b.isEmpty()) null else b.toString()
            if (c == '\n'.code) return b.toString().trimEnd('\r'); if (b.length > 16384) return null; b.append(c.toChar()) }
    }

    private fun serve(c: Socket) = c.use { sock ->
        sock.soTimeout = 30_000
        val inp = BufferedInputStream(sock.getInputStream()); val out = sock.getOutputStream()
        val parts = (readLine(inp) ?: return@use).split(" ")
        if (parts.size < 2) return@use
        var len = 0; var chunked = false
        while (true) { val h = readLine(inp) ?: break; if (h.isEmpty()) break
            val k = h.indexOf(':'); if (k <= 0) continue
            val name = h.substring(0, k).trim(); val v = h.substring(k + 1).trim()
            if (name.equals("content-length", true)) len = v.toIntOrNull() ?: 0
            if (name.equals("transfer-encoding", true) && v.contains("chunked", true)) chunked = true
            if (name.equals("expect", true) && v.equals("100-continue", true)) { out.write("HTTP/1.1 100 Continue\r\n\r\n".toByteArray(Charsets.ISO_8859_1)); out.flush() } }
        val buf = java.io.ByteArrayOutputStream()
        fun take(n: Int): Boolean { if (buf.size() + n > 64 shl 20) return false; val b = ByteArray(n); var got = 0
            while (got < n) { val r = inp.read(b, got, n - got); if (r < 0) break; got += r }; buf.write(b, 0, got); return true }
        val fits = if (!chunked) take(len) else run { var ok = true
            while (true) { val n = (readLine(inp) ?: break).substringBefore(';').trim().toIntOrNull(16) ?: break
                if (n == 0) { readLine(inp); break }; if (!take(n)) { ok = false; break }; readLine(inp) }; ok }
        if (!fits) { send(out, 413, err("request too large")); return@use }
        sock.soTimeout = 0       // a picture takes minutes
        route(parts[0].uppercase(), parts[1].substringBefore('?').trimEnd('/').ifEmpty { "/" }, buf.toString("UTF-8"), out)
    }

    private fun head(code: Int, type: String, len: Long?) = buildString {
        append("HTTP/1.1 $code ${when (code) { 200 -> "OK"; 204 -> "No Content"; 400 -> "Bad Request"; 404 -> "Not Found"; 409 -> "Conflict"
            413 -> "Payload Too Large"; 501 -> "Not Implemented"; 503 -> "Service Unavailable"; else -> "Error" }}\r\n")
        append("Content-Type: $type\r\n"); if (len != null) append("Content-Length: $len\r\n")
        // a page in a browser (SillyTavern's own scripts) may call it too
        append("Access-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\n")
        append("Cache-Control: no-cache\r\nConnection: close\r\n\r\n")
    }
    private fun send(out: OutputStream, code: Int, body: String, type: String = "application/json") {
        val b = body.toByteArray(Charsets.UTF_8)
        out.write(head(code, "$type; charset=utf-8", b.size.toLong()).toByteArray(Charsets.ISO_8859_1)); out.write(b); out.flush()
    }
    private fun err(m: String) = JSONObject().put("error", m).put("detail", m).toString()

    private fun modelName(): String = act?.apiModel?.invoke() ?: BuildConfig.APP_NAME

    private fun route(method: String, path: String, body: String, out: OutputStream) {
        if (method == "OPTIONS") { out.write(head(204, "text/plain", 0).toByteArray(Charsets.ISO_8859_1)); out.flush(); return }
        val get = method == "GET"
        when {
            get && path == "/" -> send(out, 200, "${BuildConfig.APP_NAME} local picture API\n\nGET  /health\nPOST /generate  (Local Dream form, server-sent events)\n" +
                "GET  /sdapi/v1/options, /sdapi/v1/sd-models, /sdapi/v1/progress\nPOST /sdapi/v1/txt2img  (AUTOMATIC1111 form)\nPOST /sdapi/v1/interrupt\n\n" +
                "Draws with the model, LoRAs and steps on ${BuildConfig.APP_NAME}'s screen.\n", "text/plain")
            path.startsWith("/tavern/") -> tavernRoute(method, path, body, out)
            get && path == "/status" -> send(out, 200, JSONObject().put("status", "ok").put("app", BuildConfig.APP_NAME).put("version", BuildConfig.VERSION_NAME)
                .put("port", port).put("tavern", 3).put("accelerated", act?.prefs?.getBoolean("tavern_acceleration", false) == true)
                .put("queued", tavern.queuedCount())
                .put("activity", act?.apiGo != null).put("busy", act?.running == true).put("generating", act?.running == true).toString())
            get && path == "/props" -> send(out, 200, (act?.apiProps?.invoke() ?: JSONObject()).toString())
            // Chat images can include private descriptions in their PNG metadata.
            get && path == "/last.png" -> { val f = act?.lastFile?.takeIf { it.isFile && !it.name.startsWith("chat_") }
                if (f == null) send(out, 404, err("no picture yet")) else { val b = f.readBytes()
                    out.write(head(200, "image/png", b.size.toLong()).toByteArray(Charsets.ISO_8859_1)); out.write(b); out.flush() } }
            get && (path == "/health" || path == "/internal/ping") -> send(out, 200, JSONObject().put("status", "ok").put("model", modelName()).toString())
            path == "/sdapi/v1/options" -> send(out, 200, if (get) JSONObject().put("sd_model_checkpoint", modelName()).put("sd_vae", "Automatic")
                .put("CLIP_stop_at_last_layers", 1).toString() else "{}")     // a model chosen there is not taken: the screen's draws
            get && path == "/sdapi/v1/sd-models" -> send(out, 200, JSONArray().put(JSONObject().put("title", modelName()).put("model_name", modelName())
                .put("hash", JSONObject.NULL).put("sha256", JSONObject.NULL).put("filename", modelName()).put("config", JSONObject.NULL)).toString())
            get && path == "/sdapi/v1/samplers" -> send(out, 200, JSONArray().put(JSONObject().put("name", "Euler").put("aliases", JSONArray().put("euler")).put("options", JSONObject())).toString())
            get && path == "/sdapi/v1/schedulers" -> send(out, 200, JSONArray().put(JSONObject().put("name", "automatic").put("label", "Automatic")).toString())
            get && path == "/sdapi/v1/embeddings" -> send(out, 200, JSONObject().put("loaded", JSONObject()).put("skipped", JSONObject()).toString())
            get && path.startsWith("/sdapi/v1/") && path.substringAfterLast('/') in setOf("upscalers", "latent-upscale-modes", "sd-vae", "sd-modules",
                "loras", "prompt-styles", "hypernetworks", "face-restorers", "realesrgan-models", "scripts") -> send(out, 200, "[]")
            get && path == "/sdapi/v1/progress" -> send(out, 200, progress().toString())
            !get && (path == "/sdapi/v1/interrupt" || path == "/sdapi/v1/skip") -> { interrupt(); send(out, 200, "{}") }
            !get && path == "/sdapi/v1/txt2img" -> txt2img(body, out)
            !get && path == "/sdapi/v1/img2img" -> send(out, 501, err("${BuildConfig.APP_NAME}'s local API makes new pictures only (txt2img)"))
            !get && path == "/generate" -> generateSse(body, out)
            else -> send(out, 404, err("not found: $method $path"))
        }
    }

    internal fun peekQueuedPrompts(limit: Int = 3, model: String = ""): List<String> = tavern.peekQueued(limit, model)

    private val tavern = TavernQueue { ticket ->
        // A manual drawing or export can finish first. Never start two engines.
        while (!ticket.done && on) {
            val t = begin(Req(ticket.prompt, ticket.width, ticket.height, ticket.seedParam, ticket.steps, ticket.model, ticket.loras), ticket)
            if (t.err == BUSY) { Thread.sleep(15); continue }
            t.latch.await()
            ticket.finish(t.file, t.err, t.seed, t.w, t.h)
            break
        }
        if (!ticket.done) ticket.progress("cancelled")
        remember(ticket)
    }

    private fun interruptTicket(ticket: TavernTicket) {
        val a = act ?: return
        a.runOnUiThread {
            if (a.apiTask?.ticket === ticket && a.running) {
                a.stopRequested = true; Engine.abort(true)
            }
        }
    }
    // Persist only file references and terminal states. Never replay an interrupted drawing silently.
    private val historyLock = Any()
    private fun remember(ticket: TavernTicket) {
        val a = act ?: return
        synchronized(historyLock) {
            val info = ticket.snapshot()
            if (info.optString("state") == "done") info.put("file", ticket.file?.name.orEmpty())
            val db = a.getSharedPreferences("tavern_jobs", 0)
            val ids = db.getString("ids", "").orEmpty().split(',').filter { it.isNotBlank() && it != ticket.id } + ticket.id
            val edit = db.edit().putString(ticket.id, info.toString()).putString("ids", ids.takeLast(128).joinToString(","))
            ids.dropLast(128).forEach { edit.remove(it) }; edit.apply()
        }
    }
    private fun previous(id: String): JSONObject? {
        val a = act ?: return null
        val saved = a.getSharedPreferences("tavern_jobs", 0).getString(id, null) ?: return null
        return JSONObject(saved).apply {
            if (optString("state") !in TavernTicket.terminal) put("state", "failed").put("error", "interrupted")
        }
    }
    private fun tavernRoute(method: String, path: String, body: String, out: OutputStream) {
        fun fail(code: Int, reason: String) = send(out, code, err(reason))
        if (method == "POST" && path == "/tavern/batch") {
            if (!on || act == null) return fail(503, "app unavailable")
            val arr = runCatching { JSONObject(body).optJSONArray("jobs") }.getOrNull()
                ?: return fail(400, "invalid jobs")
            if (arr.length() !in 1..8) return fail(400, "invalid jobs")
            val items = ArrayList<TavernSubmit>(arr.length())
            for (i in 0 until arr.length()) {
                val itemObj = arr.optJSONObject(i) ?: return fail(400, "invalid job")
                val jid = itemObj.optString("id").trim()
                if (!TavernTicket.validId.matches(jid)) return fail(400, "invalid job id")
                val req = parse(itemObj.toString()) ?: return fail(400, "invalid prompt")
                if (req.prompt.length > 32768) return fail(400, "invalid prompt")
                items.add(TavernSubmit(jid, req.prompt, req.w, req.h, req.seed, req.steps, req.model, req.loras))
            }
            val batch = tavern.submitBatch(items)
            if (batch == null) {
                val conflict = items.any { item -> tavern.find(item.id)?.let { it.prompt != item.prompt } == true } ||
                    items.groupBy { it.id }.values.any { list -> list.map { it.prompt }.distinct().size > 1 }
                return fail(if (conflict) 409 else 429, if (conflict) "different prompt" else "queue full")
            }
            val (jobs, createdIds) = batch
            val snapshots = JSONArray()
            for (job in jobs) {
                if (job.id in createdIds) remember(job)
                snapshots.put(job.snapshot())
            }
            return send(out, 200, JSONObject().put("jobs", snapshots).toString())
        }
        val pieces = path.removePrefix("/tavern/").split('/')
        val id = pieces.first()
        val action = pieces.getOrNull(1) ?: "status"
        if (!TavernTicket.validId.matches(id)) return fail(400, "invalid job id")
        val obj = runCatching { JSONObject(body) }.getOrNull()
        val post = method == "POST"
        val existing = tavern.find(id)
        val history = if (existing == null) previous(id) else null
        if (action == "image" && method == "GET") {
            val a = act ?: return fail(503, "app unavailable")
            val name = existing?.file?.name ?: history?.optString("file").orEmpty()
            if ((existing?.state ?: history?.optString("state")) != "done" || name.isBlank()) return fail(404, "image unavailable")
            val file = java.io.File(Pictures.dir(a), name)
            if (!name.contains("_" + id) || !file.isFile) return fail(404, "image expired")
            file.inputStream().use { input ->
                out.write(head(200, "image/png", input.channel.size()).toByteArray(Charsets.ISO_8859_1))
                input.copyTo(out, 65536); out.flush()
            }; return
        }
        if (history != null) { history.remove("file"); return send(out, 200, history.toString()) }
        val ticket = when {
            post && action == "submit" -> {
                val req = parse(body) ?: return fail(400, "invalid prompt")
                if (req.prompt.length > 32768) return fail(400, "invalid prompt")
                if (!on || act == null) return fail(503, "app unavailable")
                val job = tavern.submit(id, req.prompt, req.w, req.h, req.seed, req.steps, req.model, req.loras) ?: return fail(429, "queue full")
                if (job.prompt != req.prompt) return fail(409, "different prompt")
                if (existing == null) remember(job)
                job
            }
            post && action in setOf("cancel", "front", "pause", "resume") -> {
                val job = tavern.control(id, action) ?: return fail(404, "job not found")
                if (action == "cancel" && job.cancelled) { interruptTicket(job); remember(job) }; job
            }
            method == "GET" && action == "status" || post && action == "wait" -> existing ?: return fail(404, "job not found")
            else -> return fail(400, "bad request")
        }
        val revision = if (action == "wait") obj?.optLong("revision", -1) ?: -1L else -1L
        send(out, 200, ticket.snapshot(revision).toString())
    }

    private fun progress(): JSONObject {
        val a = act; val busy = a?.running == true && a.apiTask != null
        val i = a?.stepNow ?: -1; val n = a?.stepsNow ?: 0
        return JSONObject().put("progress", if (busy && n > 0 && i >= 0) ((i + 1).toDouble() / n).coerceIn(0.0, 1.0) else 0.0).put("eta_relative", 0.0)
            .put("state", JSONObject().put("job_count", if (busy) 1 else 0).put("sampling_step", (i + 1).coerceAtLeast(0)).put("sampling_steps", n).put("interrupted", false))
            .put("current_image", JSONObject.NULL).put("textinfo", JSONObject.NULL)
    }
    /** the busy answer as the fork's docs give it (a script may look for "busy") */
    private const val BUSY = "busy: another generation is running"

    /** a PNG as bare RGB, 3 bytes a pixel row by row, as Local Dream and the fork send the picture */
    private fun rgb(png: ByteArray): ByteArray? {
        val bm = android.graphics.BitmapFactory.decodeByteArray(png, 0, png.size) ?: return null
        val w = bm.width; val h = bm.height; val px = IntArray(w); val o = ByteArray(w * h * 3); var k = 0
        for (y in 0 until h) { bm.getPixels(px, 0, w, 0, y, w, 1)
            for (c in px) { o[k++] = (c shr 16).toByte(); o[k++] = (c shr 8).toByte(); o[k++] = c.toByte() } }
        bm.recycle(); return o
    }

    private fun interrupt(expected: Task? = act?.apiTask) {
        val a = act ?: return
        if (expected == null || expected.ticket != null) return
        a.runOnUiThread { if (a.running && a.apiTask === expected) { a.stopRequested = true; Engine.abort(true) } }
    }

    private fun parse(body: String): Req? = runCatching { JSONObject(body) }.getOrNull()?.let { o ->
        val p = o.optString("prompt").trim(); if (p.isEmpty()) return null
        var w = o.optInt("width", 0); var h = o.optInt("height", 0)
        // Local Dream's "size": one side for a square
        if (w <= 0 || h <= 0) o.optInt("size", 0).takeIf { it > 0 }?.let { w = it; h = it }
        // "loras": ["name"] (strength 100) or [{"name": ..., "pct": 80}]; left out, the screen's LoRAs for that model
        val l = o.optJSONArray("loras")?.let { a -> (0 until a.length()).mapNotNull { i -> when (val e = a.opt(i)) {
            is String -> e.takeIf { it.isNotBlank() }?.let { it to 100 }
            is JSONObject -> e.optString("name").takeIf { it.isNotBlank() }?.let { it to e.optInt("pct", 100).coerceIn(-1000, 1000) }
            else -> null } } }
        Req(p, w, h, o.optLong("seed", -1L).takeIf { it >= 0 }, o.optInt("steps", 0), o.optString("model").trim().lowercase(), l)
    }

    /** Starts the picture on the screen's thread; the task fails at once when it cannot start (busy, no model, the prompt refused) */
    private fun begin(r: Req, ticket: TavernTicket? = null): Task {
        val a = act ?: return Task().fail("Open the app before drawing")
        val t = Task().also { it.ticket = ticket }
        val ready = CountDownLatch(1)
        val claimed = java.util.concurrent.atomic.AtomicBoolean(false)
        // Reserve the engine and launch in the same UI turn. A timed-out start cannot run later.
        a.runOnUiThread {
            if (!claimed.compareAndSet(false, true)) return@runOnUiThread
            try {
                val go = a.apiGo
                when {
                    ticket?.done == true || !on -> t.fail("stopped")
                    act !== a || go == null -> t.fail("Open the main screen")
                    a.running || a.exporting || a.apiTask != null || a.chatWindow?.busy == true -> t.fail(BUSY)
                    else -> {
                        a.apiTask = t
                        val error = runCatching { go(r) }.getOrElse { it.message ?: it.javaClass.simpleName }
                        if (error != null) { if (a.apiTask === t) a.apiTask = null; t.fail(error) }
                    }
                }
            } finally { ready.countDown() }
        }
        if (!ready.await(20, TimeUnit.SECONDS) && claimed.compareAndSet(false, true)) return t.fail("App did not respond")
        ready.await()
        return t
    }

    private fun txt2img(body: String, out: OutputStream) {
        val r = parse(body) ?: return send(out, 400, err("no prompt"))
        val t = begin(r); t.latch.await()
        val png = t.png ?: return send(out, if (t.err == BUSY) 409 else 500, err(t.err ?: "no picture"))
        val info = JSONObject().put("prompt", r.prompt).put("seed", t.seed).put("width", t.w).put("height", t.h).put("sd_model_name", modelName())
        send(out, 200, JSONObject().put("images", JSONArray().put(android.util.Base64.encodeToString(png, android.util.Base64.NO_WRAP)))
            .put("parameters", JSONObject()).put("info", info.toString()).toString())
    }

    private fun generateSse(body: String, out: OutputStream) {
        val r = parse(body) ?: return send(out, 400, err("no prompt"))
        out.write(head(200, "text/event-stream", null).toByteArray(Charsets.ISO_8859_1)); out.flush()
        // the kind is in the data too ("type"): the scripts read only the data lines
        fun event(name: String, o: JSONObject) { o.put("type", name); out.write("event: $name\ndata: $o\n\n".toByteArray(Charsets.UTF_8)); out.flush() }
        val t = begin(r)
        var last = -2
        while (!t.latch.await(700, TimeUnit.MILLISECONDS)) {
            val a = act ?: break; val i = a.stepNow
            // the asker gone (the write fails): the picture is stopped, as Local Dream does
            if (i != last) { last = i; if (runCatching { a.stepsNow.let { n -> val s = (i + 1).coerceAtLeast(0)
                event("progress", JSONObject().put("step", s).put("total_steps", n).put("percent", if (n > 0) s * 100 / n else 0)) } }.isFailure) { interrupt(t); t.latch.await(); return } }
        }
        val raw = t.png?.let { rgb(it) }
        if (raw == null) event("error", JSONObject().put("message", t.err ?: "no picture"))
        else event("complete", JSONObject().put("image", android.util.Base64.encodeToString(raw, android.util.Base64.NO_WRAP)).put("format", "rgb")
            .put("seed", t.seed).put("width", t.w).put("height", t.h).put("generation_time_ms", System.currentTimeMillis() - t.t0))
    }
}
