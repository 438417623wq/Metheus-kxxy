package dev.kroma.open

import android.util.Base64
import org.json.JSONArray
import org.json.JSONObject
import java.io.BufferedReader
import java.io.File
import java.io.IOException
import java.io.InputStreamReader
import java.net.HttpURLConnection
import java.net.URL

internal class ChatCancelled : Exception("已停止")

internal class ChatHttpException(val code: Int, message: String) : Exception(message)

/** One cancellable HTTP exchange: stop disconnects the socket so a streaming read returns at once. */
internal class ChatCall {
    @Volatile var outputTokens = 0
        private set
    fun usage(n: Int) { if (n > outputTokens) outputTokens = n }
    @Volatile var cancelled = false
        private set
    @Volatile private var conn: HttpURLConnection? = null
    fun cancel() { cancelled = true; runCatching { conn?.disconnect() } }
    fun bind(c: HttpURLConnection) { conn = c; if (cancelled) runCatching { c.disconnect() } }
    fun check() { if (cancelled) throw ChatCancelled() }
}

internal object ChatNet {
    private const val CONNECT = 20000
    private const val READ = 300000

    fun messageFrom(text: String, code: Int = 0): String {
        val t = text.trim()
        val msg = runCatching {
            val parsed: Any = if (t.startsWith("[")) JSONArray(t).optJSONObject(0) ?: JSONObject() else JSONObject(t)
            val o = parsed as JSONObject
            when (val e = o.opt("error")) {
                is JSONObject -> e.optString("message").ifEmpty { e.toString() }
                is String -> e
                else -> o.optString("message").ifEmpty { o.optString("msg") }.ifEmpty { o.optString("detail") }
            }
        }.getOrNull()
        val body = msg?.takeIf { it.isNotBlank() } ?: t
        val clipped = body.take(300)
        return if (code > 0) "HTTP $code：${clipped.ifBlank { "请求失败" }}" else clipped.ifBlank { "请求失败" }
    }

    private fun errorText(c: HttpURLConnection): String {
        val err = runCatching { c.errorStream?.bufferedReader(Charsets.UTF_8)?.use { it.readText() } }.getOrNull()
        if (!err.isNullOrBlank()) return err
        return runCatching { c.inputStream.bufferedReader(Charsets.UTF_8)?.use { it.readText() } }.getOrNull().orEmpty()
    }

    private fun open(url: String, headers: Map<String, String>, call: ChatCall, body: String?, accept: String): HttpURLConnection {
        call.check()
        val c = URL(url).openConnection() as HttpURLConnection
        call.bind(c)
        c.requestMethod = if (body == null) "GET" else "POST"
        c.connectTimeout = CONNECT; c.readTimeout = READ
        c.instanceFollowRedirects = headers.isEmpty(); c.doInput = true
        if (body != null) {
            c.doOutput = true
            c.setRequestProperty("Content-Type", headers.entries.firstOrNull { it.key.equals("Content-Type", true) }?.value ?: "application/json; charset=utf-8")
        }
        headers.forEach { (k, v) -> if (!k.equals("Content-Type", true)) c.setRequestProperty(k, v) }
        c.setRequestProperty("Accept", accept)
        c.setRequestProperty("User-Agent", "Metheus-kxxy")
        if (body != null) {
            val bytes = body.toByteArray(Charsets.UTF_8)
            // Buffered (not streaming) so an early 4xx/5xx still exposes its error body on every JDK/OkHttp version.
            c.outputStream.use { it.write(bytes) }
        }
        call.check()
        return c
    }

    /** Streams an SSE response; [onData] gets each full data payload (or the whole body when the server answers plain JSON). */
    fun sse(url: String, headers: Map<String, String>, body: String, call: ChatCall, onData: (String) -> Unit) {
        val c = open(url, headers, call, body, "text/event-stream, application/json")
        try {
            val code = c.responseCode
            if (code in 300..399) throw ChatHttpException(code, "请填写跳转后的服务地址")
            if (code >= 400) throw ChatHttpException(code, messageFrom(errorText(c), code))
            val type = c.contentType.orEmpty()
            val reader = BufferedReader(InputStreamReader(c.inputStream, Charsets.UTF_8))
            if (!type.contains("event-stream", true)) {
                val all = reader.use { it.readText() }.trim()
                if (all.isNotEmpty()) onData(all)
                return
            }
            val sb = StringBuilder()
            reader.use { r ->
                while (true) {
                    call.check()
                    val line = r.readLine() ?: break
                    if (line.isEmpty()) {
                        if (sb.isNotEmpty()) { onData(sb.toString()); sb.setLength(0) }
                        continue
                    }
                    if (line.startsWith(":")) continue
                    if (line.startsWith("data:")) {
                        if (sb.isNotEmpty()) sb.append('\n')
                        sb.append(line.removePrefix("data:").trimStart())
                    }
                }
            }
            if (sb.isNotEmpty()) onData(sb.toString())
        } catch (e: ChatCancelled) { throw e
        } catch (e: ChatHttpException) { throw e
        } catch (e: Exception) {
            call.check()
            throw if (e is IOException) IOException(e.message ?: "网络连接失败", e) else e
        } finally { runCatching { c.disconnect() } }
    }

    fun json(url: String, headers: Map<String, String>, body: String?, call: ChatCall): String {
        val c = open(url, headers, call, body, "application/json")
        try {
            val code = c.responseCode
            if (code in 300..399) throw ChatHttpException(code, "请填写跳转后的服务地址")
            if (code >= 400) throw ChatHttpException(code, messageFrom(errorText(c), code))
            val text = c.inputStream?.bufferedReader(Charsets.UTF_8)?.use { it.readText() }.orEmpty()
            call.check()
            return text
        } catch (e: ChatCancelled) { throw e
        } catch (e: ChatHttpException) { throw e
        } catch (e: Exception) {
            call.check()
            throw if (e is IOException) IOException(e.message ?: "网络连接失败", e) else e
        } finally { runCatching { c.disconnect() } }
    }

    fun bytes(url: String, headers: Map<String, String>, call: ChatCall): ByteArray {
        val c = open(url, headers, call, null, "*/*")
        try {
            val code = c.responseCode
            if (code in 300..399) throw ChatHttpException(code, "请填写跳转后的服务地址")
            if (code >= 400) throw ChatHttpException(code, messageFrom(errorText(c), code))
            return c.inputStream.use { it.readBytes() }
        } catch (e: ChatCancelled) { throw e
        } catch (e: ChatHttpException) { throw e
        } catch (e: Exception) {
            call.check()
            throw if (e is IOException) IOException(e.message ?: "下载失败", e) else e
        } finally { runCatching { c.disconnect() } }
    }

    fun multipart(url: String, headers: Map<String, String>, fields: Map<String, String>, fileField: String, file: File, call: ChatCall): String {
        val boundary = "----kxxy" + System.nanoTime()
        val c = URL(url).openConnection() as HttpURLConnection
        call.bind(c)
        c.instanceFollowRedirects = false
        c.requestMethod = "POST"; c.doOutput = true; c.doInput = true; c.connectTimeout = CONNECT; c.readTimeout = READ
        c.setRequestProperty("Content-Type", "multipart/form-data; boundary=$boundary")
        headers.forEach { (k, v) -> if (!k.equals("Content-Type", true)) c.setRequestProperty(k, v) }
        c.setRequestProperty("Accept", "application/json")
        c.setRequestProperty("User-Agent", "Metheus-kxxy")
        try {
            call.check()
            c.outputStream.use { out ->
                fun write(s: String) = out.write(s.toByteArray(Charsets.UTF_8))
                for ((k, v) in fields) write("--$boundary\r\nContent-Disposition: form-data; name=\"$k\"\r\n\r\n$v\r\n")
                write("--$boundary\r\nContent-Disposition: form-data; name=\"$fileField\"; filename=\"${file.name}\"\r\nContent-Type: image/png\r\n\r\n")
                file.inputStream().use { it.copyTo(out) }
                write("\r\n--$boundary--\r\n")
            }
            call.check()
            val code = c.responseCode
            if (code in 300..399) throw ChatHttpException(code, "请填写跳转后的服务地址")
            if (code >= 400) throw ChatHttpException(code, messageFrom(errorText(c), code))
            return c.inputStream?.bufferedReader(Charsets.UTF_8)?.use { it.readText() }.orEmpty()
        } catch (e: ChatCancelled) { throw e
        } catch (e: ChatHttpException) { throw e
        } catch (e: Exception) {
            call.check()
            throw if (e is IOException) IOException(e.message ?: "网络连接失败", e) else e
        } finally { runCatching { c.disconnect() } }
    }
}

internal data class CloudImage(val file: File, val w: Int, val h: Int)

/** OpenAI-compatible image generation and reference-image editing. */
internal object ChatCloudImage {

    fun sizeFor(w: Int, h: Int): String {
        if (w <= 0 || h <= 0) return "1024x1024"
        val r = w.toDouble() / h
        return when {
            r >= 1.2 -> "1536x1024"
            r <= 0.83 -> "1024x1536"
            else -> "1024x1024"
        }
    }

    fun generate(conn: Connection, prompt: String, w: Int, h: Int, reference: File?, call: ChatCall, dir: File): CloudImage {
        require(conn.kind == ConnKind.IMAGE) { "不是生图连接" }
        val size = sizeFor(w, h)
        val headers = ChatApi.headers(conn)
        val text = if (reference != null && reference.isFile) {
            val url = ChatApi.url(conn.baseUrl, "images/edits", "v1")
            ChatNet.multipart(url, headers, mapOf("model" to conn.model, "prompt" to prompt, "size" to size, "n" to "1"), "image", reference, call)
        } else {
            val url = ChatApi.url(conn.baseUrl, "images/generations", "v1")
            val body = JSONObject().put("model", conn.model).put("prompt", prompt).put("size", size).put("n", 1).toString()
            ChatNet.json(url, headers, body, call)
        }
        val o = JSONObject(text)
        val arr = o.optJSONArray("data") ?: JSONArray()
        val item = arr.optJSONObject(0) ?: throw IllegalStateException("生图接口没有返回图片")
        if (item.has("error")) throw IllegalStateException(item.optString("error"))
        val bytes: ByteArray = when {
            item.optString("b64_json").isNotEmpty() -> Base64.decode(item.optString("b64_json"), Base64.DEFAULT)
            item.optString("url").isNotEmpty() -> ChatNet.bytes(item.optString("url"), emptyMap(), call)
            else -> throw IllegalStateException("生图接口返回中没有图片数据")
        }
        dir.mkdirs()
        val file = File(dir, "chat_cloud_${System.currentTimeMillis()}.png")
        file.writeBytes(bytes)
        val bounds = android.graphics.BitmapFactory.Options().apply { inJustDecodeBounds = true }
        android.graphics.BitmapFactory.decodeByteArray(bytes, 0, bytes.size, bounds)
        if (bounds.outWidth <= 0 || bounds.outHeight <= 0) {
            file.delete()
            error("服务返回的图片无法读取")
        }
        return CloudImage(file, bounds.outWidth, bounds.outHeight)
    }
}
