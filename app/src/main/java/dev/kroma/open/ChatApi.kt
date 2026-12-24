package dev.kroma.open

import org.json.JSONArray
import org.json.JSONObject

/** Streaming chat adapters for OpenAI-compatible gateways, Gemini and Claude. */
internal object ChatApi {
    fun defaultBase(kind: String) = when (kind) {
        ConnKind.OPENAI, ConnKind.IMAGE -> "https://api.openai.com"
        ConnKind.GEMINI -> "https://generativelanguage.googleapis.com"
        ConnKind.CLAUDE -> "https://api.anthropic.com"
        else -> ""
    }

    /** Joins a base URL with an endpoint, adding the usual version segment when the base has none. */
    fun url(base: String, path: String, version: String = "v1"): String {
        var b = base.trim().trimEnd('/')
        if (b.isEmpty()) b = "https://api.openai.com"
        if (b.endsWith("/$path")) return b
        val last = b.substringAfterLast('/')
        val hasVersion = Regex("^v\\d+[a-z0-9]*$").matches(last) || Regex("/v\\d+[a-z0-9]*(/|$)").containsMatchIn(b)
        return if (hasVersion) "$b/$path" else "$b/$version/$path"
    }

    fun headers(conn: Connection): Map<String, String> {
        val h = LinkedHashMap<String, String>()
        h["Content-Type"] = "application/json; charset=utf-8"
        when (conn.kind) {
            ConnKind.OPENAI, ConnKind.IMAGE -> if (conn.apiKey.isNotBlank()) h["Authorization"] = "Bearer ${conn.apiKey}"
            ConnKind.GEMINI -> if (conn.apiKey.isNotBlank()) h["x-goog-api-key"] = conn.apiKey
            ConnKind.CLAUDE -> {
                if (conn.apiKey.isNotBlank()) h["x-api-key"] = conn.apiKey
                h["anthropic-version"] = "2023-06-01"
            }
        }
        if (conn.headers.isNotBlank()) runCatching {
            val o = JSONObject(conn.headers)
            for (k in o.keys()) { val v = o.optString(k); if (k.isNotBlank() && v.isNotBlank()) h[k] = v }
        }
        return h
    }

    private fun str(o: JSONObject, key: String): String = o.opt(key) as? String ?: ""

    private fun contentOf(v: Any?): String = when (v) {
        is String -> v
        is JSONArray -> buildString {
            for (i in 0 until v.length()) {
                val p = v.optJSONObject(i)
                if (p != null) append(str(p, "text")) else append(v.optString(i))
            }
        }
        else -> ""
    }

    fun stream(conn: Connection, system: String, history: List<ChatTurn>, input: String, temperature: Double, maxTokens: Int,
               call: ChatCall, onDelta: (thinking: String, text: String) -> Unit): String {
        require(conn.model.isNotBlank()) { "请先填写模型名" }
        return when (conn.kind) {
            ConnKind.OPENAI -> openai(conn, system, history, input, temperature, maxTokens, call, onDelta)
            ConnKind.GEMINI -> gemini(conn, system, history, input, temperature, maxTokens, call, onDelta)
            ConnKind.CLAUDE -> claude(conn, system, history, input, temperature, maxTokens, call, onDelta)
            else -> throw IllegalArgumentException("不支持的对话连接类型：${conn.kind}")
        }
    }

    private fun openai(conn: Connection, system: String, history: List<ChatTurn>, input: String, temperature: Double,
                       maxTokens: Int, call: ChatCall, emit: (String, String) -> Unit): String {
        val url = url(conn.baseUrl.ifBlank { defaultBase(conn.kind) }, "chat/completions", "v1")
        val messages = JSONArray()
        if (system.isNotBlank()) messages.put(JSONObject().put("role", "system").put("content", system))
        for (t in history) messages.put(JSONObject().put("role", t.role).put("content", t.text))
        messages.put(JSONObject().put("role", "user").put("content", input))
        val body = JSONObject().put("model", conn.model).put("messages", messages).put("stream", true)
            .put("temperature", temperature)
        if (conn.baseUrl.isBlank() || conn.baseUrl.trimEnd('/') == defaultBase(conn.kind))
            body.put("stream_options", JSONObject().put("include_usage",true))
        if (maxTokens > 0) body.put("max_tokens", maxTokens)
        val full = StringBuilder()
        ChatNet.sse(url, headers(conn), body.toString(), call) { data ->
            val payload = data.trim()
            if (payload.isEmpty() || payload == "[DONE]") return@sse
            val chunk = runCatching { JSONObject(payload) }.getOrNull() ?: return@sse
            val err = chunk.opt("error")
            if (err is JSONObject) throw IllegalStateException(str(err, "message").ifEmpty { err.toString() })
            if (err is String && err.isNotBlank()) throw IllegalStateException(err)
            call.usage(chunk.optJSONObject("usage")?.optInt("completion_tokens") ?: 0)
            val choices = chunk.optJSONArray("choices") ?: return@sse
            val c0 = choices.optJSONObject(0) ?: return@sse
            val src = c0.optJSONObject("delta") ?: c0.optJSONObject("message")
            if (src != null) {
                val reasoning = str(src, "reasoning_content").ifEmpty { str(src, "reasoning") }
                if (reasoning.isNotEmpty()) emit(reasoning, "")
                val content = contentOf(src.opt("content"))
                if (content.isNotEmpty()) { full.append(content); emit("", content) }
            } else {
                val text = str(c0, "text")
                if (text.isNotEmpty()) { full.append(text); emit("", text) }
            }
        }
        return full.toString()
    }

    private fun gemini(conn: Connection, system: String, history: List<ChatTurn>, input: String, temperature: Double,
                       maxTokens: Int, call: ChatCall, emit: (String, String) -> Unit): String {
        val base = conn.baseUrl.trim().trimEnd('/').ifEmpty { defaultBase(conn.kind) }
        val prefix = if (Regex("/v\\d+[a-z0-9]*$").containsMatchIn(base)) base else "$base/v1beta"
        val model = conn.model.trim().removePrefix("models/")
        val url = "$prefix/models/$model:streamGenerateContent?alt=sse"
        val contents = JSONArray()
        for (t in history) contents.put(JSONObject().put("role", if (t.role == "assistant") "model" else "user")
            .put("parts", JSONArray().put(JSONObject().put("text", t.text))))
        contents.put(JSONObject().put("role", "user").put("parts", JSONArray().put(JSONObject().put("text", input))))
        val body = JSONObject().put("contents", contents)
        if (system.isNotBlank()) body.put("system_instruction", JSONObject().put("parts", JSONArray().put(JSONObject().put("text", system))))
        body.put("generationConfig", JSONObject().apply {
            put("temperature", temperature)
            if (maxTokens > 0) put("maxOutputTokens", maxTokens)
        })
        val full = StringBuilder()
        fun parse(text: String) {
            val node: Any = if (text.trim().startsWith("[")) JSONArray(text) else JSONObject(text)
            val chunks: List<JSONObject?> = if (node is JSONArray) (0 until node.length()).map { node.optJSONObject(it) } else listOf(node as JSONObject)
            for (chunk in chunks) {
                chunk ?: continue
                (chunk.opt("error") as? JSONObject)?.let { throw IllegalStateException(str(it, "message").ifEmpty { it.toString() }) }
                call.usage(chunk.optJSONObject("usageMetadata")?.optInt("candidatesTokenCount") ?: 0)
                val block = chunk.optJSONObject("promptFeedback")?.optString("blockReason").orEmpty()
                if (block.isNotEmpty()) throw IllegalStateException("请求被拦截：$block")
                val cand = chunk.optJSONArray("candidates")?.optJSONObject(0) ?: continue
                val parts = cand.optJSONObject("content")?.optJSONArray("parts") ?: continue
                for (i in 0 until parts.length()) {
                    val p = parts.optJSONObject(i) ?: continue
                    val t = str(p, "text")
                    if (t.isEmpty()) continue
                    if (p.optBoolean("thought", false)) emit(t, "") else { full.append(t); emit("", t) }
                }
            }
        }
        ChatNet.sse(url, headers(conn), body.toString(), call) { data -> parse(data) }
        return full.toString()
    }

    private fun claude(conn: Connection, system: String, history: List<ChatTurn>, input: String, temperature: Double,
                       maxTokens: Int, call: ChatCall, emit: (String, String) -> Unit): String {
        val url = url(conn.baseUrl.ifBlank { defaultBase(conn.kind) }, "messages", "v1")
        val messages = JSONArray()
        for (t in history) messages.put(JSONObject().put("role", t.role).put("content", t.text))
        messages.put(JSONObject().put("role", "user").put("content", input))
        val body = JSONObject().put("model", conn.model).put("max_tokens", if (maxTokens > 0) maxTokens else 1536)
            .put("messages", messages).put("stream", true).put("temperature", temperature)
        if (system.isNotBlank()) body.put("system", system)
        val full = StringBuilder()
        fun parseContent(content: JSONArray) {
            for (i in 0 until content.length()) {
                val b = content.optJSONObject(i) ?: continue
                when (b.optString("type")) {
                    "text" -> { val t = str(b, "text"); if (t.isNotEmpty()) { full.append(t); emit("", t) } }
                    "thinking" -> { val t = str(b, "thinking"); if (t.isNotEmpty()) emit(t, "") }
                }
            }
        }
        ChatNet.sse(url, headers(conn), body.toString(), call) { data ->
            val payload = data.trim()
            if (payload.isEmpty()) return@sse
            val o = runCatching { JSONObject(payload) }.getOrNull() ?: return@sse
            call.usage(o.optJSONObject("usage")?.optInt("output_tokens") ?: 0)
            when (o.optString("type")) {
                "content_block_delta" -> {
                    val d = o.optJSONObject("delta") ?: return@sse
                    when (d.optString("type")) {
                        "text_delta" -> { val t = str(d, "text"); if (t.isNotEmpty()) { full.append(t); emit("", t) } }
                        "thinking_delta" -> { val t = str(d, "thinking"); if (t.isNotEmpty()) emit(t, "") }
                    }
                }
                "content_block_start" -> o.optJSONObject("content_block")?.let { b ->
                    val t = when (b.optString("type")) { "text" -> str(b, "text"); "thinking" -> str(b, "thinking"); else -> "" }
                    if (t.isNotEmpty()) { full.append(t); emit("", t) }
                }
                "error" -> throw IllegalStateException(o.optJSONObject("error")?.optString("message") ?: "Claude 返回错误")
                "message" -> {
                    val content = o.optJSONObject("message")?.optJSONArray("content") ?: o.optJSONArray("content")
                    if (content != null && content.length() > 0) parseContent(content)
                }
            }
        }
        return full.toString()
    }

    /** A tiny request that proves the key, base URL and model work. */
    fun test(conn: Connection, call: ChatCall = ChatCall()): String {
        if (ConnKind.isImage(conn.kind)) {
            val models = ChatCatalog.fetch(conn, call)
            return if (models.any { it.id == conn.model }) "已列出该模型，未测试出图" else "列表未包含该模型，未测试出图"
        }
        val reply = stream(conn, "这是一次连接测试，请只回复：好", emptyList(), "你好", 0.0, 24, call) { _, _ -> }
        check(reply.isNotBlank()) { "模型未返回文字" }
        return "连接成功 · ${conn.model}" + if (reply.isNotBlank()) " · 回复：${reply.take(30)}" else ""
    }
}
