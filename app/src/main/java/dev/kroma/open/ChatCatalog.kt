package dev.kroma.open

import org.json.JSONArray
import org.json.JSONObject
import java.net.URI
import java.net.URLEncoder

internal data class RemoteModel(val id: String, val title: String) {
    fun matches(q: String) = id.contains(q, true) || title.contains(q, true)
}

internal object ChatCatalog {
    fun base(value: String): String {
        val raw = value.trim().trimEnd('/')
        val uri = runCatching { URI(raw) }.getOrNull()
        require(uri != null && uri.scheme in listOf("https", "http") && !uri.host.isNullOrBlank() &&
            uri.userInfo == null && uri.query == null && uri.fragment == null && uri.port <= 65535) {
            "请填写完整服务地址，不含密钥或查询参数"
        }
        require(uri.scheme == "https" || uri.host in listOf("127.0.0.1", "localhost")) { "远程服务请使用 HTTPS 地址" }
        return raw.replace(Regex("/(chat/completions|images/generations|images/edits|messages|models)$"), "")
    }

    fun fetch(c: Connection, call: ChatCall): List<RemoteModel> {
        val gemini = c.kind == ConnKind.GEMINI
        val endpoint = ChatApi.url(base(c.baseUrl.ifBlank { ChatApi.defaultBase(c.kind) }), "models", if (gemini) "v1beta" else "v1")
        val headers = ChatApi.headers(c)
        val seen = hashSetOf<String>()
        val items = linkedMapOf<String, RemoteModel>()
        var url = endpoint
        while (true) {
            call.check()
            check(seen.size < 100 && seen.add(url)) { "列表分页异常，请手动填写模型 ID" }
            val text = ChatNet.json(url, headers, null, call)
            val root = if (text.trimStart().startsWith("[")) JSONObject().put("data", JSONArray(text)) else JSONObject(text)
            check(!root.has("error") || root.isNull("error")) { "服务拒绝拉取，请检查地址与密钥" }
            val list = root.optJSONArray(if (gemini) "models" else "data") ?: root.optJSONArray("models")
                ?: error("服务未提供标准模型列表，请手动填写模型 ID")
            for (i in 0 until list.length()) {
                val entry = list.opt(i)
                val obj = entry as? JSONObject
                val methods = obj?.optJSONArray("supportedGenerationMethods")
                if (gemini && methods != null && (0 until methods.length()).none { methods.optString(it) == "generateContent" }) continue
                val value = (entry as? String ?: obj?.opt(if (gemini) "name" else "id") as? String ?: continue).trim()
                val id = if (gemini) value.removePrefix("models/") else value
                if (id.isBlank() || id.length > 512 || id.any { it.isISOControl() }) continue
                val title = (obj?.opt("displayName") as? String ?: obj?.opt("display_name") as? String ?: obj?.opt("name") as? String).orEmpty()
                items.putIfAbsent(id, RemoteModel(id, title.take(160).takeUnless { it == id || it == value }.orEmpty()))
            }
            val token = if (gemini) root.opt("nextPageToken") as? String else if (root.optBoolean("has_more")) {
                (root.opt("last_id") as? String ?: list.optJSONObject(list.length()-1)?.opt("id") as? String)
                    ?.takeIf { it.isNotBlank() } ?: error("服务未返回下一页标识")
            } else null
            if (token.isNullOrBlank()) break
            url = endpoint + (if (gemini) "?pageToken=" else "?after_id=") + URLEncoder.encode(token, "UTF-8")
        }
        call.check()
        return items.values.sortedBy { it.id.lowercase() }
    }

    fun failure(e: Throwable): String = when (e) {
        is ChatHttpException -> when (e.code) {
            401, 403 -> "鉴权失败，请检查密钥与访问权限"
            404, 405 -> "未找到接口，请检查服务地址或手动填写模型 ID"
            429 -> "请求过于频繁或额度不足，请稍后重试"
            in 300..399 -> "请填写跳转后的服务地址"
            else -> "服务请求失败（HTTP "+ e.code +"）"
        }
        is java.net.SocketTimeoutException -> "连接超时，请检查网络后重试"
        is java.io.IOException -> "连接失败，请检查网络、HTTPS 地址与证书"
        is ChatCancelled -> "已取消"
        else -> "未获得可用结果，请检查协议和地址，或手动填写模型 ID"
    }
}
