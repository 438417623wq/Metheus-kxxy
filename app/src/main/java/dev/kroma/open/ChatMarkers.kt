package dev.kroma.open

import org.json.JSONArray
import org.json.JSONObject
import java.util.Locale

/** Delimiters are literals, including when both ends are identical. Never evaluate user patterns. */
internal data class ChatMarkers(
    val open: String = "<local_img>", val close: String = "</local_img>",
    val mine: Boolean = true, val assistant: Boolean = true, val inject: Boolean = true,
    val confirm: Boolean = false, val optimize: Boolean = false, val hide: Boolean = true,
    val limit: Int = 3, val dedup: Boolean = true, val instruction: String = presets.first().second
) {
    companion object {
        const val KEY = "chat_prompt_markers_v1"
        private const val FORMAT = "在正文需要配图的位置写 {{开始标记}}完整画面描述{{结束标记}}。描述主体、环境、构图、光影和风格。标签外继续正常对话，不要解释格式或用代码块包裹。"
        val presets = listOf(
            "严格模式" to "仅当用户明确要求画图或配图时才输出配图标记。讨论生图、询问参数和普通聊天不要配图。$FORMAT",
            "智能配图" to "根据对话内容自行判断是否需要配图。只有图片能帮助理解时才配图。$FORMAT",
            "沉浸式配图" to "讲故事或角色扮演时，在关键场景和情节转折处插入插画，保持人物形象与画风一致。$FORMAT"
        )
        fun read(raw: String?): ChatMarkers = runCatching {
            val o = JSONObject(raw ?: "{}")
            val d = ChatMarkers()
            d.copy(open=o.optString("open",d.open), close=o.optString("close",d.close),
                mine=o.optBoolean("mine",true), assistant=o.optBoolean("assistant",true), inject=o.optBoolean("inject",true),
                confirm=o.optBoolean("confirm"), optimize=o.optBoolean("optimize"), hide=o.optBoolean("hide",true),
                limit=o.optInt("limit",3).coerceIn(1,9), dedup=o.optBoolean("dedup",true), instruction=o.optString("instruction",d.instruction))
                .also { require(it.valid()) }
        }.getOrElse { ChatMarkers() }
    }
    fun encode() = JSONObject().put("open",open).put("close",close).put("mine",mine).put("assistant",assistant)
        .put("inject",inject).put("confirm",confirm).put("optimize",optimize).put("hide",hide).put("limit",limit)
        .put("dedup",dedup).put("instruction",instruction).toString()
    fun valid() = listOf(open,close).all { it.isNotBlank() && it.length <= 64 && '\n' !in it && '\r' !in it }
    fun rule(): String {
        if (!assistant || !inject) return ""
        val src = instruction.trim().ifEmpty { presets.first().second }
        val format = if ("{{开始标记}}" in src && "{{结束标记}}" in src) src else src + "\n" + FORMAT
        return Regex("\\{\\{(开始|结束)标记}}").replace(format) { if (it.groupValues[1] == "开始") open else close } + "\n每次至多配 $limit 张图。"
    }
    data class Hit(val start: Int, val end: Int, val prompt: String)
    data class Match(val hits: List<Hit>, val pending: Int, val skipped: Int, val ignored: List<Hit> = emptyList()) {
        private fun spans() = if (ignored.isEmpty()) hits else (hits + ignored).sortedBy { it.start }
        fun visible(raw: String, streaming: Boolean = false): String = buildString {
            var p = 0
            for (hit in spans()) { append(raw,p,hit.start); p = hit.end }
            append(raw,p,if (streaming && pending >= p) pending else raw.length)
        }.trim()
        fun positions() = spans().mapIndexedNotNull { i,hit -> i.takeIf { hit.prompt.isNotEmpty() } }
        fun slots() = JSONArray().apply {
            for (hit in spans()) {
                val data=JSONObject().put("from",hit.start).put("to",hit.end)
                if (hit.prompt.isEmpty()) data.put("removed",true) else data.put("prompt",hit.prompt)
                put(data)
            }
        }
    }
    fun parse(raw: String): Match {
        if (!valid()) return Match(emptyList(),-1,0)
        val hits = mutableListOf<Hit>()
        val seen = hashSetOf<String>()
        val ignored = mutableListOf<Hit>()
        var i = 0; var start = -1; var skipped = 0
        while (i < raw.length) {
            val fence = when {
                raw.startsWith("```",i) -> "```"
                raw.startsWith("~~~",i) -> "~~~"
                raw[i] == '`' && !open.startsWith('`') -> "`"
                else -> null
            }
            if (fence != null) {
                start = -1
                val end = raw.indexOf(fence,i+fence.length)
                if (end < 0) return Match(hits,-1,skipped,ignored)
                i = end + fence.length; continue
            }
            if (start >= 0 && raw.startsWith(close,i)) {
                val text = raw.substring(start+open.length,i).trim()
                i += close.length
                if (text.isNotBlank()) {
                    if (hits.size >= limit || dedup && !seen.add(text)) {
                        skipped++
                        if (ignored.size < 256) ignored.add(Hit(start,i,""))
                    }
                    else hits.add(Hit(start,i,text))
                }
                start = -1
            } else if (raw.startsWith(open,i)) {
                start = i; i += open.length
            } else i++
        }
        if (start < 0) {
            val last = hits.lastOrNull()?.end ?: 0
            for (k in minOf(open.length-1,raw.length-last) downTo 1) {
                if (raw.endsWith(open.take(k))) { start = raw.length-k; break }
            }
        }
        return Match(hits,start,skipped,ignored)
    }
}

/** Inline positions and resolved filenames belong to the saved variant, never to the current settings. */
internal object ChatInline {
    fun active(meta: JSONObject): JSONObject = meta.optJSONArray("variants")?.optJSONObject(meta.optInt("active")) ?: meta
    fun text(raw: String, data: JSONObject): String {
        val slots = data.optJSONArray("slots") ?: return raw
        if (!data.optBoolean("hide")) return raw
        return buildString {
            var p = 0
            for (i in 0 until slots.length()) {
                val slot = slots.getJSONObject(i)
                val a = slot.optInt("from"); val b = slot.optInt("to")
                if (a !in p..raw.length || b !in a..raw.length) continue
                append(raw,p,a); p = b
            }
            append(raw,p,raw.length)
        }.trim()
    }
    fun context(m: ChatMessage): String {
        if (!m.meta.contains("\"slots\"")) return m.text
        val data = active(ChatHistory.metaOf(m))
        val slots = data.optJSONArray("slots") ?: return m.text
        val body = text(m.text,data)
        return buildList {
            if (body.isNotBlank()) add(body)
            for (i in 0 until slots.length()) {
                val s = slots.getJSONObject(i)
                if (!s.optBoolean("removed")) add((if (s.has("file")) "已绘制：" else "画面描述：") + s.optString("prompt"))
            }
        }.joinToString("\n")
    }
}

internal class ReplyMeter(private val start: Long) {
    private var first = -1L
    fun received(now: Long) { if (first < 0) first = now }
    fun format(text: String, now: Long, tokens: Int = 0, decodeSpeed: Double = 0.0): String {
        val total = (now-start).coerceAtLeast(1)
        val sec = total / 1000.0
        val speed = when {
            decodeSpeed > 0 -> decodeSpeed
            tokens > 1 && first >= 0 && now > first -> (tokens-1)*1000.0/(now-first)
            tokens > 0 -> tokens/sec
            else -> 0.0
        }
        fun num(v: Double) = String.format(Locale.ROOT,"%.1f",v)
        return listOfNotNull(num(text.codePointCount(0,text.length)/sec)+" 字/秒",
            if (speed > 0) num(speed)+" tok/s" else null, "用时 "+num(sec)+" 秒").joinToString("  ·  ")
    }
}
