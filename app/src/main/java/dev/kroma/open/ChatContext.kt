package dev.kroma.open

import org.json.JSONArray
import org.json.JSONObject

/** Builds what is sent to a text model: role, persona, scene entries and examples in the system prompt,
 *  then the recent turns fitted into the connection's context window. */
internal data class ChatTurn(val role: String, val text: String)

internal object ChatContext {
    const val DEFAULT_SYSTEM = "你是小元，一位在手机本地运行的助手。用用户的语言自然地回答。图片记录只有文字描述，不能假装看到了像素。"
    const val DRAW_RULE = "当回复需要配图时，输出 <pic>画面描述</pic>（可多个）；标签内只写独立、完整的画面描述，不要解释标签本身。不需要配图时不要输出该标签。例如：<pic>雨夜旧书店门口，一只橘猫蹲在纸箱上，暖黄灯光</pic>"
    const val IMAGE_NOTE = "对话里的图片以文字描述记录，不能假装看到了像素。"

    /** The most recent user line, used for scene keyword matching. */
    fun lastUser(messages: List<ChatMessage>): String = messages.lastOrNull { it.role == "user" && it.image.isEmpty() }?.text.orEmpty()

    fun sceneText(scene: Scene?, input: String): String {
        if (scene == null || scene.entries.isBlank()) return ""
        val arr = runCatching { JSONArray(scene.entries) }.getOrNull() ?: return ""
        val parts = ArrayList<String>()
        for (i in 0 until arr.length()) {
            val o = arr.optJSONObject(i) ?: continue
            val content = o.optString("content").trim()
            if (content.isEmpty()) continue
            val keys = o.optJSONArray("keywords") ?: JSONArray()
            val words = (0 until keys.length()).map { keys.optString(it).trim() }.filter { it.isNotEmpty() }
            if (words.isEmpty() || words.any { input.contains(it, ignoreCase = true) }) parts.add(content)
        }
        return if (parts.isEmpty()) "" else "场景设定：\n" + parts.joinToString("\n") { "· $it" }
    }

    fun examplesText(role: Role?): String {
        if (role == null || role.examples.isBlank()) return ""
        val arr = runCatching { JSONArray(role.examples) }.getOrNull() ?: return ""
        val sb = StringBuilder()
        for (i in 0 until arr.length()) {
            val o = arr.optJSONObject(i) ?: continue
            val u = o.optString("user").trim(); val a = o.optString("assistant").trim()
            if (u.isEmpty() || a.isEmpty()) continue
            if (sb.isNotEmpty()) sb.append('\n')
            sb.append("用户：").append(u).append('\n').append(role.name.ifBlank { "角色" }).append("：").append(a)
        }
        return if (sb.isEmpty()) "" else "示例对话：\n$sb"
    }

    fun systemPrompt(role: Role?, persona: Persona?, scene: Scene?, input: String, drawMode: String, draw: Boolean = false, markers: ChatMarkers = ChatMarkers()): String {
        val parts = ArrayList<String>()
        parts.add(role?.prompt?.trim().orEmpty().ifEmpty { DEFAULT_SYSTEM })
        if (persona != null && (persona.name.isNotBlank() || persona.prompt.isNotBlank())) {
            val sb = StringBuilder()
            if (persona.name.isNotBlank()) sb.append("用户的名字是「${persona.name}」，回答时可以自然称呼对方。")
            if (persona.prompt.isNotBlank()) { if (sb.isNotEmpty()) sb.append('\n'); sb.append(persona.prompt.trim()) }
            parts.add(sb.toString())
        }
        val sceneText = sceneText(scene, input)
        if (sceneText.isNotEmpty()) parts.add(sceneText)
        val examples = examplesText(role)
        if (examples.isNotEmpty()) parts.add(examples)
        if (draw) parts.add("根据对话上下文和用户最新要求，整理一条独立、具体、可直接交给文生图模型的画面描述。保留主体、场景、风格和修改要求。只输出描述，不要解释，不要加标题。")
        else {
            if (drawMode == ChatDrawRules.PROMPT) markers.rule().takeIf { it.isNotBlank() }?.let { parts.add(it) }
            else if (drawMode != "off") parts.add(DRAW_RULE)
            parts.add(IMAGE_NOTE)
        }
        return parts.joinToString("\n\n")
    }

    /** Turns the persisted conversation into user/assistant pairs; image turns become "已绘制：描述". */
    fun turns(messages: List<ChatMessage>): List<ChatTurn> {
        val out = ArrayList<ChatTurn>()
        for (m in messages) {
            val role = when (m.role) { "user" -> "user"; "assistant" -> "assistant"; else -> continue }
            val text = if (m.role == "assistant" && m.image.isNotEmpty()) "已绘制：" + m.text else ChatInline.context(m)
            if (text.isBlank()) continue
            if (out.isNotEmpty() && out.last().role == role) {
                out[out.size - 1] = ChatTurn(role, out.last().text + "\n" + text)
            } else out.add(ChatTurn(role, text))
        }
        return out
    }

    /** Keeps the newest turns that fit; never starts with an assistant turn. */
    fun fit(turns: List<ChatTurn>, system: String, input: String, budgetChars: Int): List<ChatTurn> {
        var remain = budgetChars - system.length - input.length
        if (remain < 0) remain = 0
        val kept = ArrayDeque<ChatTurn>()
        for (i in turns.indices.reversed()) {
            val t = turns[i]
            val cost = t.text.length + 4
            if (cost > remain) break
            kept.addFirst(t); remain -= cost
        }
        while (kept.isNotEmpty() && kept.first().role != "user") kept.removeFirst()
        return kept.toList()
    }

    fun budgetChars(conn: Connection, ctxOverride: Int = 0): Int {
        val window = if (ctxOverride > 0) ctxOverride else conn.ctxWindow
        val usable = (window - conn.maxTokens).coerceAtLeast(512)
        return usable * 2
    }

    /** For a cloud request: system prompt plus kept history plus the new input. */
    fun cloudHistory(messagesBefore: List<ChatMessage>, system: String, input: String, conn: Connection, ctxOverride: Int = 0): List<ChatTurn> =
        fit(turns(messagesBefore), system, input, budgetChars(conn, ctxOverride))
}
