package dev.kroma.open

import android.graphics.Typeface
import android.text.SpannableStringBuilder
import android.text.Spanned
import android.text.style.BackgroundColorSpan
import android.text.style.ForegroundColorSpan
import android.text.style.RelativeSizeSpan
import android.text.style.StrikethroughSpan
import android.text.style.StyleSpan
import android.text.style.TypefaceSpan
import android.text.style.URLSpan

/** Lightweight Markdown for chat bubbles, plus the <think> and <pic> conventions shared by local and cloud models. */
internal object ChatMarkdown {
    private val PIC = Regex("<pic>([\\s\\S]*?)</pic>", RegexOption.IGNORE_CASE)
    private val DRAW_INTENT = Regex(
        "(帮我画|给我画|请画|画一[张幅个只位条]?|画个|画张|画幅|绘制|画成|生成一?[张幅]|再来一?[张幅]|来一?张图|来一?张画|来张图|\\bdraw\\b|\\bgenerate an? image\\b|\\bpaint\\b)",
        RegexOption.IGNORE_CASE)

    /** Splits a reply into its thinking part and its visible text. An unclosed <think> means everything after it is thinking. */
    fun thinkingAndText(raw: String): Pair<String, String> {
        var s = raw
        val think = StringBuilder()
        while (true) {
            val start = s.indexOf("<think>")
            if (start < 0) break
            val end = s.indexOf("</think>", start)
            if (end < 0) {
                think.append(if (think.isEmpty()) "" else "\n").append(s.substring(start + 7).trim())
                s = s.substring(0, start); break
            }
            think.append(if (think.isEmpty()) "" else "\n").append(s.substring(start + 7, end).trim())
            s = s.substring(0, start) + s.substring(end + 8)
        }
        // A reasoning model may only emit a closing tag.
        val close = s.indexOf("</think>")
        if (close >= 0) s = s.substring(close + 8)
        return think.toString().trim() to s.trim()
    }

    fun extractPics(raw: String): List<String> =
        PIC.findAll(raw).map { it.groupValues[1].trim() }.filter { it.isNotEmpty() }.toList()

    /** Visible text with <pic> blocks removed. While streaming, an unclosed tag (or the start of one) is hidden too. */
    fun stripPics(raw: String, streaming: Boolean = false): String {
        var s = PIC.replace(raw, "")
        val open = s.indexOf("<pic>", ignoreCase = true)
        if (open >= 0) s = s.substring(0, open)
        if (streaming) {
            for (k in minOf(4, s.length) downTo 1) {
                if (s.endsWith("<pic>".take(k), ignoreCase = true)) { s = s.dropLast(k); break }
            }
        }
        return s.trim()
    }

    /** Whether a user line asks for a picture ("画一张…", "帮我画…", "再来一张", "draw …"). Descriptive mentions do not count. */
    fun wantsDraw(input: String): Boolean {
        val s = input.trim()
        if (s.isEmpty()) return false
        if (s.startsWith("这幅画") || s.startsWith("那张画") || s.startsWith("这张画") || s.startsWith("图片里")) return false
        return DRAW_INTENT.containsMatchIn(s)
    }

    fun render(src: String, ink: Int, muted: Int, codeBg: Int, linkColor: Int): CharSequence {
        val out = SpannableStringBuilder()
        val lines = src.replace("\r\n", "\n").split('\n')
        var i = 0
        fun newline() { if (out.isNotEmpty() && out[out.length - 1] != '\n') out.append('\n') }
        while (i < lines.size) {
            val line = lines[i]
            val trimmed = line.trimStart()
            if (trimmed.startsWith("```")) {
                newline()
                val code = StringBuilder()
                i++
                while (i < lines.size && !lines[i].trimStart().startsWith("```")) {
                    if (code.isNotEmpty()) code.append('\n')
                    code.append(lines[i]); i++
                }
                if (i < lines.size) i++
                appendCodeBlock(out, code.toString(), ink, codeBg)
                continue
            }
            if (trimmed.isEmpty()) { out.append('\n'); i++; continue }
            newline()
            when {
                trimmed.startsWith("### ") -> inline(out, trimmed.removePrefix("### "), ink, codeBg, linkColor, bold = true, size = 1.1f)
                trimmed.startsWith("## ") -> inline(out, trimmed.removePrefix("## "), ink, codeBg, linkColor, bold = true, size = 1.2f)
                trimmed.startsWith("# ") -> inline(out, trimmed.removePrefix("# "), ink, codeBg, linkColor, bold = true, size = 1.3f)
                trimmed == "---" || trimmed == "***" -> {
                    val start = out.length; out.append("──────────"); out.setSpan(ForegroundColorSpan(muted), start, out.length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
                }
                trimmed.startsWith("> ") -> {
                    val start = out.length; out.append("▎ "); out.setSpan(ForegroundColorSpan(muted), start, out.length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
                    inline(out, trimmed.removePrefix("> "), muted, codeBg, linkColor)
                }
                trimmed.startsWith("- ") || trimmed.startsWith("* ") || trimmed.startsWith("• ") -> {
                    out.append("•  "); inline(out, trimmed.substring(2), ink, codeBg, linkColor)
                }
                Regex("^\\d+[.)]\\s+").containsMatchIn(trimmed) -> inline(out, trimmed, ink, codeBg, linkColor, boldFirst = true)
                else -> inline(out, line, ink, codeBg, linkColor)
            }
            i++
        }
        return out
    }

    private fun appendCodeBlock(out: SpannableStringBuilder, code: String, ink: Int, codeBg: Int) {
        val start = out.length
        out.append(code.ifEmpty { " " })
        val end = out.length
        out.setSpan(TypefaceSpan("monospace"), start, end, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
        out.setSpan(BackgroundColorSpan(codeBg), start, end, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
        out.setSpan(RelativeSizeSpan(0.92f), start, end, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
        out.setSpan(ForegroundColorSpan(ink), start, end, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
    }

    private fun inline(out: SpannableStringBuilder, s: String, color: Int, codeBg: Int, linkColor: Int,
                       bold: Boolean = false, size: Float = 1f, strike: Boolean = false, italic: Boolean = false, boldFirst: Boolean = false) {
        var i = 0
        var boldOpen = true // ordered-list numbers are bold until the first space
        val plain = StringBuilder()
        fun flush() {
            if (plain.isEmpty()) return
            val start = out.length; out.append(plain.toString()); val end = out.length
            if (bold) out.setSpan(StyleSpan(Typeface.BOLD), start, end, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
            if (italic) out.setSpan(StyleSpan(Typeface.ITALIC), start, end, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
            if (strike) out.setSpan(StrikethroughSpan(), start, end, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
            if (size != 1f) out.setSpan(RelativeSizeSpan(size), start, end, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
            out.setSpan(ForegroundColorSpan(color), start, end, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
            plain.setLength(0)
        }
        while (i < s.length) {
            if (boldFirst && boldOpen && (s[i] == ' ' || s[i] == '.' || s[i] == ')')) {
                boldOpen = false
            }
            when {
                s.startsWith("**", i) || s.startsWith("__", i) -> {
                    val marker = s.substring(i, i + 2); val end = s.indexOf(marker, i + 2)
                    if (end > i + 2) { flush(); inline(out, s.substring(i + 2, end), color, codeBg, linkColor, bold = true, size = size, strike = strike, italic = italic); i = end + 2 }
                    else { plain.append(s[i]); i++ }
                }
                s.startsWith("~~", i) -> {
                    val end = s.indexOf("~~", i + 2)
                    if (end > i + 2) { flush(); inline(out, s.substring(i + 2, end), color, codeBg, linkColor, bold = bold, size = size, strike = true, italic = italic); i = end + 2 }
                    else { plain.append(s[i]); i++ }
                }
                s[i] == '`' -> {
                    val end = s.indexOf('`', i + 1)
                    if (end > i + 1) {
                        flush()
                        val start = out.length; out.append(s.substring(i + 1, end)); val e = out.length
                        out.setSpan(TypefaceSpan("monospace"), start, e, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
                        out.setSpan(BackgroundColorSpan(codeBg), start, e, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
                        i = end + 1
                    } else { plain.append(s[i]); i++ }
                }
                s[i] == '[' -> {
                    val m = Regex("^\\[([^\\]]+)]\\(([^)\\s]+)\\)").find(s.substring(i))
                    if (m != null) {
                        flush()
                        val start = out.length; out.append(m.groupValues[1]); val e = out.length
                        out.setSpan(URLSpan(m.groupValues[2]), start, e, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
                        out.setSpan(ForegroundColorSpan(linkColor), start, e, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
                        i += m.value.length
                    } else { plain.append(s[i]); i++ }
                }
                (s[i] == '*' || s[i] == '_') && i + 1 < s.length && !s[i + 1].isWhitespace() -> {
                    val end = s.indexOf(s[i], i + 1)
                    if (end > i + 1) { flush(); inline(out, s.substring(i + 1, end), color, codeBg, linkColor, bold = bold, size = size, strike = strike, italic = true); i = end + 1 }
                    else { plain.append(s[i]); i++ }
                }
                else -> { plain.append(s[i]); i++ }
            }
        }
        flush()
    }
}

/** Rules for "发送即出图": which draw mode is active and what prompt an automatic picture uses. */
internal object ChatDrawRules {
    const val OFF = "off"; const val PROMPT = "prompt"; const val SMART = "smart"; const val EVERY = "every"
    val modes = listOf(OFF, SMART, PROMPT, EVERY)
    fun modeLabel(mode: String) = when (mode) { PROMPT -> "提示词"; SMART -> "智能"; EVERY -> "每轮"; else -> "关闭" }
    fun valid(mode: String?) = mode in modes

    /** Prompts to draw after a reply, or for a direct-draw input when there is no text model. */
    fun promptsFor(mode: String, userInput: String, replyRaw: String): List<String> {
        if (mode == OFF || mode == PROMPT) return emptyList()
        val tagged = ChatMarkdown.extractPics(replyRaw)
        if (tagged.isNotEmpty()) return tagged
        val reply = ChatMarkdown.stripPics(replyRaw).trim()
        if (mode == EVERY) {
            val merged = when { reply.isNotEmpty() && userInput.isNotBlank() -> "$userInput\n$reply"; reply.isNotEmpty() -> reply; else -> userInput }
            return listOf(merged.take(500))
        }
        if (ChatMarkdown.wantsDraw(userInput)) {
            return listOf(userInput.trim().ifEmpty { reply.take(300) })
        }
        return emptyList()
    }
}
