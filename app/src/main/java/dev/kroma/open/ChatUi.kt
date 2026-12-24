package dev.kroma.open

import android.content.Intent
import android.widget.TextView
import org.json.JSONArray
import org.json.JSONObject
import java.io.File

/** Shared form pieces for the management sheets. */
internal abstract class ChatForm(host: MainActivity) : ChatGlass(host)

internal class ChatRoleUi(host: MainActivity, private val db: ChatHistory, private val onChange: () -> Unit) : ChatForm(host) {
    fun openRoles() {
        val roles = db.roles()
        sheet("角色管理") { d ->
            roles.forEach { r ->
                place(row().apply {
                    place(col().apply {
                        place(label(r.name + if (r.builtin) " · 内置" else "", 16, ink, true))
                        if (r.tags.isNotBlank()) place(label(r.tags, 12, muted), top = 3)
                        if (r.prompt.isNotBlank()) place(label(r.prompt.replace('\n', ' ').take(48), 12, muted), top = 3)
                    }.apply { setOnClickListener { d.dismiss(); editRole(r) } }, 0, wrap, 1f)
                    if (!r.builtin) place(icon(Glyph.TRASH, "删除角色") {
                        sheet("删除角色？") { ask ->
                            place(label("将删除角色「${r.name}」。已绑定它的会话保留记录，但不再有角色设定。", 14, muted), top = 12)
                            place(action("确认删除", true) { db.deleteRole(r.id); onChange(); ask.dismiss(); openRoles() }, top = 14)
                        }
                    }, dp(44), dp(44), gap = 8)
                }.apply { setOnClickListener { d.dismiss(); editRole(r) } }, top = 10)
            }
            place(action("＋ 新建角色", true) { d.dismiss(); editRole(null) }, top = 14)
            place(action("用户人设") { d.dismiss(); openPersonas() }, top = 10)
            place(action("场景设定") { d.dismiss(); openScenes() }, top = 10)
        }
    }

    fun editRole(existing: Role?) {
        var role = existing ?: Role(name = "新角色", prompt = "")
        val original = role
        sheet(if (existing == null) "新建角色" else "编辑角色") { d ->
            val avatarLabel = label(if (role.avatar.isNotBlank() && File(role.avatar).isFile) "头像：已选择（点击更换）" else "选择头像（可选）", 13, muted)
            avatarLabel.setOnClickListener {
                host.chatWindow?.avatarCallback = { uri ->
                    val saved = copyAvatar(uri)
                    if (saved != null) { role = role.copy(avatar = saved); avatarLabel.text = "头像：已选择（点击更换）" }
                }
                val intent = Intent(Intent.ACTION_OPEN_DOCUMENT).apply { addCategory(Intent.CATEGORY_OPENABLE); type = "image/*" }
                runCatching { host.startActivityForResult(intent, ChatScreen.PICK_AVATAR) }.onFailure { host.chatWindow?.avatarCallback = null }
            }
            val name = field("角色名字", role.name)
            val prompt = field("人设提示词（角色如何说话、是什么人）", role.prompt, multiline = true)
            val first = field("开场白（新会话时角色的第一句话）", role.firstMes, multiline = true)
            val tags = field("标签，用逗号分隔", role.tags)
            val examples = field("示例对话（每行一条：用户：… | 角色：…）", examplesToText(role.examples), multiline = true)
            val prefix = field("生图画风前缀（可留空）", role.imgPrefix)
            val negative = field("生图负面词（本地引擎）", role.imgNegative)
            val w = field("默认出图宽（0 = 跟随当前设置）", role.imgW.toString(), numeric = true)
            val h = field("默认出图高（0 = 跟随当前设置）", role.imgH.toString(), numeric = true)
            var target = role.imgTarget.ifBlank { "local" }
            lateinit var targetBtn: TextView
            targetBtn = chip("出图目标：" + targetLabel(target)) {
                target = when (target) { "local" -> "cloud"; "cloud" -> "local"; else -> "local" }
                targetBtn.text = "出图目标：" + targetLabel(target)
            }
            var autoDraw = role.autoDraw
            val autoSwitch = glassSwitch("允许按 <pic> 标签自动画图", autoDraw) { autoDraw = it }
            place(avatarLabel, top = 8)
            place(caption("名字"), top = 10); place(name, top = 6)
            place(caption("人设提示词"), top = 10); place(prompt, top = 6)
            place(caption("开场白"), top = 10); place(first, top = 6)
            place(caption("示例对话"), top = 10); place(examples, top = 6)
            place(caption("标签"), top = 10); place(tags, top = 6)
            place(label("生图配置", 14, muted, true), top = 16)
            place(caption("画风前缀"), top = 10); place(prefix, top = 6)
            place(caption("负面词"), top = 10); place(negative, top = 6)
            place(row().apply {
                place(col().apply { place(caption("宽")); place(w, top = 6) }, 0, wrap, 1f)
                place(col().apply { place(caption("高")); place(h, top = 6) }, 0, wrap, 1f, gap = 8)
            }, top = 10)
            place(targetBtn, top = 12)
            place(autoSwitch, top = 8)
            place(action("保存", true) {
                val nm = name.text.toString().trim().ifBlank { "未命名角色" }
                role = role.copy(
                    name = nm, prompt = prompt.text.toString().trim(),
                    firstMes = first.text.toString().trim(), tags = tags.text.toString().trim(),
                    examples = textToExamples(examples.text.toString()),
                    imgPrefix = prefix.text.toString().trim(), imgNegative = negative.text.toString().trim(),
                    imgW = w.num(0).coerceIn(0, 4096), imgH = h.num(0).coerceIn(0, 4096),
                    imgTarget = target, autoDraw = autoDraw)
                db.saveRole(role); onChange(); d.dismiss(); openRoles()
            }, top = 14)
            if (existing != null && !original.builtin) place(action("删除角色") {
                db.deleteRole(original.id); onChange(); d.dismiss(); openRoles()
            }, top = 8)
            place(label("示例对话格式：每行一条，用 | 分开用户和角色。生图画风前缀会自动拼在自动出图的描述前面。", 12, muted), top = 12)
        }
    }

    private fun copyAvatar(uri: android.net.Uri): String? = runCatching {
        val dir = File(host.filesDir, "chat/avatars").apply { mkdirs() }
        val out = File(dir, "avatar_${System.currentTimeMillis()}.png")
        host.contentResolver.openInputStream(uri)?.use { input -> out.outputStream().use { input.copyTo(it) } }
        check(out.isFile && out.length() > 0)
        out.path
    }.getOrNull()

    fun openPersonas() {
        val list = db.personas()
        sheet("用户人设") { d ->
            if (list.isEmpty()) place(label("还没有人设。设置后，角色对话时会知道你的名字和自设。", 13, muted), top = 10)
            list.forEach { p ->
                place(row().apply {
                    place(col().apply {
                        place(label(p.name.ifBlank { "未命名" } + if (p.isDefault) " · 默认" else "", 15, ink, true))
                        if (p.prompt.isNotBlank()) place(label(p.prompt.replace('\n', ' ').take(52), 12, muted), top = 3)
                    }.apply { setOnClickListener { d.dismiss(); editPersona(p) } }, 0, wrap, 1f)
                    place(icon(Glyph.TRASH, "删除人设") { db.deletePersona(p.id); onChange(); d.dismiss(); openPersonas() }, dp(44), dp(44), gap = 8)
                }.apply { setOnClickListener { d.dismiss(); editPersona(p) } }, top = 10)
            }
            place(action("＋ 新建人设", true) { d.dismiss(); editPersona(null) }, top = 14)
            place(action("返回角色管理") { d.dismiss(); openRoles() }, top = 10)
        }
    }

    private fun editPersona(existing: Persona?) {
        val p = existing ?: Persona()
        sheet(if (existing == null) "新建人设" else "编辑人设") { d ->
            val name = field("你的名字 / 称呼", p.name)
            val prompt = field("自设提示词（例如：我是插画师，喜欢猫）", p.prompt, multiline = true)
            var isDefault = p.isDefault
            val def = glassSwitch("设为默认人设", isDefault) { isDefault = it }
            place(caption("名字"), top = 12); place(name, top = 6)
            place(caption("自设提示词"), top = 10); place(prompt, top = 6)
            place(def, top = 8)
            place(action("保存", true) {
                db.savePersona(p.copy(name = name.text.toString().trim().ifBlank { "我" }, prompt = prompt.text.toString().trim(), isDefault = isDefault))
                onChange(); d.dismiss(); openPersonas()
            }, top = 14)
            place(action("返回") { d.dismiss(); openPersonas() }, top = 8)
        }
    }

    fun openScenes() {
        val list = db.scenes()
        sheet("场景设定") { d ->
            if (list.isEmpty()) place(label("还没有场景。场景条目可以常驻注入，也可以按关键词触发。", 13, muted), top = 10)
            list.forEach { s ->
                place(row().apply {
                    place(col().apply {
                        place(label(s.name.ifBlank { "未命名场景" }, 15, ink, true))
                        place(label(s.entries.replace('\n', ' ').take(52), 12, muted), top = 3)
                    }.apply { setOnClickListener { d.dismiss(); editScene(s) } }, 0, wrap, 1f)
                    place(icon(Glyph.TRASH, "删除场景") { db.deleteScene(s.id); onChange(); d.dismiss(); openScenes() }, dp(44), dp(44), gap = 8)
                }.apply { setOnClickListener { d.dismiss(); editScene(s) } }, top = 10)
            }
            place(action("＋ 新建场景", true) { d.dismiss(); editScene(null) }, top = 14)
            place(action("返回角色管理") { d.dismiss(); openRoles() }, top = 10)
        }
    }

    private fun editScene(existing: Scene?) {
        val s = existing ?: Scene()
        sheet(if (existing == null) "新建场景" else "编辑场景") { d ->
            val name = field("场景名称", s.name)
            val entries = field("每行一条：\n常驻：内容\n关键词1,关键词2：内容", entriesToText(s.entries), multiline = true)
            place(caption("名称"), top = 12); place(name, top = 6)
            place(caption("条目（关键词为空即常驻）"), top = 10); place(entries, top = 6)
            place(action("保存", true) {
                db.saveScene(s.copy(name = name.text.toString().trim().ifBlank { "未命名场景" }, entries = textToEntries(entries.text.toString())))
                onChange(); d.dismiss(); openScenes()
            }, top = 14)
            place(action("返回") { d.dismiss(); openScenes() }, top = 8)
        }
    }

    companion object {
        fun targetLabel(t: String) = when (t) {
            "local" -> "本地"; "cloud" -> "云端"; "role" -> "跟随角色"; else -> t
        }
        fun examplesToText(json: String): String {
            val arr = runCatching { JSONArray(json) }.getOrNull() ?: return ""
            return (0 until arr.length()).mapNotNull { i ->
                val o = arr.optJSONObject(i) ?: return@mapNotNull null
                val u = o.optString("user").trim(); val a = o.optString("assistant").trim()
                if (u.isEmpty() && a.isEmpty()) null else "用户：$u | 角色：$a"
            }.joinToString("\n")
        }
        fun textToExamples(text: String): String {
            val arr = JSONArray()
            for (line in text.lines()) {
                val t = line.trim(); if (t.isEmpty()) continue
                val parts = t.split('|', '｜')
                if (parts.size < 2) continue
                fun clean(x: String, vararg prefix: String): String {
                    var v = x.trim()
                    for (p in prefix) if (v.startsWith(p)) v = v.removePrefix(p).trim()
                    return v
                }
                val u = parts[0].split(':', '：', limit = 2).let { if (it.size > 1) it[1].trim() else clean(parts[0], "用户", "U") }
                val a = parts[1].split(':', '：', limit = 2).let { if (it.size > 1) it[1].trim() else clean(parts[1], "角色", "A") }
                if (u.isNotEmpty() || a.isNotEmpty()) arr.put(JSONObject().put("user", u).put("assistant", a))
            }
            return arr.toString()
        }
        fun entriesToText(json: String): String {
            val arr = runCatching { JSONArray(json) }.getOrNull() ?: return ""
            return (0 until arr.length()).mapNotNull { i ->
                val o = arr.optJSONObject(i) ?: return@mapNotNull null
                val content = o.optString("content").trim(); if (content.isEmpty()) return@mapNotNull null
                val k = o.optJSONArray("keywords") ?: JSONArray()
                val words = (0 until k.length()).map { k.optString(it).trim() }.filter { it.isNotEmpty() }
                (if (words.isEmpty()) "常驻：" else words.joinToString(",") + "：") + content.replace('\n', ' ')
            }.joinToString("\n")
        }
        fun textToEntries(text: String): String {
            val arr = JSONArray()
            for (line in text.lines()) {
                val t = line.trim(); if (t.isEmpty()) continue
                val idx = t.indexOfFirst { it == ':' || it == '：' }
                val left = if (idx > 0) t.substring(0, idx).trim() else ""
                val content = (if (idx > 0) t.substring(idx + 1).trim() else t).trim()
                if (content.isEmpty()) continue
                val keys = JSONArray()
                if (left.isNotEmpty() && left != "常驻" && left != "always") left.split(',', '，', '、').map { it.trim() }.filter { it.isNotEmpty() }.forEach { keys.put(it) }
                arr.put(JSONObject().put("content", content).put("keywords", keys))
            }
            return arr.toString()
        }
    }
}
