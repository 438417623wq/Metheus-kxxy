package dev.kroma.open

import android.content.ContentValues
import android.content.Context
import android.database.sqlite.SQLiteDatabase
import android.database.sqlite.SQLiteOpenHelper
import org.json.JSONObject
import java.util.UUID

internal data class ChatMessage(val role: String, val text: String, val image: String = "", val details: String = "",
                                val time: Long = System.currentTimeMillis(), val meta: String = "", val id: Long = 0L)

internal data class Room(
    val id: String, val title: String, val time: Long,
    val roleId: String = "", val personaId: String = "", val sceneId: String = "",
    val connId: String = "", val imageTarget: String = "role", val drawMode: String = "off",
    val confirmDraw: Boolean = false, val temp: Double? = null, val ctxOverride: Int = 0
)

internal data class Role(
    val id: String = "", val name: String = "小元", val avatar: String = "", val prompt: String = "",
    val firstMes: String = "", val examples: String = "[]", val tags: String = "",
    val imgPrefix: String = "", val imgNegative: String = "", val imgW: Int = 0, val imgH: Int = 0,
    val imgTarget: String = "", val autoDraw: Boolean = false, val sceneId: String = "",
    val builtin: Boolean = false, val created: Long = 0, val updated: Long = 0
)

internal data class Persona(val id: String = "", val name: String = "", val avatar: String = "",
                            val prompt: String = "", val isDefault: Boolean = false, val created: Long = 0)

internal data class Scene(val id: String = "", val name: String = "", val entries: String = "[]",
                         val created: Long = 0, val updated: Long = 0)

internal data class Connection(
    val id: String = "", val kind: String = ConnKind.OPENAI, val name: String = "", val baseUrl: String = "",
    val apiKey: String = "", val model: String = "", val ctxWindow: Int = 8192, val maxTokens: Int = 1536,
    val temperature: Double = 0.8, val topP: Double = 1.0, val headers: String = "", val enabled: Boolean = true,
    val created: Long = 0, val updated: Long = 0
)

internal object ConnKind {
    const val OPENAI = "openai"
    const val GEMINI = "gemini"
    const val CLAUDE = "claude"
    const val IMAGE = "openai_image"
    fun label(kind: String) = when (kind) {
        OPENAI -> "OpenAI 兼容"
        GEMINI -> "Gemini"
        CLAUDE -> "Claude"
        IMAGE -> "OpenAI 兼容生图"
        else -> kind
    }
    fun isImage(kind: String) = kind == IMAGE
    fun isChat(kind: String) = kind == OPENAI || kind == GEMINI || kind == CLAUDE
}

/** An empty conversation needs no database row. The original PNG stays under the app's picture retention policy. */
internal class ChatHistory(ctx: Context, private val secret: javax.crypto.SecretKey? = null) : SQLiteOpenHelper(ctx.applicationContext, "chat.db", null, 2) {
    override fun onCreate(db: SQLiteDatabase) {
        db.execSQL("CREATE TABLE turns (id INTEGER PRIMARY KEY, room TEXT NOT NULL, role TEXT NOT NULL, body TEXT NOT NULL, image TEXT NOT NULL, details TEXT NOT NULL, created INTEGER NOT NULL, meta TEXT NOT NULL DEFAULT '{}')")
        db.execSQL("CREATE INDEX by_room ON turns(room,id)")
        createExtra(db)
        seed(db)
    }
    override fun onUpgrade(db: SQLiteDatabase, oldVersion: Int, newVersion: Int) {
        if (oldVersion < 2) {
            if (db.rawQuery("SELECT * FROM turns LIMIT 0", null).use { it.getColumnIndex("meta") < 0 }) {
                db.execSQL("ALTER TABLE turns ADD COLUMN meta TEXT NOT NULL DEFAULT '{}'")
            }
            createExtra(db)
            migrateLegacyRooms(db)
            seed(db)
        }
    }
    private fun createExtra(db: SQLiteDatabase) {
        db.execSQL("CREATE TABLE IF NOT EXISTS rooms (id TEXT PRIMARY KEY, title TEXT NOT NULL, role_id TEXT NOT NULL DEFAULT '', persona_id TEXT NOT NULL DEFAULT '', scene_id TEXT NOT NULL DEFAULT '', conn_id TEXT NOT NULL DEFAULT '', image_target TEXT NOT NULL DEFAULT 'role', draw_mode TEXT NOT NULL DEFAULT 'off', confirm_draw INTEGER NOT NULL DEFAULT 0, temp REAL, ctx_override INTEGER NOT NULL DEFAULT 0, created INTEGER NOT NULL, updated INTEGER NOT NULL)")
        db.execSQL("CREATE TABLE IF NOT EXISTS roles (id TEXT PRIMARY KEY, name TEXT NOT NULL, avatar TEXT NOT NULL DEFAULT '', prompt TEXT NOT NULL DEFAULT '', first_mes TEXT NOT NULL DEFAULT '', examples TEXT NOT NULL DEFAULT '[]', tags TEXT NOT NULL DEFAULT '', img_prefix TEXT NOT NULL DEFAULT '', img_negative TEXT NOT NULL DEFAULT '', img_w INTEGER NOT NULL DEFAULT 0, img_h INTEGER NOT NULL DEFAULT 0, img_target TEXT NOT NULL DEFAULT '', auto_draw INTEGER NOT NULL DEFAULT 0, scene_id TEXT NOT NULL DEFAULT '', builtin INTEGER NOT NULL DEFAULT 0, created INTEGER NOT NULL, updated INTEGER NOT NULL)")
        db.execSQL("CREATE TABLE IF NOT EXISTS personas (id TEXT PRIMARY KEY, name TEXT NOT NULL, avatar TEXT NOT NULL DEFAULT '', prompt TEXT NOT NULL DEFAULT '', is_default INTEGER NOT NULL DEFAULT 0, created INTEGER NOT NULL)")
        db.execSQL("CREATE TABLE IF NOT EXISTS scenes (id TEXT PRIMARY KEY, name TEXT NOT NULL, entries TEXT NOT NULL DEFAULT '[]', created INTEGER NOT NULL, updated INTEGER NOT NULL)")
        db.execSQL("CREATE TABLE IF NOT EXISTS connections (id TEXT PRIMARY KEY, kind TEXT NOT NULL, name TEXT NOT NULL, base_url TEXT NOT NULL DEFAULT '', api_key_enc TEXT NOT NULL DEFAULT '', model TEXT NOT NULL DEFAULT '', ctx_window INTEGER NOT NULL DEFAULT 8192, max_tokens INTEGER NOT NULL DEFAULT 1536, temperature REAL NOT NULL DEFAULT 0.8, top_p REAL NOT NULL DEFAULT 1.0, headers TEXT NOT NULL DEFAULT '', enabled INTEGER NOT NULL DEFAULT 1, created INTEGER NOT NULL, updated INTEGER NOT NULL)")
        db.execSQL("CREATE TABLE IF NOT EXISTS kv (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
    }
    private fun migrateLegacyRooms(db: SQLiteDatabase) {
        db.rawQuery("SELECT room,min(id),max(created) FROM turns GROUP BY room", null).use { c ->
            while (c.moveToNext()) {
                val id = c.getString(0); val time = c.getLong(2)
                val title = db.rawQuery("SELECT body FROM turns WHERE id=?", arrayOf(c.getLong(1).toString())).use { t ->
                    if (t.moveToFirst()) t.getString(0).replace('\n', ' ').take(36) else ""
                }.ifBlank { "新对话" }
                db.execSQL("INSERT OR IGNORE INTO rooms (id,title,role_id,created,updated) VALUES (?,?,?,?,?)",
                    arrayOf<Any>(id, title, "", time, time))
            }
        }
    }
    private fun seed(db: SQLiteDatabase) {
        val now = System.currentTimeMillis()
        db.execSQL("INSERT OR IGNORE INTO roles (id,name,avatar,prompt,first_mes,examples,tags,img_prefix,img_negative,img_w,img_h,img_target,auto_draw,scene_id,builtin,created,updated) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            arrayOf<Any>(BUILTIN_ROLE, "小元", "", ChatContext.DEFAULT_SYSTEM, "", "[]", "", "", "", 0, 0, "", 0, "", 1, now, now))
    }

    // ------------------------------------------------------------------ turns
    fun add(room: String, m: ChatMessage): Long {
        val db = writableDatabase
        val exists = db.rawQuery("SELECT 1 FROM rooms WHERE id=?", arrayOf(room)).use { it.moveToFirst() }
        val now = System.currentTimeMillis()
        if (!exists) {
            db.execSQL("INSERT INTO rooms (id,title,role_id,created,updated) VALUES (?,?,?,?,?)",
                arrayOf<Any>(room, titleOf(m), "", m.time, now))
        } else {
            db.execSQL("UPDATE rooms SET updated=?, title=CASE WHEN title='' OR title='新对话' THEN ? ELSE title END WHERE id=?",
                arrayOf<Any>(now, titleOf(m), room))
        }
        return db.insertOrThrow("turns", null, ContentValues().apply {
            put("room", room); put("role", m.role); put("body", m.text); put("image", m.image)
            put("details", m.details); put("created", m.time); put("meta", m.meta)
        })
    }
    private fun titleOf(m: ChatMessage): String = m.text.replace('\n', ' ').trim().take(36).ifBlank { if (m.image.isNotEmpty()) "图片" else "新对话" }
    fun updateMessage(id: Long, text: String, meta: String) {
        writableDatabase.execSQL("UPDATE turns SET body=?, meta=? WHERE id=?", arrayOf<Any>(text, meta, id))
    }
    fun deleteMessage(id: Long) { writableDatabase.delete("turns", "id=?", arrayOf(id.toString())) }
    fun messageIds(room: String): Set<Long> = readableDatabase.rawQuery(
        "SELECT id FROM turns WHERE room=?", arrayOf(room)).use { c ->
        buildSet { while (c.moveToNext()) add(c.getLong(0)) }
    }

    private fun transaction(change: SQLiteDatabase.() -> Unit) {
        val db = writableDatabase
        db.beginTransaction()
        try {
            db.change()
            db.setTransactionSuccessful()
        } finally { db.endTransaction() }
    }

    // Keep the room's settings. Only replace an automatic title derived from a deleted turn.
    fun deleteMessages(room: String, ids: Set<Long>) = transaction {
        fun first() = rawQuery("SELECT id,body,image FROM turns WHERE room=? ORDER BY id LIMIT 1", arrayOf(room)).use { c ->
            if (c.moveToFirst()) c.getLong(0) to titleOf(ChatMessage("", c.getString(1), c.getString(2))) else null
        }
        val old = first()
        for (part in ids.chunked(500)) {
            val marks = part.joinToString(",") { "?" }
            delete("turns", "room=? AND id IN ($marks)", arrayOf(room, *part.map { it.toString() }.toTypedArray()))
        }
        if (old != null && old.first in ids) {
            val remaining = first()
            if (remaining == null) execSQL("UPDATE rooms SET title='新对话' WHERE id=?", arrayOf(room))
            else execSQL("UPDATE rooms SET title=? WHERE id=? AND title=?", arrayOf(remaining.second,room,old.second))
        }
    }
    fun branch(source: Room, original: ChatMessage, input: String, answer: ChatMessage?, inputMeta: String = ""): Room {
        val db = writableDatabase
        db.beginTransaction()
        try {
            val next = source.copy(id = newRoom(), title = "分支 · " + input.replace('\n', ' ').take(32), time = System.currentTimeMillis())
            saveRoom(next)
            db.execSQL("INSERT INTO turns(room,role,body,image,details,created,meta) SELECT ?,role,body,image,details,created,meta FROM turns WHERE room=? AND id<? ORDER BY id",
                arrayOf<Any>(next.id, source.id, original.id))
            add(next.id, original.copy(text = input, time = next.time, meta = inputMeta))
            if (answer != null) add(next.id, answer)
            val image = kv("image_conn_" + source.id)
            if (image.isNotEmpty()) setKv("image_conn_" + next.id, image)
            db.setTransactionSuccessful()
            return next
        } finally { db.endTransaction() }
    }
    fun deleteAfter(room: String, afterId: Long) { writableDatabase.delete("turns", "room=? AND id>?", arrayOf(room, afterId.toString())) }
    fun messages(room: String, limit: Int = 36, offset: Int = 0): List<ChatMessage> = readableDatabase.rawQuery(
        "SELECT role,body,image,details,created,meta,id FROM turns WHERE room=? ORDER BY id DESC LIMIT ? OFFSET ?",
        arrayOf(room, limit.toString(), offset.toString())).use { c -> readTurns(c).reversed() }
    fun message(room: String, id: Long): ChatMessage? = readableDatabase.rawQuery(
        "SELECT role,body,image,details,created,meta,id FROM turns WHERE room=? AND id=?",
        arrayOf(room,id.toString())).use { readTurns(it).firstOrNull() }
    fun allMessages(room: String): List<ChatMessage> = readableDatabase.rawQuery(
        "SELECT role,body,image,details,created,meta,id FROM turns WHERE room=? ORDER BY id", arrayOf(room)).use { readTurns(it) }
    private fun readTurns(c: android.database.Cursor) = buildList {
        while (c.moveToNext()) add(ChatMessage(c.getString(0), c.getString(1), c.getString(2), c.getString(3), c.getLong(4),
            runCatching { c.getString(5) }.getOrNull() ?: "{}", c.getLong(6)))
    }
    fun rooms(): List<Room> = readableDatabase.rawQuery(
        "SELECT id,title,updated,role_id,persona_id,scene_id,conn_id,image_target,draw_mode,confirm_draw,temp,ctx_override FROM rooms ORDER BY updated DESC, rowid DESC", null).use { c ->
        buildList { while (c.moveToNext()) add(Room(
            c.getString(0), c.getString(1), c.getLong(2), c.getString(3), c.getString(4), c.getString(5), c.getString(6),
            c.getString(7), c.getString(8), c.getInt(9) != 0, if (c.isNull(10)) null else c.getDouble(10), c.getInt(11))) }
    }
    fun room(id: String): Room? = readableDatabase.rawQuery(
        "SELECT id,title,updated,role_id,persona_id,scene_id,conn_id,image_target,draw_mode,confirm_draw,temp,ctx_override FROM rooms WHERE id=?", arrayOf(id)).use { c ->
        if (!c.moveToFirst()) null else Room(c.getString(0), c.getString(1), c.getLong(2), c.getString(3), c.getString(4),
            c.getString(5), c.getString(6), c.getString(7), c.getString(8), c.getInt(9) != 0,
            if (c.isNull(10)) null else c.getDouble(10), c.getInt(11))
    }
    fun saveRoom(room: Room) {
        writableDatabase.insertWithOnConflict("rooms", null, ContentValues().apply {
            put("id", room.id); put("title", room.title); put("role_id", room.roleId); put("persona_id", room.personaId)
            put("scene_id", room.sceneId); put("conn_id", room.connId); put("image_target", room.imageTarget)
            put("draw_mode", room.drawMode); put("confirm_draw", if (room.confirmDraw) 1 else 0)
            if (room.temp == null) putNull("temp") else put("temp", room.temp)
            put("ctx_override", room.ctxOverride); put("created", room.time); put("updated", room.time)
        }, SQLiteDatabase.CONFLICT_REPLACE)
    }
    fun delete(room: String) = deleteRooms(setOf(room))
    fun deleteRooms(ids: Set<String>) = transaction {
        for (part in ids.chunked(500)) {
            val marks = part.joinToString(",") { "?" }
            val args = part.toTypedArray()
            delete("turns", "room IN ($marks)", args)
            delete("kv", "key IN ($marks)", part.map { "image_conn_" + it }.toTypedArray())
            delete("rooms", "id IN ($marks)", args)
        }
    }

    // ------------------------------------------------------------------ roles / personas / scenes
    fun roles(): List<Role> = readableDatabase.rawQuery("SELECT id,name,avatar,prompt,first_mes,examples,tags,img_prefix,img_negative,img_w,img_h,img_target,auto_draw,scene_id,builtin,created,updated FROM roles ORDER BY builtin DESC, updated DESC", null).use { c ->
        buildList { while (c.moveToNext()) add(Role(c.getString(0), c.getString(1), c.getString(2), c.getString(3), c.getString(4),
            c.getString(5), c.getString(6), c.getString(7), c.getString(8), c.getInt(9), c.getInt(10), c.getString(11),
            c.getInt(12) != 0, c.getString(13), c.getInt(14) != 0, c.getLong(15), c.getLong(16))) }
    }
    fun role(id: String): Role? = if (id.isEmpty()) null else readableDatabase.rawQuery("SELECT id,name,avatar,prompt,first_mes,examples,tags,img_prefix,img_negative,img_w,img_h,img_target,auto_draw,scene_id,builtin,created,updated FROM roles WHERE id=?", arrayOf(id)).use { c ->
        if (!c.moveToFirst()) null else Role(c.getString(0), c.getString(1), c.getString(2), c.getString(3), c.getString(4),
            c.getString(5), c.getString(6), c.getString(7), c.getString(8), c.getInt(9), c.getInt(10), c.getString(11),
            c.getInt(12) != 0, c.getString(13), c.getInt(14) != 0, c.getLong(15), c.getLong(16))
    }
    fun saveRole(r: Role): Role {
        val now = System.currentTimeMillis()
        val saved = r.copy(id = r.id.ifBlank { "r_" + UUID.randomUUID().toString().take(8) }, created = r.created.takeIf { it > 0 } ?: now, updated = now)
        writableDatabase.insertWithOnConflict("roles", null, ContentValues().apply {
            put("id", saved.id); put("name", saved.name); put("avatar", saved.avatar); put("prompt", saved.prompt)
            put("first_mes", saved.firstMes); put("examples", saved.examples); put("tags", saved.tags)
            put("img_prefix", saved.imgPrefix); put("img_negative", saved.imgNegative); put("img_w", saved.imgW)
            put("img_h", saved.imgH); put("img_target", saved.imgTarget); put("auto_draw", if (saved.autoDraw) 1 else 0)
            put("scene_id", saved.sceneId); put("builtin", if (saved.builtin) 1 else 0)
            put("created", saved.created); put("updated", saved.updated)
        }, SQLiteDatabase.CONFLICT_REPLACE)
        return saved
    }
    fun deleteRole(id: String) { if (id != BUILTIN_ROLE) writableDatabase.delete("roles", "id=?", arrayOf(id)) }
    fun personas(): List<Persona> = readableDatabase.rawQuery("SELECT id,name,avatar,prompt,is_default,created FROM personas ORDER BY is_default DESC, created", null).use { c ->
        buildList { while (c.moveToNext()) add(Persona(c.getString(0), c.getString(1), c.getString(2), c.getString(3), c.getInt(4) != 0, c.getLong(5))) }
    }
    fun persona(id: String): Persona? = if (id.isEmpty()) null else readableDatabase.rawQuery("SELECT id,name,avatar,prompt,is_default,created FROM personas WHERE id=?", arrayOf(id)).use { c ->
        if (!c.moveToFirst()) null else Persona(c.getString(0), c.getString(1), c.getString(2), c.getString(3), c.getInt(4) != 0, c.getLong(5))
    }
    fun defaultPersona(): Persona? = readableDatabase.rawQuery("SELECT id,name,avatar,prompt,is_default,created FROM personas WHERE is_default=1 LIMIT 1", null).use { c ->
        if (!c.moveToFirst()) null else Persona(c.getString(0), c.getString(1), c.getString(2), c.getString(3), c.getInt(4) != 0, c.getLong(5))
    }
    fun savePersona(p: Persona): Persona {
        val saved = p.copy(id = p.id.ifBlank { "p_" + UUID.randomUUID().toString().take(8) }, created = p.created.takeIf { it > 0 } ?: System.currentTimeMillis())
        val db = writableDatabase
        if (saved.isDefault) db.execSQL("UPDATE personas SET is_default=0")
        db.insertWithOnConflict("personas", null, ContentValues().apply {
            put("id", saved.id); put("name", saved.name); put("avatar", saved.avatar); put("prompt", saved.prompt)
            put("is_default", if (saved.isDefault) 1 else 0); put("created", saved.created)
        }, SQLiteDatabase.CONFLICT_REPLACE)
        return saved
    }
    fun deletePersona(id: String) { writableDatabase.delete("personas", "id=?", arrayOf(id)) }
    fun scenes(): List<Scene> = readableDatabase.rawQuery("SELECT id,name,entries,created,updated FROM scenes ORDER BY updated DESC", null).use { c ->
        buildList { while (c.moveToNext()) add(Scene(c.getString(0), c.getString(1), c.getString(2), c.getLong(3), c.getLong(4))) }
    }
    fun scene(id: String): Scene? = if (id.isEmpty()) null else readableDatabase.rawQuery("SELECT id,name,entries,created,updated FROM scenes WHERE id=?", arrayOf(id)).use { c ->
        if (!c.moveToFirst()) null else Scene(c.getString(0), c.getString(1), c.getString(2), c.getLong(3), c.getLong(4))
    }
    fun saveScene(s: Scene): Scene {
        val now = System.currentTimeMillis()
        val saved = s.copy(id = s.id.ifBlank { "s_" + UUID.randomUUID().toString().take(8) }, created = s.created.takeIf { it > 0 } ?: now, updated = now)
        writableDatabase.insertWithOnConflict("scenes", null, ContentValues().apply {
            put("id", saved.id); put("name", saved.name); put("entries", saved.entries); put("created", saved.created); put("updated", saved.updated)
        }, SQLiteDatabase.CONFLICT_REPLACE)
        return saved
    }
    fun deleteScene(id: String) { writableDatabase.delete("scenes", "id=?", arrayOf(id)) }

    // ------------------------------------------------------------------ connections
    fun connections(): List<Connection> = readableDatabase.rawQuery("SELECT id,kind,name,base_url,api_key_enc,model,ctx_window,max_tokens,temperature,top_p,headers,enabled,created,updated FROM connections ORDER BY created", null).use { c ->
        buildList { while (c.moveToNext()) add(Connection(c.getString(0), c.getString(1), c.getString(2), c.getString(3),
            ChatSecrets.decrypt(c.getString(4), secret), c.getString(5), c.getInt(6), c.getInt(7), c.getDouble(8), c.getDouble(9),
            ChatSecrets.decrypt(c.getString(10), secret), c.getInt(11) != 0, c.getLong(12), c.getLong(13))) }
    }
    fun connection(id: String): Connection? = if (id.isEmpty()) null else readableDatabase.rawQuery("SELECT id,kind,name,base_url,api_key_enc,model,ctx_window,max_tokens,temperature,top_p,headers,enabled,created,updated FROM connections WHERE id=?", arrayOf(id)).use { c ->
        if (!c.moveToFirst()) null else Connection(c.getString(0), c.getString(1), c.getString(2), c.getString(3),
            ChatSecrets.decrypt(c.getString(4), secret), c.getString(5), c.getInt(6), c.getInt(7), c.getDouble(8), c.getDouble(9),
            ChatSecrets.decrypt(c.getString(10), secret), c.getInt(11) != 0, c.getLong(12), c.getLong(13))
    }
    fun saveConnection(conn: Connection): Connection {
        val now = System.currentTimeMillis()
        val saved = conn.copy(id = conn.id.ifBlank { "c_" + UUID.randomUUID().toString().take(8) }, created = conn.created.takeIf { it > 0 } ?: now, updated = now)
        val row = writableDatabase.insertWithOnConflict("connections", null, ContentValues().apply {
            put("id", saved.id); put("kind", saved.kind); put("name", saved.name); put("base_url", saved.baseUrl)
            put("api_key_enc", ChatSecrets.encrypt(saved.apiKey, secret)); put("model", saved.model)
            put("ctx_window", saved.ctxWindow); put("max_tokens", saved.maxTokens); put("temperature", saved.temperature)
            put("top_p", saved.topP); put("headers", ChatSecrets.encrypt(saved.headers, secret)); put("enabled", if (saved.enabled) 1 else 0)
            put("created", saved.created); put("updated", saved.updated)
        }, SQLiteDatabase.CONFLICT_REPLACE)
        check(row != -1L)
        return saved
    }
    fun deleteConnection(id: String) { writableDatabase.delete("connections", "id=?", arrayOf(id)) }

    // ------------------------------------------------------------------ kv
    fun kv(key: String, fallback: String = ""): String = readableDatabase.rawQuery("SELECT value FROM kv WHERE key=?", arrayOf(key)).use { c ->
        if (c.moveToFirst()) c.getString(0) else fallback
    }
    fun setKv(key: String, value: String) {
        writableDatabase.insertWithOnConflict("kv", null, ContentValues().apply { put("key", key); put("value", value) }, SQLiteDatabase.CONFLICT_REPLACE)
    }

    companion object {
        const val BUILTIN_ROLE = "builtin_xiaoyuan"
        fun newRoom() = UUID.randomUUID().toString()
        fun metaOf(m: ChatMessage): JSONObject = runCatching { JSONObject(m.meta.ifBlank { "{}" }) }.getOrElse { JSONObject() }
    }
}

internal data class ChatPacket(val text: String, val cuts: List<Int>, val reasoning: Boolean)

internal object ChatPrompt {
    fun format(model: ChatModel, history: List<ChatMessage>, input: String, draw: Boolean, system: String? = null): String =
        packet(model,history,input,draw,system,false,3240).text

    fun packet(model: ChatModel, history: List<ChatMessage>, input: String, draw: Boolean,
               system: String?, thinking: Boolean, maxBytes: Int): ChatPacket {
        val fmt = model.format
        val sys = when {
            draw -> "根据对话上下文和用户最新要求，整理一条独立、具体、可直接交给文生图模型的画面描述。保留主体、场景、风格和修改要求。只输出描述，不要解释，不要加标题。"
            !system.isNullOrBlank() -> system
            else -> ChatContext.DEFAULT_SYSTEM
        }
        val user = if (fmt == ChatFormat.GEMMA) "$sys\n\n$input" else input
        val prefix = if (fmt == ChatFormat.GEMMA) "" else fmt.turn("system", sys)
        val reasoning = thinking && model.thinking && !draw
        val suffix = fmt.turn("user", user) + fmt.turn("assistant") + when {
            reasoning -> "<think>\n"
            model.arch.startsWith("qwen3") -> "<think>\n\n</think>\n\n"
            else -> ""
        }
        // Keep whole recent exchanges. A UTF-8 byte budget also bounds byte-fallback tokenizers.
        var budget = maxBytes - (prefix + suffix).toByteArray().size
        require(budget >= 0) { "这条消息过长，请分段发送" }
        val past = ArrayDeque<String>()
        for (i in history.lastIndex downTo 1) {
            if (past.size >= 8192) break
            val answer = history[i]; val question = history[i - 1]
            if (question.role != "user" || answer.role != "assistant") continue
            val reply = if (answer.image.isEmpty()) ChatInline.context(answer) else "已绘制：" + answer.text
            val block = fmt.turn("user", ChatInline.context(question)) + fmt.turn("assistant", reply)
            budget -= block.toByteArray().size
            if (budget < 0) {
                // Preserve the latest scene or topic even after a long answer.
                val remaining = budget + block.toByteArray().size
                if (past.isEmpty() && remaining > 380) {
                    val excerpt = (remaining - 128) / 5
                    val short = fmt.turn("user",question.text.take(excerpt / 3)) + fmt.turn("assistant",reply.take(excerpt))
                    if (short.toByteArray().size <= remaining) past.addFirst(short)
                }
                break
            }
            past.addFirst(block)
        }
        val cuts = mutableListOf(prefix.toByteArray().size)
        for (turn in past) cuts.add(cuts.last() + turn.toByteArray().size)
        return ChatPacket(prefix + past.joinToString("") + suffix,cuts,reasoning)
    }
    fun clean(raw: String): String {
        var text = raw.substringBefore("[end of text]").substringBefore("<|im_end|>").substringBefore("<|eot_id|>")
            .substringBefore("<end_of_turn>").substringBefore("<|end|>").substringBefore("<|endoftext|>").trim()
        if ("</think>" in text) text = text.substringAfterLast("</think>").trim()
        if (text.startsWith("<think>")) return ""
        return text
    }
}
