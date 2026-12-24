package dev.kroma.open

import android.content.Context
import org.json.JSONObject

internal data class ChatEngine(val device: String = "自动", val context: Int = 4096, val batch: Int = 256,
    val threads: Int = Runtime.getRuntime().availableProcessors().coerceIn(1,5), val layers: Int = 0, val kv: String = "F16", val flash: Int = -1) {
    fun order() = when(device) {
        // On Snapdragon 8 Gen 2 the tuned CPU path is faster and more reliable than
        // the accelerator paths for these GGUF models. Keep the other devices as
        // explicit choices so users can still test them or fall back manually.
        "自动" -> listOf("CPU", "GPU", "NPU")
        "NPU", "GPU" -> listOf(device, "CPU")
        else -> listOf("CPU")
    }
}

// Sampling controls use thousandths, keeping the worker protocol independent of locale.
internal data class ChatSampling(val temp: Int = 700, val k: Int = 40, val p: Int = 900, val min: Int = 0,
    val repeat: Int = 1080, val frequency: Int = 0, val presence: Int = 0, val seed: Int = -1) {
    fun words() = intArrayOf(temp,k,p,min,repeat,frequency,presence,seed)
    companion object {
        val presets = linkedMapOf("精准回答" to ChatSampling(200,20,800), "日常聊天" to ChatSampling(),
            "创意写作" to ChatSampling(1000,70,960,30,1100), "角色扮演" to ChatSampling(850,50,940,30,1120,100,150))
    }
}

internal data class ChatSettings(val engine: ChatEngine = ChatEngine(), val sample: ChatSampling = ChatSampling(),
    val limit: Int = 768, val think: Boolean = false, val show: Boolean = false,
    val keep: Boolean = true, val auto: Boolean = true, val idle: Int = 10,
    val release: Boolean = true, val restore: Boolean = false) {
    fun checked(): ChatSettings {
        with(engine) {
            require(device in listOf("自动","NPU","GPU","CPU") && context in 1024..65536) { "上下文范围为 1024 到 65536" }
            require(limit in 1..minOf(context-256,16384)) { "回复上限为 1 到 "+minOf(context-256,16384)+"，至少为输入预留 256 个 token" }
            require(threads in 1..32 && layers in 0..4097 && batch in 32..1024 && batch <= context) { "请检查线程、层数和批量大小" }
            require(flash in -1..1 && kv in listOf("F16","Q8","Q4") && (kv == "F16" || flash == 1)) { "量化 KV 缓存需要开启 Flash Attention" }
        }
        require(idle in 0..1440) { "空闲时间范围为 0 到 1440 分钟" }
        with(sample) {
            require(temp in 0..2000 && k in 0..1000 && p in 1..1000 && min in 0..1000 && repeat in 500..2000 &&
                frequency in -2000..2000 && presence in -2000..2000 && seed >= -1) { "采样参数超出范围，请检查输入" }
        }
        return this
    }
    fun json(): String = JSONObject().apply {
        with(engine) {
            put("device",device); put("context",context); put("batch",batch); put("threads",threads)
            put("layers",layers); put("kv",kv); put("flash",flash)
        }
        put("sampling",org.json.JSONArray(sample.words().toList()))
        put("limit",limit); put("think",think); put("show",show); put("keep",keep); put("auto",auto)
        put("idle",idle); put("release",release); put("restore",restore)
    }.toString()
    fun save(ctx: Context,id: String) = prefs(ctx).edit().putString(key(id),checked().json()).apply()
    companion object {
        private fun prefs(ctx: Context) = ctx.getSharedPreferences("kroma",Context.MODE_PRIVATE)
        private fun key(id: String) = "local_model_"+id
        fun remove(ctx: Context,id: String) { prefs(ctx).edit().remove(key(id)).apply() }
        fun read(ctx: Context,id: String): ChatSettings {
            val p = prefs(ctx)
            return p.getString(key(id),null)?.let { runCatching { parse(it) }.getOrNull() } ?:
                ChatSettings(keep=p.getBoolean(ChatRuntime.KEEP,true),auto=p.getBoolean(ChatRuntime.AUTO,true))
        }
        fun parse(raw: String) = with(JSONObject(raw)) {
            val a = getJSONArray("sampling")
            ChatSettings(ChatEngine(getString("device"),getInt("context"),getInt("batch"),getInt("threads"),
                getInt("layers"),getString("kv"),getInt("flash")),
                ChatSampling(a.getInt(0),a.getInt(1),a.getInt(2),a.getInt(3),a.getInt(4),a.getInt(5),a.getInt(6),a.getInt(7)),
                getInt("limit"),getBoolean("think"),getBoolean("show"),getBoolean("keep"),getBoolean("auto"),
                getInt("idle"),getBoolean("release"),getBoolean("restore")).checked()
        }
    }
}
