package dev.kroma.open

import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.*
import org.junit.Test
import java.io.File

/** Pure JVM tests for the protocol/context helpers (no Android framework needed). */
class ChatApiTest {
    @Test fun urlsAddVersionOnlyWhenTheBaseHasNone() {
        assertEquals("https://api.openai.com/v1/chat/completions", ChatApi.url("https://api.openai.com", "chat/completions"))
        assertEquals("https://api.deepseek.com/v1/chat/completions", ChatApi.url("https://api.deepseek.com/", "chat/completions"))
        assertEquals("https://x.com/v1/chat/completions", ChatApi.url("https://x.com/v1", "chat/completions"))
        assertEquals("https://x.com/v1beta/openai/chat/completions", ChatApi.url("https://x.com/v1beta/openai", "chat/completions"))
        assertEquals("https://api.anthropic.com/v1/messages", ChatApi.url("https://api.anthropic.com", "messages"))
        assertEquals("https://api.openai.com/v1/images/generations", ChatApi.url("https://api.openai.com", "images/generations"))
        assertEquals("https://gw.example.com/custom/chat/completions", ChatApi.url("https://gw.example.com/custom/chat/completions", "chat/completions"))
    }

    @Test fun headersFollowTheProtocolAndMergeCustomOnes() {
        val open = ChatApi.headers(Connection(kind = ConnKind.OPENAI, apiKey = "sk-1"))
        assertEquals("Bearer sk-1", open["Authorization"])
        val claude = ChatApi.headers(Connection(kind = ConnKind.CLAUDE, apiKey = "sk-ant"))
        assertEquals("sk-ant", claude["x-api-key"]); assertEquals("2023-06-01", claude["anthropic-version"])
        assertFalse(claude.containsKey("Authorization"))
        val custom = ChatApi.headers(Connection(kind = ConnKind.OPENAI, apiKey = "k", headers = "{\"HTTP-Referer\":\"https://app\",\"X-Title\":\"kxxy\"}"))
        assertEquals("https://app", custom["HTTP-Referer"]); assertEquals("kxxy", custom["X-Title"])
        val gemini = ChatApi.headers(Connection(kind = ConnKind.GEMINI, apiKey = "g"))
        assertFalse(gemini.containsKey("Authorization"))
    }

    @Test fun cloudImageSizesMapRatios() {
        assertEquals("1024x1024", ChatCloudImage.sizeFor(1024, 1024))
        assertEquals("1536x1024", ChatCloudImage.sizeFor(1216, 832))
        assertEquals("1024x1536", ChatCloudImage.sizeFor(832, 1216))
        assertEquals("1024x1024", ChatCloudImage.sizeFor(0, 0))
    }

    @Test fun contextFitsRecentTurnsAndKeepsUserFirst() {
        val turns = ArrayList<ChatTurn>()
        for (i in 1..30) {
            turns.add(ChatTurn("user", "问题$i" + "字".repeat(40)))
            turns.add(ChatTurn("assistant", "回答$i" + "字".repeat(40)))
        }
        val fitted = ChatContext.fit(turns, "系统", "现在的问题", 500)
        assertTrue(fitted.isNotEmpty())
        assertEquals("user", fitted.first().role)
        assertTrue(fitted.last().text.startsWith("回答30"))
        assertTrue(fitted.sumOf { it.text.length } <= 500)
        assertTrue(ChatContext.fit(listOf(ChatTurn("assistant", "x")), "s", "u", 100).isEmpty())
    }

    @Test fun systemPromptInjectsRolePersonaScenesExamplesAndDrawRule() {
        val role = Role(name = "阿元", prompt = "你是书店老板", firstMes = "欢迎光临",
            examples = JSONArray().put(JSONObject().put("user", "有猫吗").put("assistant", "有一只橘猫")).toString())
        val persona = Persona(name = "小林", prompt = "我是插画师")
        val scene = Scene(name = "书店", entries = ChatRoleUi.textToEntries("常驻：雨夜旧书店\n橘猫,猫：一只橘猫蹲在门口\n下雪：冬天的雪景"))
        val on = ChatContext.systemPrompt(role, persona, scene, "今天有一只猫吗", ChatDrawRules.SMART)
        assertTrue(on.contains("你是书店老板"))
        assertTrue(on.contains("小林")); assertTrue(on.contains("插画师"))
        assertTrue(on.contains("雨夜旧书店")); assertTrue(on.contains("一只橘猫蹲在门口"))
        assertFalse(on.contains("冬天的雪景"))
        assertTrue(on.contains("有猫吗")); assertTrue(on.contains("<pic>"))
        val off = ChatContext.systemPrompt(role, persona, scene, "下雪了", ChatDrawRules.OFF)
        assertTrue(off.contains("冬天的雪景")); assertFalse(off.contains("<pic>"))
        val draw = ChatContext.systemPrompt(role, null, null, "画一张", ChatDrawRules.OFF, draw = true)
        assertTrue(draw.contains("只输出描述"))
    }

    @Test fun sceneAndExampleEditorsRoundTrip() {
        val json = ChatRoleUi.textToEntries("常驻：雨夜\n橘猫, 猫：一只橘猫\n下雪，冬天：雪景")
        val arr = JSONArray(json)
        assertEquals(3, arr.length())
        assertEquals(0, arr.getJSONObject(0).getJSONArray("keywords").length())
        assertEquals("橘猫", arr.getJSONObject(1).getJSONArray("keywords").getString(0))
        assertEquals("下雪,冬天：雪景", ChatRoleUi.entriesToText(json).lines().last())
        val ex = ChatRoleUi.textToExamples("用户：你好 | 角色：欢迎光临\nU: 有猫吗 | A: 有")
        val ea = JSONArray(ex)
        assertEquals("你好", ea.getJSONObject(0).getString("user")); assertEquals("欢迎光临", ea.getJSONObject(0).getString("assistant"))
        assertEquals("有", ea.getJSONObject(1).getString("assistant"))
        assertEquals("用户：你好 | 角色：欢迎光临", ChatRoleUi.examplesToText(ex).lines().first())
    }

    @Test fun localPromptUsesCustomSystemButKeepsDefaultShape() {
        val model = ChatModel(File("test/model.gguf"), "Qwen.gguf", "qwen2", ChatFormat.CHATML)
        val custom = ChatPrompt.format(model, emptyList(), "你好", false, system = "你是画家")
        assertTrue(custom.contains("你是画家")); assertTrue(custom.endsWith("<|im_start|>assistant\n"))
        val dflt = ChatPrompt.format(model, emptyList(), "你好", false)
        assertTrue(dflt.contains(ChatContext.DEFAULT_SYSTEM))
    }
}
