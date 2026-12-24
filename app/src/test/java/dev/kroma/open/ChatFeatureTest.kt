package dev.kroma.open

import android.database.sqlite.SQLiteDatabase
import android.text.Spanned
import android.text.style.BackgroundColorSpan
import android.text.style.StyleSpan
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.Robolectric
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [35], qualifiers = "zh-rCN-w384dp-h834dp-mdpi")
class ChatFeatureTest {
    private val testKey = javax.crypto.KeyGenerator.getInstance("AES").generateKey()
    @Test fun thinkingBlocksAreSplitFromVisibleText() {
        val (think, text) = ChatMarkdown.thinkingAndText("<think>先想一步\n再想一步</think>你好，世界")
        assertEquals("先想一步\n再想一步", think); assertEquals("你好，世界", text)
        val unclosed = ChatMarkdown.thinkingAndText("<think>还在思考")
        assertEquals("还在思考", unclosed.first); assertEquals("", unclosed.second)
        val onlyClosed = ChatMarkdown.thinkingAndText("猜一猜</think>正文")
        assertEquals("", onlyClosed.first); assertEquals("正文", onlyClosed.second)
        assertEquals("" to "普通回复", ChatMarkdown.thinkingAndText("普通回复"))
    }

    @Test fun picTagsAreExtractedAndHiddenEvenWhileStreaming() {
        val raw = "好的，给你画一张。<pic>雨夜书店门口，一只橘猫</pic>喜欢吗？<pic>第二个画面</pic>"
        assertEquals(listOf("雨夜书店门口，一只橘猫", "第二个画面"), ChatMarkdown.extractPics(raw))
        assertEquals("好的，给你画一张。喜欢吗？", ChatMarkdown.stripPics(raw))
        assertEquals("正在画", ChatMarkdown.stripPics("正在画<pic>还没写完", streaming = true))
        assertEquals("正在画", ChatMarkdown.stripPics("正在画<pic", streaming = true))
        assertEquals("正在画", ChatMarkdown.stripPics("正在画<pi", streaming = true))
    }

    @Test fun drawIntentRecognisesRequestsButNotDescriptions() {
        for (s in listOf("画一张雨夜书店", "帮我画只橘猫", "帮我画一只猫", "再来一张，换成下雪", "生成一张海边日落", "draw a cat", "generate an image of a cat", "把这张画成水彩"))
            assertTrue(s, ChatMarkdown.wantsDraw(s))
        for (s in listOf("今天天气不错", "这幅画很好看", "图片里有一只猫", "这张画是谁画的", "我不太会画画"))
            assertFalse(s, ChatMarkdown.wantsDraw(s))
    }

    @Test fun drawRulesFollowModeAndTags() {
        assertEquals(emptyList<String>(), ChatDrawRules.promptsFor(ChatDrawRules.OFF, "画一张猫", "给你<pic>猫</pic>"))
        assertEquals(listOf("画一张雨夜书店"), ChatDrawRules.promptsFor(ChatDrawRules.SMART, "画一张雨夜书店", "好的"))
        assertEquals(listOf("标签里的猫"), ChatDrawRules.promptsFor(ChatDrawRules.SMART, "你好", "好的<pic>标签里的猫</pic>"))
        assertEquals(emptyList<String>(), ChatDrawRules.promptsFor(ChatDrawRules.SMART, "你好", "普通回答"))
        val every = ChatDrawRules.promptsFor(ChatDrawRules.EVERY, "讲个故事", "从前有座山")
        assertEquals(1, every.size); assertTrue(every[0].contains("从前有座山"))
        assertEquals(listOf("猫"), ChatDrawRules.promptsFor(ChatDrawRules.EVERY, "画一张猫", "好的<pic>猫</pic>"))
        assertEquals("智能", ChatDrawRules.modeLabel(ChatDrawRules.SMART))
        assertEquals("关闭", ChatDrawRules.modeLabel("whatever"))
    }

    @Test fun markdownRendersInlineCodeBlocksAndHeadings() {
        val src = "# 标题\n**粗体** 和 `code` 与 ~~删除~~\n- 列表项\n> 引用\n```\nval x = 1\n```"
        val out = ChatMarkdown.render(src, 0xff102030.toInt(), 0xff667788.toInt(), 0x22000000, 0xff0000ff.toInt())
        val sp = out as Spanned
        assertTrue(out.toString().contains("标题")); assertTrue(out.toString().contains("粗体"))
        assertTrue(out.toString().contains("val x = 1")); assertTrue(out.toString().contains("•  列表项"))
        assertTrue(sp.getSpans(0, out.length, StyleSpan::class.java).any { it.style == android.graphics.Typeface.BOLD })
        assertTrue(sp.getSpans(0, out.length, BackgroundColorSpan::class.java).isNotEmpty())
        // unclosed fence still renders as code
        assertTrue(ChatMarkdown.render("```\nabc", 0, 0, 0, 0).toString().contains("abc"))
    }

    @Test fun secretsRoundTripAndDoNotStorePlaintext() {
        val enc = ChatSecrets.encrypt("sk-test-123456", testKey)
        assertNotEquals("sk-test-123456", enc)
        assertFalse(enc.contains("sk-test-123456"))
        assertEquals("sk-test-123456", ChatSecrets.decrypt(enc, testKey))
        assertEquals("", ChatSecrets.encrypt(""))
        assertEquals("", ChatSecrets.decrypt(""))
    }

    @Test fun databaseStoresRoomsRolesScenesConnectionsAndEncryptsKeys() {
        val host = Robolectric.buildActivity(MainActivity::class.java).get()
        ChatHistory(host, testKey).use { db ->
            val builtin = db.role(ChatHistory.BUILTIN_ROLE)
            assertNotNull(builtin); assertEquals("小元", builtin!!.name)
            val r = db.saveRole(Role(name = "画家", prompt = "你是画家", imgPrefix = "watercolor", imgW = 832, imgH = 1216, examples = "[]"))
            assertEquals("画家", db.role(r.id)!!.name); assertEquals("watercolor", db.role(r.id)!!.imgPrefix)
            val p = db.savePersona(Persona(name = "阿明", prompt = "插画师", isDefault = true))
            assertEquals(p.id, db.defaultPersona()!!.id)
            val s = db.saveScene(Scene(name = "书店", entries = ChatRoleUi.textToEntries("常驻：雨夜\n橘猫：一只橘猫")))
            assertEquals("书店", db.scene(s.id)!!.name)
            val c = db.saveConnection(Connection(kind = ConnKind.OPENAI, name = "DS", baseUrl = "https://api.deepseek.com", apiKey = "sk-secret-123", model = "deepseek-chat"))
            val loaded = db.connection(c.id)!!
            assertEquals("sk-secret-123", loaded.apiKey); assertEquals(ConnKind.OPENAI, loaded.kind)
            val raw = db.readableDatabase.rawQuery("SELECT api_key_enc FROM connections WHERE id=?", arrayOf(c.id)).use { it.moveToFirst(); it.getString(0) }
            assertFalse(raw.contains("sk-secret-123"))
            db.setKv("draw_mode", "smart"); assertEquals("smart", db.kv("draw_mode"))
            assertEquals("fallback", db.kv("missing", "fallback"))
            val room = Room("r1", "新对话", 1, roleId = r.id, personaId = p.id, sceneId = s.id, connId = c.id,
                imageTarget = "cloud", drawMode = "every", confirmDraw = true, temp = 0.5, ctxOverride = 4096)
            db.saveRoom(room)
            val rr = db.room("r1")!!
            assertEquals("every", rr.drawMode); assertTrue(rr.confirmDraw); assertEquals(0.5, rr.temp!!, 0.001)
            assertEquals("cloud", rr.imageTarget); assertEquals(4096, rr.ctxOverride); assertEquals(c.id, rr.connId)
            db.deleteRole(r.id); assertNull(db.role(r.id)); assertNotNull(db.role(ChatHistory.BUILTIN_ROLE))
            db.deleteConnection(c.id); assertNull(db.connection(c.id))
        }
    }

    @Test fun upgradeFromVersionOneAddsMetaRoomsAndKeepsLegacyTurns() {
        val host = Robolectric.buildActivity(MainActivity::class.java).get()
        val file = host.getDatabasePath("chat.db")
        file.parentFile?.mkdirs(); file.delete()
        val v1 = SQLiteDatabase.openOrCreateDatabase(file, null)
        v1.execSQL("CREATE TABLE turns (id INTEGER PRIMARY KEY, room TEXT NOT NULL, role TEXT NOT NULL, body TEXT NOT NULL, image TEXT NOT NULL, details TEXT NOT NULL, created INTEGER NOT NULL)")
        v1.execSQL("INSERT INTO turns (room,role,body,image,details,created) VALUES ('legacy','user','旧消息','','',100)")
        v1.execSQL("INSERT INTO turns (room,role,body,image,details,created) VALUES ('legacy','assistant','旧回复','','',200)")
        v1.version = 1
        v1.close()
        ChatHistory(host).use { db ->
            assertEquals(2, db.allMessages("legacy").size)
            assertEquals("旧消息", db.room("legacy")!!.title)
            assertNotNull(db.role(ChatHistory.BUILTIN_ROLE))
            val first = db.allMessages("legacy").first()
            db.updateMessage(first.id, "改过", "{\"thinking\":\"x\"}")
            val again = db.allMessages("legacy").first()
            assertEquals("改过", again.text); assertEquals("x", ChatHistory.metaOf(again).getString("thinking"))
            db.deleteMessage(first.id)
            assertEquals(1, db.allMessages("legacy").size)
        }
    }
}
