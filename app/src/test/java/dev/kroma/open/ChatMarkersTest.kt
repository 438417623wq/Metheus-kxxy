package dev.kroma.open

import org.junit.Assert.*
import org.junit.Test
import org.json.JSONObject

class ChatMarkersTest {
    @Test fun literalSymbolsAndIdenticalPairs() {
        for ((a,b) in listOf("abc" to "abc","@@" to "@@","[*" to "*]","🍃" to "🌙","开始画图" to "结束画图","<pic>" to "</pic>")) {
            val input="前文"+a+" 雨夜\n小猫 "+b+"后文"
            val result=ChatMarkers(a,b).parse(input)
            assertEquals("雨夜\n小猫",result.hits.single().prompt)
            assertEquals("前文后文",result.visible(input))
        }
    }
    @Test fun ignoresCodeEmptyFragmentsAndPartialStream() {
        val cfg=ChatMarkers("abc","abc")
        for(s in listOf("abcabc","abc  abc","生图", "abc猫", "`abc示例abc`", "```txt\nabc猫abc\n```", "~~~\nabc猫abc\n~~~"))
            assertTrue(cfg.parse(s).hits.isEmpty())
        for (s in listOf("故事a","故事ab","故事abc猫ab")) assertEquals("故事",cfg.parse(s).visible(s,true))
        assertEquals("故事abc猫",cfg.parse("故事abc猫").visible("故事abc猫"))
    }
    @Test fun repeatAndLimitScopeIsOneMessage() {
        val cfg=ChatMarkers("【","】",limit=2)
        val src="【猫】【猫】【狗】【鹿】"
        assertEquals(listOf("猫","狗"),cfg.parse(src).hits.map { it.prompt })
        assertEquals(2,cfg.parse(src).skipped)
        assertEquals("",cfg.parse(src).visible(src))
        assertEquals(listOf(0,2),cfg.parse(src).positions())
        assertEquals(listOf("猫","猫"),cfg.copy(dedup=false).parse(src).hits.map { it.prompt })
    }
    @Test fun modesAndInstructionAreIndependent() {
        val c=ChatMarkers("abc","abc",instruction="画 {{开始标记}}正文{{结束标记}}")
        assertEquals(c,ChatMarkers.read(c.encode()))
        assertTrue(ChatDrawRules.valid("prompt"))
        assertTrue(ChatDrawRules.promptsFor("prompt","请画一张猫","<pic>猫</pic>").isEmpty())
        fun sys(v: ChatMarkers)=ChatContext.systemPrompt(null,null,null,"故事","prompt",markers=v)
        assertTrue(sys(c).contains("abc正文abc")); assertFalse(sys(c).contains("<pic>"))
        assertFalse(sys(c.copy(assistant=false)).contains("abc"));assertFalse(sys(c.copy(inject=false)).contains("abc"))
        assertTrue(ChatMarkers.read("broken").valid());assertFalse(c.copy(open="").valid())
    }
    @Test fun savedOffsetsDoNotUseNewPreferences() {
        val src="前【猫】后"
        val meta=JSONObject().put("slots",ChatMarkers("【","】").parse(src).slots()).put("hide",true)
        assertEquals("前后",ChatInline.text(src,meta))
        meta.getJSONArray("slots").getJSONObject(0).put("file","ok.png")
        assertEquals("前后\n已绘制：猫",ChatInline.context(ChatMessage("assistant",src,meta=meta.toString())))
        assertEquals(src,ChatInline.text(src,meta.put("hide",false)))
    }
    @Test fun speedUsesUnicodeScalarsAndNeverGuessesMissingTokens() {
        val m=ReplyMeter(1000); m.received(1500)
        assertEquals("2.0 字/秒  ·  用时 1.0 秒",m.format("猫🐈",2000))
        assertTrue(m.format("猫🐈",2000,10).contains("18.0 tok/s"))
        assertTrue(m.format("猫🐈",2000,10,56.5).contains("56.5 tok/s"))
    }
}
