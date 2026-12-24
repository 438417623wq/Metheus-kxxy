package dev.kroma.open

import android.widget.*
import android.view.*
import java.io.File
import org.junit.*
import org.junit.Assert.*
import org.junit.runner.RunWith
import org.robolectric.*
import org.robolectric.annotation.Config
import org.robolectric.shadows.ShadowDialog

class ChatSettingsTest {
    @Test fun devicesAndValidation() {
        assertEquals(listOf("CPU","GPU","NPU"),ChatEngine().order())
        assertEquals(listOf("GPU","CPU"),ChatEngine("GPU").order())
        assertEquals(listOf("CPU"),ChatEngine("CPU").order())
        assertThrows(IllegalArgumentException::class.java) { ChatSettings(limit=4096).checked() }
        assertThrows(IllegalArgumentException::class.java) { ChatSettings(ChatEngine(kv="Q8",flash=0)).checked() }
        assertThrows(IllegalArgumentException::class.java) { ChatSettings(sample=ChatSampling(temp=-1)).checked() }
    }
    @Test fun thinkingAndContextBoundaries() {
        val m = ChatModel(File("test/model.gguf"),"local","qwen35",ChatFormat.CHATML,25,262144,true)
        val past = listOf(ChatMessage("user","太阳"),ChatMessage("assistant","明天"))
        val packet = ChatPrompt.packet(m,past,"好".repeat(2000),false,"系统",true,65536)
        assertEquals(2,packet.cuts.size); assertTrue(packet.text.endsWith("<think>\n"))
        val bytes = packet.text.toByteArray()
        assertEquals(m.format.turn("system","系统"),String(bytes,0,packet.cuts[0]))
        assertTrue(String(bytes,packet.cuts[1],bytes.size-packet.cuts[1]).startsWith("<|im_start|>user\n好"))
        assertFalse(ChatPrompt.packet(m,past,"图",true,null,true,65536).reasoning)
        assertFalse(ChatPrompt.packet(m.copy(thinking=false),past,"问",false,null,true,65536).reasoning)
    }
    @Test fun roundTrip() {
        val cfg = ChatSettings(ChatEngine("GPU",8192,128,5,8,"Q8",1),ChatSampling(100,33,995,20,1190,-123,800,1),
            2048,true,true,false,false,0,false,true)
        assertEquals(cfg,ChatSettings.parse(cfg.json()))
    }
}

@RunWith(RobolectricTestRunner::class)
@Config(sdk=[35],qualifiers="zh-rCN-w360dp-h780dp-mdpi")
class ChatSettingsUiTest {
    private fun View.tree(): Sequence<View> = sequence {
        yield(this@tree)
        if (this@tree is ViewGroup) for (i in 0 until childCount) yieldAll(getChildAt(i).tree())
    }
    @Test fun threeTabsAndIndependentPersistence() {
        val host = Robolectric.buildActivity(MainActivity::class.java).get()
        Lang.load(host); Lang.set(host,"zh")
        val m = ChatModel(File("abc/model.gguf"),"本地","qwen35",ChatFormat.CHATML,25,262144,true)
        val sheet = ChatSettingsUi(host,m) { cfg,_,_ -> cfg.save(host,m.id) }
        sheet.open()
        val root = ShadowDialog.getLatestDialog().window!!.decorView
        fun find(s: String) = root.tree().first { it.contentDescription==s || (it as? TextView)?.text?.toString()==s }
        find("NPU").performClick(); find("8 K").performClick(); find("开启思考").performClick()
        find("推理").performClick(); find("Q8").performClick(); find("模型常驻").performClick()
        find("采样").performClick(); find("精准回答").performClick(); find("保存设置").performClick()
        val cfg = ChatSettings.read(host,m.id)
        assertEquals("NPU",cfg.engine.device); assertEquals(8192,cfg.engine.context); assertTrue(cfg.think)
        assertEquals(1,cfg.engine.flash); assertFalse(cfg.keep); assertEquals(200,cfg.sample.temp)
        assertEquals(ChatSettings(),ChatSettings.read(host,"second"))
    }
}
