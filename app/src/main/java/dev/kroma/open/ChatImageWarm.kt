package dev.kroma.open

import java.io.File

/** Uses the same size, adapter manifest and padded sequence length as generation.
 * A translation or a subsequent edit may change the required capacity. Resident
 * then replaces this handle instead of sampling with an incompatible shape. */
internal fun MainActivity.warmChatImage(job: MainActivity.Job, run: ChatRun) {
    val root = models.root
    val id = job.model
    val bundle = File(root, id + "_bundle")
    val custom = Custom.engineDir(root,id)
    val dir = custom ?: File(bundle,"engine")
    val tune = Advanced.tuning(id)
    val images = (job.w / 16) * (job.h / 16)
    require(images > 0 && id in setOf("krea","anima","moss","klein","klein9","zimage","sdxl")) { "请选择已安装的生图模型" }
    val mine = job.loras.mapNotNull { (n,p) -> File(root,"lora/$id/$n").takeIf { it.isDirectory }?.let { it to p / 100f } }
    val turbo = id == "moss" && tune.sampler.startsWith("turbo")
    val pair = File(bundle,if (tune.sampler == "turbo4") "turbo4" else "turbo8").takeIf { turbo && it.isDirectory }
    val adapters = listOfNotNull(pair?.let { it to 1f }) + mine
    val bakeable = id == "krea" || id == "anima"
    require(!bakeable || mine.isEmpty() || Advanced.loraMode == "run") { "合并式 LoRA 需在绘制时加载，切到运行时 LoRA 可提前预热。" }
    val manifest = if (bakeable) File(root,"lora/$id/.set.txt") else File(bundle,".set.txt")
    val set = if (adapters.isEmpty() || id == "sdxl") null else LoraSet.write(manifest,adapters)
    var success = false
    stopRequested = false
    Engine.abort(false)
    Engine.onWait = { run.active }
    try {
        Resident.begin(this,preheat=true)
        Resident.prepare(root,job,tune.negative,false)
        check(Resident.enabled) { "内存紧张，暂时无法预热生图模型" }
        run.checkActive()
        val tok by lazy { Resident.tokenizer(File(root,"tok")) }
        fun padded(n: Int) = (n+31)/32*32
        fun longest(ids: (String) -> Int) = maxOf(ids(job.prompt),if (tune.usesCfg && !turbo) ids(tune.negative) else 0)
        if (id == "sdxl") {
            SdxlGen(root,Logs::add,custom).warmClips()
        } else {
            val handle = if (id == "anima") {
                val ad = dir.takeIf { Adaln.present(it) && File(it,"embed.f16").exists() } ?: bundle
                Engine.open(dir, Adaln(ad).blocks, MossGen.rows(images), AnimaGen.CTX, log=Logs::add, set=set)
            } else {
                val rows = when (id) {
                    "moss" -> MossGen.rows(images + longest { MossText.ids(File(bundle,"tok"),it).size })
                    "klein", "klein9" -> MossGen.rows(padded(images) + padded(longest { KleinGen.promptIds(tok,it).size }))
                    "zimage" -> MossGen.rows(images + padded(ZImageGen.promptIds(tok,job.prompt).size))
                    else -> KreaGen(root,bundle,Logs::add,{}, { !run.active },job.w,job.h).drawingRows
                }
                run.checkActive()
                if (id == "moss") MossEngineOptions(prefs, job.w, job.h).open(dir, rows, set, Logs::add)
                else Engine.openK2(dir, rows, log = Logs::add, set = set)
            }
            checkNotNull(handle) { "生图引擎未能打开，请检查模型、LoRA 和可用内存" }
            Resident.park(handle)
        }
        run.checkActive(); success = true
    } finally {
        Engine.onWait = null; Engine.abort(false)
        Resident.finish(success && run.active)
    }
    check(Resident.state == Resident.State.READY) { "可用内存不足，生图引擎已释放" }
}
