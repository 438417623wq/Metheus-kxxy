package dev.kroma.open;

import android.content.SharedPreferences;
import android.graphics.Bitmap;
import android.os.Debug;
import android.os.SystemClock;
import java.io.*;
import java.lang.reflect.Field;
import java.lang.reflect.Proxy;
import java.nio.*;
import java.security.MessageDigest;
import java.util.*;
import kotlin.Unit;
import kotlin.jvm.functions.Function1;

// app_process probe. Load Kotlin and JNI directly from the release build. Only
// preferences, lifecycle ownership and UI callbacks are supplied by the probe.
public class SpeedBench {
    static final File base = new File("/sdcard/Android/data/dev.kroma.open.kxxy/files");
    static final File engine = new File(base, "custom/OneObsession_MOSS_4step_Q4/engine");
    static final File bundle = new File(base, "moss_bundle");
    static final File tmp = new File("/data/local/tmp/metheus-q4-TvEvEgJl");
    static final Function1<String, Unit> log = s -> {System.out.println(s); return Unit.INSTANCE;};
    static void set(String name, Object value) throws Exception {
        Field f = Resident.class.getDeclaredField(name);
        f.setAccessible(true);
        f.set(null, value);
    }
    static String hash(ByteBuffer b) throws Exception {
        byte[] h = MessageDigest.getInstance("SHA-256").digest(b.array());
        StringBuilder result = new StringBuilder();
        for (byte i : h) result.append(String.format("%02x", i));
        return result.toString();
    }
    public static void main(String[] args) throws Exception {
        System.out.println("version=" + BuildConfig.class.getField("VERSION_NAME").get(null) + " available="+MossCore.INSTANCE.availableMb());
        System.loadLibrary("kengine");
        System.loadLibrary("mosscore");
        System.loadLibrary("mossbridge");
        System.loadLibrary("mossqte");
        Set<String> on = new HashSet<>(Arrays.asList("kxxy_enabled", "kxxy_moss_fast", "kxxy_moss_native", "kxxy_moss_core", "kxxy_moss_v81"));
        SharedPreferences prefs = (SharedPreferences)Proxy.newProxyInstance(SpeedBench.class.getClassLoader(), new Class[]{SharedPreferences.class}, (p,m,a) -> on.contains(a[0]) ? Boolean.TRUE : a[1]);
        Field field = Advanced.class.getDeclaredField("p");
        field.setAccessible(true);
        field.set(null,prefs);
        Advanced.INSTANCE.setKind("moss");
        MossEngineOptions opts = new MossEngineOptions(prefs,512,512);
        System.out.println("Fusion="+opts.getFusion());
        set("options", new ResidentOptions(true,true,10));
        set("owner", Thread.currentThread());
        set("model", "moss");
        set("mossEngineRev", "bench");
        File root = new File(System.getenv("LD_LIBRARY_PATH"));
        String variant = System.getenv("FLOW");
        boolean turbo = "turbo4".equals(variant);
        boolean coarse = "coarse".equals(variant);
        System.out.println("FLOW "+variant);
        if (!Arrays.asList("exact", "tea", "coarse", "turbo4").contains(variant) || args.length == 0)
            throw new IllegalArgumentException("Set FLOW and supply at least one color");
        File cache = new File(root, "modes.properties");
        Properties choices = new Properties();
        if (cache.isFile()) try (InputStream in = new FileInputStream(cache)) { choices.load(in); }
        SharedPreferences.Editor editor = (SharedPreferences.Editor)Proxy.newProxyInstance(SpeedBench.class.getClassLoader(), new Class[]{SharedPreferences.Editor.class}, (p,m,a)->{
            switch(m.getName()) {
                case "putInt": choices.setProperty((String)a[0], a[1].toString()); return p;
                case "remove": choices.remove(a[0]); return p;
                case "apply":
                    try (OutputStream out = new FileOutputStream(cache)) { choices.store(out, null); }
                    System.out.println("CACHE write "+choices); return null;
                default: throw new UnsupportedOperationException(m.toString());
            }
        });
        SharedPreferences calib = (SharedPreferences)Proxy.newProxyInstance(SpeedBench.class.getClassLoader(), new Class[]{SharedPreferences.class}, (p,m,a)->{
            if(m.getName().equals("edit")) return editor;
            if(m.getName().equals("getInt")) {
                int mode = Integer.parseInt(choices.getProperty((String)a[0], a[1].toString()));
                System.out.println("CACHE read "+a[0]+" "+mode);
                return mode;
            }
            throw new UnsupportedOperationException(m.toString());
        });
        Field cachePrefs = MossCore.class.getDeclaredField("cachePrefs");
        cachePrefs.setAccessible(true);
        cachePrefs.set(null,calib);
        String prompt = "A small orange cat asleep in a blue wooden boat on a calm lake, soft morning light, detailed watercolor painting, green trees reflected in the water, distant mountains, a few white clouds in the sky, fine brush strokes and a warm color palette, gentle ripples and floating lilies.";
        if (!opts.getFusion() || !"25102RKBEC".equals(android.os.Build.MODEL)) throw new AssertionError();
        File logFile = new File(root,"app-"+android.os.Process.myPid()+"-"+SystemClock.elapsedRealtime()+".log");
        if (!logFile.createNewFile()) throw new IOException("create log");
        Field dest = Logs.class.getDeclaredField("file"); dest.setAccessible(true); dest.set(null, logFile);
        int[] ids = MossText.INSTANCE.ids(new File(bundle, "tok"), prompt);
        int n = ids.length;
        File qteDir = new File(bundle, "qte_q4");
        if (n != 69 || !qteDir.isDirectory()) throw new AssertionError("Fixture not found");
        float[] expected = new float[n*4096];
        try (DataInputStream in = new DataInputStream(new BufferedInputStream(new FileInputStream(new File(tmp,"cat-"+n+".bin"))))) {
            for(int j=0; j<expected.length; j++) expected[j] = in.readFloat();
        }
        System.out.println("PID "+android.os.Process.myPid());
        int previousLines = 0;
        File adapter = turbo ? LoraSet.INSTANCE.write(new File(root, "turbo.set"),
                Collections.singletonList(new kotlin.Pair<>(new File(bundle, "turbo4"), 1f))) : null;
        if (turbo && !new File(bundle, "turbo4").isDirectory()) throw new AssertionError("missing adapter");
        for (int i=0; i<args.length; i++) {
            String name=args[i];
            if (!Arrays.asList("orange", "white", "red", "black").contains(name))
                throw new IllegalArgumentException("unknown prompt");
            String text=prompt.replace("orange", name);
            Resident.INSTANCE.bindPrompt(text, "");
            String before = sample();
            long allocated = stat("bytes-allocated"), gc = stat("gc-time"), blocking = stat("blocking-gc-time");
            long start=SystemClock.elapsedRealtime();
            int[] tokens=MossText.INSTANCE.ids(new File(bundle,"tok"), text);
            n=tokens.length;
            String key=MossText.INSTANCE.qteCacheKey(qteDir, tokens, true);
            boolean[] miss={false};
            Features feat=Resident.INSTANCE.mossTextFeature(key, "moss", true, () -> {
                miss[0]=true;
                long limit=Resident.INSTANCE.canPrefetch() ? MossFast.INSTANCE.budget(MossCore.INSTANCE.availableMb()) : 0L;
                return MossFast.INSTANCE.duringEncoding(engine, turbo ? Collections.singletonList(new File(bundle,"turbo4")) :
                    Collections.emptyList(),limit,()->false,()->{
                    MossTextEncoding result=MossText.INSTANCE.hiddenDetailed$app_githubRelease(qteDir,tokens,log,true,0,true,"direct",1);
                    return new Features(result.getHidden(),tokens.length,null,result.getInfo());
                });
            });
            long encoded=SystemClock.elapsedRealtime();
            float[] hidden=feat.getData();
            boolean[] core={false};
            float[] latent;
            boolean eligible;
            try (MossGen gen = new MossGen(engine,s -> {if (s.equals("moss core: active=true")) core[0] = true; return log.invoke(s);})) {
                gen.setEngineOptions$app_githubRelease(opts);
                gen.setPipelinePrefetch$app_githubRelease(miss[0]);
                gen.setTeaCache$app_githubRelease("tea".equals(variant));
                gen.setLoraSet(adapter);
                String sampler=turbo ? "euler" : "uni_pc";
                double[] sig=Sched.INSTANCE.forSampler(sampler,4,5.0,turbo ? "simple" : "normal");
                latent=gen.generateFlow(hidden,n,null,0,32,32,12345L,sig,sampler,1f,()->false,x->Unit.INSTANCE,(s,b)->Unit.INSTANCE,MossText.INSTANCE.refineCacheKey(engine,key),null,coarse);
                eligible = gen.getDecoderEligible$app_githubRelease();
            }

            long sampled = SystemClock.elapsedRealtime();
            Bitmap image=MossGen.Companion.decode(latent,32,32,new File(bundle,"vae"),eligible);
            long finish=SystemClock.elapsedRealtime();
            System.out.println("ART bytes="+delta("bytes-allocated", allocated)+" gc_ms="+delta("gc-time", gc)
                    +" blocking_ms="+delta("blocking-gc-time", blocking)+" hit="+!miss[0]);
            String after = sample();
            if (name.equals("orange") && !Arrays.equals(expected,hidden)) throw new AssertionError("encoder output");
            for (float v:latent) if(!Float.isFinite(v)) throw new AssertionError("non-finite");
            List<String> lines = java.nio.file.Files.readAllLines(logFile.toPath());
            String decoder = "missing";
            for (String s:lines.subList(previousLines,lines.size())) {
                System.out.println("APP "+s);
                if(s.contains("vae on v81 DSP")) decoder="v81";
                if(s.contains("vae on the DSP")) decoder="stock";
            }
            previousLines = lines.size();
            ByteBuffer values=ByteBuffer.allocate(latent.length*4);
            values.asFloatBuffer().put(latent);
            ByteBuffer pixels=ByteBuffer.allocate(image.getByteCount());
            image.copyPixelsToBuffer(pixels);
            if (System.getenv("SAVE_PIXELS") != null) {
                try (OutputStream out=new FileOutputStream(new File(root,variant+"-"+name+".rgba"))) { out.write(pixels.array()); }
            }
            image.recycle();
            System.out.println("RUN "+i+" model="+name+" core="+core[0]+" eligible="+eligible+" vae_path="+decoder+
                " encode="+(encoded-start)+" sample="+(sampled-encoded)+" vae="+(finish-sampled)+" total="+(finish-start)+
                " before="+before+" after="+after+" latent="+hash(values)+" pixels="+hash(pixels));
            ByteBuffer hb=ByteBuffer.allocate(hidden.length*4);
            hb.asFloatBuffer().put(hidden);
            System.out.println("TEXT "+i+" tokens="+n+" sha="+hash(hb));
            if(!eligible || !decoder.equals("v81")) throw new AssertionError("decoder selection");
        }
        Resident.INSTANCE.makeRoom();
        MossQte.INSTANCE.closeSession();
        System.out.println("DONE");
        System.exit(0);
    }
    static long stat(String key) {
        String value=Debug.getRuntimeStat("art.gc."+key);
        return value == null ? -1 : Long.parseLong(value);
    }
    static String delta(String key, long start) {
        long end = stat(key);
        return start < 0 || end < start ? "unknown" : Long.toString(end - start);
    }
    static String sample() throws Exception {
        long mb=MossCore.INSTANCE.availableMb();
        int temp=dump("battery","temperature:");
        int th=dump("thermalservice","Thermal Status:");
        if(temp >= 404 || th > 0) throw new AssertionError("Thermal pause "+temp+" "+th);
        return temp+","+th+","+mb;
    }
    static int dump(String name, String key) throws Exception {
        Process p = new ProcessBuilder("/system/bin/dumpsys",name).start();
        int value = -1;
        try(BufferedReader reader = new BufferedReader(new InputStreamReader(p.getInputStream()))) {
            for(String line; (line=reader.readLine()) != null;) if(line.trim().startsWith(key))
                value = Integer.parseInt(line.trim().substring(key.length()).trim());
        }
        if(p.waitFor()!=0 || value<0) throw new AssertionError("missing "+key);
        return value;
    }
}
